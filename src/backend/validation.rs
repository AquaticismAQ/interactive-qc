//! Structured validation and screening logic for quantum-backend outputs.
//!
//! This module compares calculation inputs/outputs with the static reference
//! cases only when the chemical identity, electronic state, geometry type and
//! provenance are explicit enough to make the comparison meaningful. Most
//! comparison functions are pure and do not execute a backend. The explicitly
//! named central-difference execution functions are the narrow exception: they
//! execute caller-supplied backend single points exactly as requested by the
//! caller. Neither purity nor execution implies scientific validation; this
//! module never certifies broad predictive accuracy.
//!
//! Important interpretation rules:
//!
//! * Geometry lengths are in angstroms and angles are in degrees.
//! * Energies are total electronic energies in hartree. They are never compared
//!   across different backend families, methods, bases/parameter sets, versions
//!   or numerical settings.
//! * Gradients and finite-difference derivatives are in hartree/bohr.
//! * The owner-approved numerical limits are screening gates for the specified
//!   reference cases only. Pass/fail here is not an accuracy certification.
//! * Unknown or missing provenance produces a warning or a not-comparable
//!   outcome; it is never treated as evidence of compatibility.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::reference_cases::{
    FiniteDifferenceScheme, GeometryReferenceKind, ObservableKind, PyscfDftGridPruningPolicy,
    PyscfFiniteDifferenceProtocol, ReferenceCase, ReferenceCaseId, ReferenceValueStatus,
    SCREENING_GRADIENT_LIMIT_HARTREE_PER_BOHR, extract_observable_group, max_abs_deviation,
    max_pairwise_spread, reference_case, reference_cases,
};
use super::xtb::{XTB_METHOD_NAME, XTB_PINNED_VERSION};
use super::{
    BackendDescriptor, BackendError, BackendGeometryAtom, BackendKind, QuantumBackend,
    SinglePointOutput, SinglePointRequest,
};
use crate::domain::{Position, SolvationEnvironment};
use crate::simulation::BOHR_ANGSTROMS;

/// Scope statement included in validation reports.
pub const VALIDATION_SCOPE_NOTE: &str = "Validation scope: these are structured screening checks for the specified reference cases and explicitly matching inputs only; they are not broad scientific accuracy certification.";

/// Scope statement for provenance compatibility reports.
pub const PROVENANCE_COMPATIBILITY_SCOPE_NOTE: &str = "Provenance scope: exact metadata compatibility only; compatible provenance does not imply scientific accuracy.";

/// Scope statement for geometry screening reports.
pub const GEOMETRY_VALIDATION_SCOPE_NOTE: &str = "Geometry scope: internal-coordinate screening for a specified reference-case geometry only; this is not a prediction of experimental structure or general chemical accuracy.";

/// Scope statement for total-energy regression reports.
pub const ENERGY_REGRESSION_SCOPE_NOTE: &str = "Energy scope: same-code, same-method, same-version, same-settings regression at a compatible reference input geometry only; raw total energies are not compared across different implementations or methods.";

/// Scope statement for finite-difference gradient screening reports.
pub const GRADIENT_SCREENING_SCOPE_NOTE: &str = "Gradient scope: consistency screening between an analytic Cartesian gradient and explicitly protocol-compliant central finite differences only; this is not a force accuracy certification.";

/// Fixed limitation attached to provenance comparisons.
pub const EXACT_PROVENANCE_LIMITATION: &str = "Provenance matching is exact and case-sensitive. Missing, unknown, empty or non-applicable metadata is explicit and is never silently treated as equal.";

/// Fixed limitation attached to all geometry reports.
pub const GEOMETRY_ACCURACY_LIMITATION: &str = "Geometry screening does not certify equilibrium-structure prediction, vibrationally averaged structure prediction, or accuracy outside the screened observables.";

/// Fixed limitation attached to energy reports.
pub const ENERGY_ACCURACY_LIMITATION: &str = "A passing same-code energy regression detects numerical change only for the vetted reference point; it does not establish absolute or relative energy accuracy.";

/// Fixed limitation attached to gradient reports.
pub const GRADIENT_ACCURACY_LIMITATION: &str = "A passing finite-difference screen checks internal numerical consistency at the tested geometry; it does not certify force accuracy at other geometries or for other electronic states.";

/// Outcome status for one validation check or an aggregate report.
///
/// `Pass` and `Fail` are screening outcomes under the explicitly documented
/// scope, never broad scientific accuracy claims. `Warning` means that the
/// result is qualified by incomplete interpretive metadata or another explicit
/// limitation. `NotComparable` means that a required scientific or provenance
/// compatibility condition is absent or contradicted, so no meaningful screen
/// result is asserted.
///
/// When statuses are combined with [`ValidationStatus::combine`], `Fail` has
/// the highest severity, followed by `NotComparable`, `Warning`, then `Pass`.
/// Thus a genuine failure is not hidden merely because another optional check
/// could not be performed.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ValidationStatus {
    /// All required compatibility conditions were explicit and every applicable
    /// screening value was within its limit.
    Pass,
    /// Applicable input/output data were comparable, but at least one screening
    /// or usability requirement failed.
    Fail,
    /// A result is usable only with explicit qualifications, for example because
    /// non-critical provenance is incomplete or a reference geometry type is
    /// unclear. This is not an unqualified pass.
    Warning,
    /// Required chemical-state, geometry-type or provenance compatibility could
    /// not be established, or was contradicted. No pass/fail scientific screen is
    /// asserted for that comparison.
    NotComparable,
}

impl ValidationStatus {
    /// Stable lowercase machine-readable label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
            Self::Warning => "warning",
            Self::NotComparable => "not-comparable",
        }
    }

    /// Combines two statuses using the documented severity ordering.
    pub const fn combine(self, other: Self) -> Self {
        if self.severity_rank() >= other.severity_rank() {
            self
        } else {
            other
        }
    }

    /// Returns true only for an unqualified screening pass.
    pub const fn is_pass(self) -> bool {
        matches!(self, Self::Pass)
    }

    const fn severity_rank(self) -> u8 {
        match self {
            Self::Pass => 0,
            Self::Warning => 1,
            Self::NotComparable => 2,
            Self::Fail => 3,
        }
    }
}

/// Explicit state of one optional provenance string.
///
/// `Unknown` means the information was not reported or not applicable status
/// was not established. `NotApplicable` is a positive caller assertion that the
/// field has no separate value for the method/backend. `Value` is exact metadata;
/// no case or whitespace normalization is performed.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ProvenanceFieldValue {
    /// The field value is unknown or was not reported.
    Unknown,
    /// The caller explicitly asserts that this separate field is not applicable.
    NotApplicable,
    /// An exact, non-normalized provenance value.
    Value(String),
}

impl ProvenanceFieldValue {
    /// Constructs an exact present value. Empty strings are structurally
    /// representable but are treated as missing/invalid during compatibility
    /// assessment rather than as provenance evidence.
    pub fn value(value: impl Into<String>) -> Self {
        Self::Value(value.into())
    }

    /// Returns the exact value string when this is [`Self::Value`].
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Value(value) => Some(value),
            Self::Unknown | Self::NotApplicable => None,
        }
    }

    /// Returns true when no positive exact value or not-applicable assertion is present.
    pub const fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown)
    }
}

/// Provenance for one observed backend calculation.
///
/// The existing [`SinglePointOutput`] does not carry backend kind, separate
/// basis/parameter-set identity, or numerical settings. This type lets the
/// adapter or validation harness supply that information explicitly. Exact key
/// and value strings in `numerical_settings` are compared without normalization.
/// `numerical_settings_complete` must be set only when the map is asserted to be
/// the complete set of numerically relevant settings for the calculation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BackendRunProvenance {
    backend_kind: Option<BackendKind>,
    backend_version: ProvenanceFieldValue,
    method_name: ProvenanceFieldValue,
    basis_name: ProvenanceFieldValue,
    method_version: ProvenanceFieldValue,
    numerical_settings: BTreeMap<String, String>,
    numerical_settings_complete: bool,
}

impl BackendRunProvenance {
    /// Creates completely unknown provenance.
    pub fn unknown() -> Self {
        Self {
            backend_kind: None,
            backend_version: ProvenanceFieldValue::Unknown,
            method_name: ProvenanceFieldValue::Unknown,
            basis_name: ProvenanceFieldValue::Unknown,
            method_version: ProvenanceFieldValue::Unknown,
            numerical_settings: BTreeMap::new(),
            numerical_settings_complete: false,
        }
    }

    /// Creates provenance with only the backend family known.
    pub fn for_kind(kind: BackendKind) -> Self {
        Self {
            backend_kind: Some(kind),
            ..Self::unknown()
        }
    }

    /// Copies the provenance fields available in a [`SinglePointOutput`].
    ///
    /// Backend kind is supplied by the caller because it is not represented in
    /// the output object. Numerical settings remain explicitly incomplete; an
    /// adapter/harness must enrich them before same-code energy regression can
    /// be fully comparable.
    pub fn from_output(kind: BackendKind, output: &SinglePointOutput) -> Self {
        let mut provenance = Self::for_kind(kind);
        if let Some(version) = output.backend_version() {
            provenance.backend_version = ProvenanceFieldValue::Value(version.to_owned());
        }
        provenance.method_name = ProvenanceFieldValue::Value(output.method_name().to_owned());
        if let Some(method_version) = output.method_version() {
            provenance.method_version = ProvenanceFieldValue::Value(method_version.to_owned());
        }
        provenance
    }

    /// Copies the exact provenance metadata available in a [`BackendDescriptor`].
    ///
    /// Backend kind, backend version, method identifier and method version are
    /// copied exactly and case-sensitively without normalization. Absent
    /// optional descriptor metadata remains explicitly unknown: a missing
    /// backend version or method version is not invented here, and it is not
    /// positively asserted as not-applicable because absence in the descriptor
    /// does not establish non-applicability. A caller that positively knows a
    /// separate method version does not apply must make that assertion itself
    /// with [`Self::with_method_version_not_applicable`].
    ///
    /// The descriptor carries no separate basis/parameter-set field (its
    /// method identifier may combine method and basis/parameter-set identity)
    /// and no numerical-settings record, so `basis_name` stays unknown and
    /// numerical settings stay empty and explicitly incomplete. An adapter or
    /// harness must enrich both before strict same-code energy-regression
    /// compatibility can pass. The executable path is local installation
    /// detail; it is deliberately not part of validation provenance.
    pub fn from_descriptor(descriptor: &BackendDescriptor) -> Self {
        let mut provenance = Self::for_kind(descriptor.kind());
        if let Some(backend_version) = descriptor.backend_version() {
            provenance.backend_version = ProvenanceFieldValue::Value(backend_version.to_owned());
        }
        provenance.method_name = ProvenanceFieldValue::Value(descriptor.method_name().to_owned());
        if let Some(method_version) = descriptor.method_version() {
            provenance.method_version = ProvenanceFieldValue::Value(method_version.to_owned());
        }
        provenance
    }

    /// Backend family, when explicitly known.
    pub const fn backend_kind(&self) -> Option<BackendKind> {
        self.backend_kind
    }

    /// Backend version provenance.
    pub const fn backend_version(&self) -> &ProvenanceFieldValue {
        &self.backend_version
    }

    /// Method identifier provenance.
    pub const fn method_name(&self) -> &ProvenanceFieldValue {
        &self.method_name
    }

    /// Basis or parameter-set provenance.
    pub const fn basis_name(&self) -> &ProvenanceFieldValue {
        &self.basis_name
    }

    /// Method implementation/parameter version provenance.
    pub const fn method_version(&self) -> &ProvenanceFieldValue {
        &self.method_version
    }

    /// Exact numerically relevant settings known for this run.
    pub fn numerical_settings(&self) -> &BTreeMap<String, String> {
        &self.numerical_settings
    }

    /// Whether the caller asserts the numerical-settings map is complete.
    pub const fn numerical_settings_complete(&self) -> bool {
        self.numerical_settings_complete
    }

    /// Returns a copy with an exact backend version value.
    pub fn with_backend_version(mut self, value: impl Into<String>) -> Self {
        self.backend_version = ProvenanceFieldValue::Value(value.into());
        self
    }

    /// Returns a copy with an exact method name value.
    pub fn with_method_name(mut self, value: impl Into<String>) -> Self {
        self.method_name = ProvenanceFieldValue::Value(value.into());
        self
    }

    /// Returns a copy with an exact basis/parameter-set value.
    pub fn with_basis_name(mut self, value: impl Into<String>) -> Self {
        self.basis_name = ProvenanceFieldValue::Value(value.into());
        self
    }

    /// Returns a copy with a positive assertion that no separate basis applies.
    pub fn with_basis_not_applicable(mut self) -> Self {
        self.basis_name = ProvenanceFieldValue::NotApplicable;
        self
    }

    /// Returns a copy with an exact method-version value.
    pub fn with_method_version(mut self, value: impl Into<String>) -> Self {
        self.method_version = ProvenanceFieldValue::Value(value.into());
        self
    }

    /// Returns a copy with a positive assertion that no separate method version applies.
    pub fn with_method_version_not_applicable(mut self) -> Self {
        self.method_version = ProvenanceFieldValue::NotApplicable;
        self
    }

    /// Returns a copy with exact numerical settings and an explicit completeness assertion.
    pub fn with_numerical_settings(
        mut self,
        settings: BTreeMap<String, String>,
        complete: bool,
    ) -> Self {
        self.numerical_settings = settings;
        self.numerical_settings_complete = complete;
        self
    }

    /// Returns a copy asserting that the current numerical-settings map is complete.
    pub fn mark_numerical_settings_complete(mut self) -> Self {
        self.numerical_settings_complete = true;
        self
    }
}

/// Provenance field identifier used in structured comparisons.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ProvenanceFieldKind {
    /// Backend family such as PySCF or xTB.
    BackendKind,
    /// Exact backend implementation version.
    BackendVersion,
    /// Exact method identifier.
    MethodName,
    /// Exact basis or parameter-set identifier.
    BasisName,
    /// Exact method implementation/parameter version.
    MethodVersion,
}

impl ProvenanceFieldKind {
    /// Stable machine-readable field label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BackendKind => "backend kind",
            Self::BackendVersion => "backend version",
            Self::MethodName => "method name",
            Self::BasisName => "basis/parameter-set name",
            Self::MethodVersion => "method version",
        }
    }
}

/// Per-field provenance comparison result.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ProvenanceFieldStatus {
    /// Both sides supplied the same exact value.
    ExactValueMatch,
    /// Both sides explicitly assert that the field is not applicable.
    NotApplicableMatch,
    /// Neither side supplied usable evidence; absence is not equality evidence.
    MissingBoth,
    /// The observed calculation did not supply usable evidence.
    MissingObserved,
    /// The reference did not supply usable evidence.
    MissingReference,
    /// Both sides supplied values, but they differ exactly.
    ValueMismatch,
    /// One side says not-applicable while the other supplies a value.
    ApplicabilityMismatch,
    /// Not-applicable was asserted for a field that must have a substantive value.
    InvalidNotApplicable,
}

/// Structured comparison for one scalar provenance field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProvenanceFieldComparison {
    field: ProvenanceFieldKind,
    status: ProvenanceFieldStatus,
    observed_value: Option<String>,
    reference_value: Option<String>,
    detail: String,
}

impl ProvenanceFieldComparison {
    /// Field being compared.
    pub const fn field(&self) -> ProvenanceFieldKind {
        self.field
    }

    /// Exact comparison outcome.
    pub const fn status(&self) -> ProvenanceFieldStatus {
        self.status
    }

    /// Observed value or explicit not-applicable label, when structurally present.
    pub fn observed_value(&self) -> Option<&str> {
        self.observed_value.as_deref()
    }

    /// Reference value or explicit not-applicable label, when structurally present.
    pub fn reference_value(&self) -> Option<&str> {
        self.reference_value.as_deref()
    }

    /// Human-readable exact reason/detail.
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

/// Comparison status for one numerical-settings key.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum NumericalSettingStatus {
    /// Both sides have the same exact value for the key.
    ExactMatch,
    /// Both sides have the key but exact values differ.
    ValueMismatch,
    /// Only the reference has this key.
    MissingObserved,
    /// Only the observed calculation has this key.
    MissingReference,
    /// The key or a present value was empty/whitespace-only. Empty settings are
    /// invalid provenance even when both sides textually match.
    EmptyKeyOrValue,
}

/// Structured comparison for one numerical-settings key.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NumericalSettingComparison {
    key: String,
    status: NumericalSettingStatus,
    observed_value: Option<String>,
    reference_value: Option<String>,
}

impl NumericalSettingComparison {
    /// Exact settings key.
    pub fn key(&self) -> &str {
        &self.key
    }

    /// Comparison outcome.
    pub const fn status(&self) -> NumericalSettingStatus {
        self.status
    }

    /// Exact observed value when present.
    pub fn observed_value(&self) -> Option<&str> {
        self.observed_value.as_deref()
    }

    /// Exact reference value when present.
    pub fn reference_value(&self) -> Option<&str> {
        self.reference_value.as_deref()
    }
}

/// Strictness of a provenance compatibility assessment.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ProvenanceCompatibilityMode {
    /// Screening mode permits some incomplete non-critical metadata to produce
    /// a warning, but definitive mismatches remain not comparable.
    Screening,
    /// Strict mode for same-code total-energy regression. Missing or incomplete
    /// version/settings provenance is not comparable.
    EnergyRegression,
}

impl ProvenanceCompatibilityMode {
    /// Stable machine-readable mode label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Screening => "screening",
            Self::EnergyRegression => "energy-regression",
        }
    }
}

/// Structured provenance-compatibility report.
#[derive(Clone, Debug, PartialEq)]
pub struct ProvenanceCompatibilityReport {
    status: ValidationStatus,
    mode: ProvenanceCompatibilityMode,
    field_comparisons: Vec<ProvenanceFieldComparison>,
    numerical_setting_comparisons: Vec<NumericalSettingComparison>,
    numerical_settings_complete_observed: bool,
    numerical_settings_complete_reference: bool,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

impl ProvenanceCompatibilityReport {
    /// Overall provenance compatibility status.
    pub const fn status(&self) -> ValidationStatus {
        self.status
    }

    /// Strictness mode used for the assessment.
    pub const fn mode(&self) -> ProvenanceCompatibilityMode {
        self.mode
    }

    /// Scalar field comparisons in deterministic order.
    pub fn field_comparisons(&self) -> &[ProvenanceFieldComparison] {
        &self.field_comparisons
    }

    /// Numerical-setting comparisons in sorted key order.
    pub fn numerical_setting_comparisons(&self) -> &[NumericalSettingComparison] {
        &self.numerical_setting_comparisons
    }

    /// Whether observed settings were explicitly asserted complete.
    pub const fn numerical_settings_complete_observed(&self) -> bool {
        self.numerical_settings_complete_observed
    }

    /// Whether reference settings were explicitly asserted complete.
    pub const fn numerical_settings_complete_reference(&self) -> bool {
        self.numerical_settings_complete_reference
    }

    /// Human-readable reasons for non-pass or qualified status.
    pub fn reasons(&self) -> &[String] {
        &self.reasons
    }

    /// Explicit limitations that must accompany the report.
    pub fn limitations(&self) -> &[String] {
        &self.limitations
    }

    /// Fixed scope statement. This is never an accuracy certification.
    pub const fn scope(&self) -> &'static str {
        self.scope
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ProvenanceValueState<'a> {
    Value(&'a str),
    EmptyValue,
    NotApplicable,
    Unknown,
}

fn provenance_value_state(value: &ProvenanceFieldValue) -> ProvenanceValueState<'_> {
    match value {
        ProvenanceFieldValue::Value(text) if text.trim().is_empty() => {
            ProvenanceValueState::EmptyValue
        }
        ProvenanceFieldValue::Value(text) => ProvenanceValueState::Value(text),
        ProvenanceFieldValue::NotApplicable => ProvenanceValueState::NotApplicable,
        ProvenanceFieldValue::Unknown => ProvenanceValueState::Unknown,
    }
}

fn provenance_value_display(value: &ProvenanceFieldValue) -> Option<String> {
    match provenance_value_state(value) {
        ProvenanceValueState::Value(text) => Some(text.to_owned()),
        ProvenanceValueState::NotApplicable => Some("not applicable".to_owned()),
        ProvenanceValueState::EmptyValue | ProvenanceValueState::Unknown => None,
    }
}

fn not_applicable_allowed(field: ProvenanceFieldKind) -> bool {
    matches!(
        field,
        ProvenanceFieldKind::BasisName | ProvenanceFieldKind::MethodVersion
    )
}

fn compare_provenance_value_field(
    field: ProvenanceFieldKind,
    observed: &ProvenanceFieldValue,
    reference: &ProvenanceFieldValue,
) -> ProvenanceFieldComparison {
    let observed_state = provenance_value_state(observed);
    let reference_state = provenance_value_state(reference);
    let (status, detail) = match (observed_state, reference_state) {
        (ProvenanceValueState::Value(left), ProvenanceValueState::Value(right)) => {
            if left == right {
                (
                    ProvenanceFieldStatus::ExactValueMatch,
                    format!("{} values match exactly", field.as_str()),
                )
            } else {
                (
                    ProvenanceFieldStatus::ValueMismatch,
                    format!("{} values differ exactly", field.as_str()),
                )
            }
        }
        (ProvenanceValueState::NotApplicable, ProvenanceValueState::NotApplicable) => {
            if not_applicable_allowed(field) {
                (
                    ProvenanceFieldStatus::NotApplicableMatch,
                    format!(
                        "both sides explicitly mark {} as not applicable",
                        field.as_str()
                    ),
                )
            } else {
                (
                    ProvenanceFieldStatus::InvalidNotApplicable,
                    format!(
                        "{} must have a substantive exact value; not-applicable is invalid",
                        field.as_str()
                    ),
                )
            }
        }
        (ProvenanceValueState::NotApplicable, ProvenanceValueState::Value(_))
        | (ProvenanceValueState::Value(_), ProvenanceValueState::NotApplicable) => (
            ProvenanceFieldStatus::ApplicabilityMismatch,
            format!(
                "one side marks {} as not applicable while the other supplies a value",
                field.as_str()
            ),
        ),
        (
            ProvenanceValueState::Unknown | ProvenanceValueState::EmptyValue,
            ProvenanceValueState::Unknown | ProvenanceValueState::EmptyValue,
        ) => (
            ProvenanceFieldStatus::MissingBoth,
            format!(
                "{} is unknown, missing or empty on both sides; absence is not equality evidence",
                field.as_str()
            ),
        ),
        (ProvenanceValueState::Unknown | ProvenanceValueState::EmptyValue, _) => (
            ProvenanceFieldStatus::MissingObserved,
            format!(
                "{} is unknown, missing or empty for the observed calculation",
                field.as_str()
            ),
        ),
        (_, ProvenanceValueState::Unknown | ProvenanceValueState::EmptyValue) => (
            ProvenanceFieldStatus::MissingReference,
            format!(
                "{} is unknown, missing or empty for the reference",
                field.as_str()
            ),
        ),
    };

    ProvenanceFieldComparison {
        field,
        status,
        observed_value: provenance_value_display(observed),
        reference_value: provenance_value_display(reference),
        detail,
    }
}

fn compare_backend_kind(
    observed: Option<BackendKind>,
    reference: Option<BackendKind>,
) -> ProvenanceFieldComparison {
    let field = ProvenanceFieldKind::BackendKind;
    let (status, detail) = match (observed, reference) {
        (Some(left), Some(right)) if left == right => (
            ProvenanceFieldStatus::ExactValueMatch,
            "backend kind values match exactly".to_owned(),
        ),
        (Some(_), Some(_)) => (
            ProvenanceFieldStatus::ValueMismatch,
            "backend kind values differ; total energies and backend behavior are not cross-comparable".to_owned(),
        ),
        (None, None) => (
            ProvenanceFieldStatus::MissingBoth,
            "backend kind is unknown on both sides".to_owned(),
        ),
        (None, Some(_)) => (
            ProvenanceFieldStatus::MissingObserved,
            "backend kind is unknown for the observed calculation".to_owned(),
        ),
        (Some(_), None) => (
            ProvenanceFieldStatus::MissingReference,
            "backend kind is unknown for the reference".to_owned(),
        ),
    };
    ProvenanceFieldComparison {
        field,
        status,
        observed_value: observed.map(|kind| kind.as_str().to_owned()),
        reference_value: reference.map(|kind| kind.as_str().to_owned()),
        detail,
    }
}

fn provenance_field_assessment(
    field: ProvenanceFieldKind,
    status: ProvenanceFieldStatus,
    mode: ProvenanceCompatibilityMode,
) -> ValidationStatus {
    match status {
        ProvenanceFieldStatus::ExactValueMatch | ProvenanceFieldStatus::NotApplicableMatch => {
            ValidationStatus::Pass
        }
        ProvenanceFieldStatus::ValueMismatch
        | ProvenanceFieldStatus::ApplicabilityMismatch
        | ProvenanceFieldStatus::InvalidNotApplicable => ValidationStatus::NotComparable,
        ProvenanceFieldStatus::MissingBoth
        | ProvenanceFieldStatus::MissingObserved
        | ProvenanceFieldStatus::MissingReference => match field {
            ProvenanceFieldKind::BackendKind | ProvenanceFieldKind::MethodName => {
                ValidationStatus::NotComparable
            }
            ProvenanceFieldKind::BackendVersion
            | ProvenanceFieldKind::BasisName
            | ProvenanceFieldKind::MethodVersion => match mode {
                ProvenanceCompatibilityMode::EnergyRegression => ValidationStatus::NotComparable,
                ProvenanceCompatibilityMode::Screening => ValidationStatus::Warning,
            },
        },
    }
}

/// Compares two exact provenance records.
///
/// Backend kind and method identity are always required. In energy-regression
/// mode backend version, method-version/applicability, basis/applicability and
/// complete numerical settings are also required before a total-energy comparison
/// may pass. In screening mode missing non-critical values produce warnings;
/// definitive mismatches are always not comparable.
pub fn assess_provenance_compatibility(
    observed: &BackendRunProvenance,
    reference: &BackendRunProvenance,
    mode: ProvenanceCompatibilityMode,
) -> ProvenanceCompatibilityReport {
    let field_comparisons = vec![
        compare_backend_kind(observed.backend_kind(), reference.backend_kind()),
        compare_provenance_value_field(
            ProvenanceFieldKind::BackendVersion,
            observed.backend_version(),
            reference.backend_version(),
        ),
        compare_provenance_value_field(
            ProvenanceFieldKind::MethodName,
            observed.method_name(),
            reference.method_name(),
        ),
        compare_provenance_value_field(
            ProvenanceFieldKind::BasisName,
            observed.basis_name(),
            reference.basis_name(),
        ),
        compare_provenance_value_field(
            ProvenanceFieldKind::MethodVersion,
            observed.method_version(),
            reference.method_version(),
        ),
    ];

    let keys: BTreeSet<&str> = observed
        .numerical_settings()
        .keys()
        .map(String::as_str)
        .chain(reference.numerical_settings().keys().map(String::as_str))
        .collect();
    let mut numerical_setting_comparisons = Vec::with_capacity(keys.len());
    for key in keys {
        let observed_value = observed.numerical_settings().get(key);
        let reference_value = reference.numerical_settings().get(key);
        let empty_key_or_value = key.trim().is_empty()
            || observed_value.is_some_and(|value| value.trim().is_empty())
            || reference_value.is_some_and(|value| value.trim().is_empty());
        let status = if empty_key_or_value {
            NumericalSettingStatus::EmptyKeyOrValue
        } else {
            match (observed_value, reference_value) {
                (Some(left), Some(right)) if left == right => NumericalSettingStatus::ExactMatch,
                (Some(_), Some(_)) => NumericalSettingStatus::ValueMismatch,
                (None, Some(_)) => NumericalSettingStatus::MissingObserved,
                (Some(_), None) => NumericalSettingStatus::MissingReference,
                (None, None) => unreachable!("union keys always occur on at least one side"),
            }
        };
        numerical_setting_comparisons.push(NumericalSettingComparison {
            key: key.to_owned(),
            status,
            observed_value: observed_value.cloned(),
            reference_value: reference_value.cloned(),
        });
    }

    let mut status = ValidationStatus::Pass;
    let mut reasons = Vec::new();
    for comparison in &field_comparisons {
        let field_status = provenance_field_assessment(comparison.field, comparison.status, mode);
        status = status.combine(field_status);
        if field_status != ValidationStatus::Pass {
            reasons.push(format!(
                "{}: {}",
                comparison.field.as_str(),
                comparison.detail
            ));
        }
    }

    let mut numerical_settings_status = ValidationStatus::Pass;
    for comparison in &numerical_setting_comparisons {
        if comparison.status != NumericalSettingStatus::ExactMatch {
            numerical_settings_status = ValidationStatus::NotComparable;
            reasons.push(format!(
                "numerical setting `{}` is not exactly matched ({:?})",
                comparison.key, comparison.status
            ));
        }
    }
    if numerical_settings_status == ValidationStatus::Pass
        && (!observed.numerical_settings_complete() || !reference.numerical_settings_complete())
    {
        numerical_settings_status = match mode {
            ProvenanceCompatibilityMode::EnergyRegression => ValidationStatus::NotComparable,
            ProvenanceCompatibilityMode::Screening => ValidationStatus::Warning,
        };
        reasons.push(
            "numerical-settings completeness is not explicitly asserted on both sides".to_owned(),
        );
    }
    status = status.combine(numerical_settings_status);

    let mut limitations = vec![EXACT_PROVENANCE_LIMITATION.to_owned()];
    limitations.push(match mode {
        ProvenanceCompatibilityMode::EnergyRegression => {
            "Energy-regression mode requires exact backend kind, backend version, method identity, explicit basis/parameter applicability, explicit method-version applicability, and complete exact numerical settings before a total-energy regression may pass.".to_owned()
        }
        ProvenanceCompatibilityMode::Screening => {
            "Screening mode may warn about incomplete non-critical metadata, but definitive provenance mismatches remain not comparable.".to_owned()
        }
    });

    ProvenanceCompatibilityReport {
        status,
        mode,
        field_comparisons,
        numerical_setting_comparisons,
        numerical_settings_complete_observed: observed.numerical_settings_complete(),
        numerical_settings_complete_reference: reference.numerical_settings_complete(),
        reasons,
        limitations,
        scope: PROVENANCE_COMPATIBILITY_SCOPE_NOTE,
    }
}

/// Assessment of the provenance actually available for one observed output.
///
/// This does not compare against a reference calculation. It checks completeness
/// and consistency with fields already present in [`SinglePointOutput`].
#[derive(Clone, Debug, PartialEq)]
pub struct ObservedProvenanceReport {
    status: ValidationStatus,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

impl ObservedProvenanceReport {
    /// `Pass` means all expected fields are explicit; it does not mean their values are scientifically suitable.
    pub const fn status(&self) -> ValidationStatus {
        self.status
    }

    /// Missing or inconsistent metadata reasons.
    pub fn reasons(&self) -> &[String] {
        &self.reasons
    }

    /// Explicit limitations.
    pub fn limitations(&self) -> &[String] {
        &self.limitations
    }

    /// Fixed scope statement.
    pub const fn scope(&self) -> &'static str {
        self.scope
    }
}

fn missing_or_empty(value: &ProvenanceFieldValue) -> bool {
    matches!(
        provenance_value_state(value),
        ProvenanceValueState::Unknown | ProvenanceValueState::EmptyValue
    )
}

/// Assesses completeness and output consistency of observed calculation provenance.
///
/// Missing numerical-settings completeness, backend kind, backend version, method
/// identity, or explicit basis/method-version applicability produces a warning.
/// The function never upgrades absent metadata to a pass.
pub fn assess_observed_output_provenance(
    provenance: &BackendRunProvenance,
    output: &SinglePointOutput,
) -> ObservedProvenanceReport {
    let mut reasons = Vec::new();

    if provenance.backend_kind().is_none() {
        reasons.push("backend kind is unknown".to_owned());
    }
    match provenance_value_state(provenance.backend_version()) {
        ProvenanceValueState::Value(value) => {
            if let Some(output_version) = output.backend_version()
                && output_version != value
            {
                reasons.push(format!(
                    "backend version `{value}` conflicts with output backend version `{output_version}`"
                ));
            }
        }
        ProvenanceValueState::NotApplicable => {
            reasons.push("backend version is marked not applicable, but every backend installation must have explicit version provenance".to_owned());
        }
        ProvenanceValueState::Unknown | ProvenanceValueState::EmptyValue => {
            reasons.push("backend version is unknown, missing or empty".to_owned());
        }
    }

    match provenance_value_state(provenance.method_name()) {
        ProvenanceValueState::Value(value) => {
            if output.method_name() != value {
                reasons.push(format!(
                    "method name `{value}` conflicts with output method name `{}`",
                    output.method_name()
                ));
            }
        }
        ProvenanceValueState::NotApplicable => {
            reasons.push(
                "method name is marked not applicable, but a method identifier is required"
                    .to_owned(),
            );
        }
        ProvenanceValueState::Unknown | ProvenanceValueState::EmptyValue => {
            reasons.push("method name is unknown, missing or empty".to_owned());
        }
    }
    if output.method_name().trim().is_empty() {
        reasons.push("single-point output method name is empty".to_owned());
    }

    if missing_or_empty(provenance.basis_name()) {
        reasons.push(
            "basis/parameter-set identity is unknown; use an explicit not-applicable assertion only when correct".to_owned(),
        );
    }
    if missing_or_empty(provenance.method_version()) {
        reasons.push(
            "method implementation/parameter version is unknown; use an explicit not-applicable assertion only when correct".to_owned(),
        );
    }
    if let ProvenanceFieldValue::Value(method_version) = provenance.method_version()
        && let Some(output_method_version) = output.method_version()
        && output_method_version != method_version
    {
        reasons.push(format!(
            "method version `{method_version}` conflicts with output method version `{output_method_version}`"
        ));
    }
    if matches!(
        provenance.method_version(),
        ProvenanceFieldValue::NotApplicable
    ) && output.method_version().is_some()
    {
        reasons.push(
            "method version is marked not applicable but the output carries a method version"
                .to_owned(),
        );
    }
    if !provenance.numerical_settings_complete() {
        reasons.push("numerically relevant settings are not explicitly complete".to_owned());
    }

    let status = if reasons.is_empty() {
        ValidationStatus::Pass
    } else {
        ValidationStatus::Warning
    };
    ObservedProvenanceReport {
        status,
        reasons,
        limitations: vec![
            EXACT_PROVENANCE_LIMITATION.to_owned(),
            "Observed-provenance completeness does not compare the run with a reference calculation and does not validate scientific suitability.".to_owned(),
        ],
        scope: PROVENANCE_COMPATIBILITY_SCOPE_NOTE,
    }
}

/// Compatibility between a single-point input and a static reference case.
#[derive(Clone, Debug, PartialEq)]
pub struct ReferenceInputCompatibilityReport {
    status: ValidationStatus,
    case_id: ReferenceCaseId,
    atom_count_match: bool,
    element_sequence_match: bool,
    atomic_number_sequence_match: bool,
    charge_match: bool,
    multiplicity_match: bool,
    solvation_environment_match: bool,
    finite_positions: bool,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

impl ReferenceInputCompatibilityReport {
    /// Compatibility status. A mismatch means not comparable, not a failed chemistry prediction.
    pub const fn status(&self) -> ValidationStatus {
        self.status
    }

    /// Reference case identifier.
    pub const fn case_id(&self) -> ReferenceCaseId {
        self.case_id
    }

    /// Whether atom counts match.
    pub const fn atom_count_match(&self) -> bool {
        self.atom_count_match
    }

    /// Whether element symbols match exactly in reference input order.
    pub const fn element_sequence_match(&self) -> bool {
        self.element_sequence_match
    }

    /// Whether observed atomic numbers match the reference atoms' atomic
    /// numbers exactly in reference input order.
    ///
    /// Reference atomic numbers are derived from the reference element
    /// symbols through the deliberately limited reference-case mapping; every
    /// static reference-case atom has one. A mismatch means the nuclear
    /// identity of the request contradicts the reference case even when the
    /// element symbol strings happen to match.
    pub const fn atomic_number_sequence_match(&self) -> bool {
        self.atomic_number_sequence_match
    }

    /// Whether total charge matches.
    pub const fn charge_match(&self) -> bool {
        self.charge_match
    }

    /// Whether spin multiplicity matches.
    pub const fn multiplicity_match(&self) -> bool {
        self.multiplicity_match
    }

    /// Whether the request is gas phase like every static reference case.
    ///
    /// Implicit solvation changes the scientific model and energy/gradient
    /// definition, so it is not comparable with a gas-phase reference even
    /// when all nuclear and electronic bookkeeping fields match.
    pub const fn solvation_environment_match(&self) -> bool {
        self.solvation_environment_match
    }

    /// Whether all position components are finite.
    pub const fn finite_positions(&self) -> bool {
        self.finite_positions
    }

    /// Structured mismatch reasons.
    pub fn reasons(&self) -> &[String] {
        &self.reasons
    }

    /// Explicit limitations.
    pub fn limitations(&self) -> &[String] {
        &self.limitations
    }

    /// Fixed scope statement.
    pub const fn scope(&self) -> &'static str {
        self.scope
    }
}

/// Extracts request positions as angstrom coordinate arrays in input order.
pub fn request_coordinates_angstrom(request: &SinglePointRequest) -> Vec<[f64; 3]> {
    request
        .atoms()
        .iter()
        .map(|atom| atom.position_array_angstrom())
        .collect()
}

/// Assesses whether a request has the same chemical identity and electronic state
/// as a reference case.
///
/// Element matching is intentionally exact and ordered because reference
/// observables are indexed in the static reference input order. A permutation of
/// equivalent atoms is not silently reinterpreted by this module. Nuclear
/// identity is checked in both available representations: the exact element
/// symbol strings and the atomic numbers. A request atom whose atomic number
/// contradicts the reference element at the same position is therefore not
/// comparable even when the symbol strings match exactly.
pub fn assess_reference_input_compatibility(
    request: &SinglePointRequest,
    case: &ReferenceCase,
) -> ReferenceInputCompatibilityReport {
    let coordinates = request_coordinates_angstrom(request);
    let atom_count_match = request.atoms().len() == case.atom_count();
    let element_sequence_match = atom_count_match
        && request
            .atoms()
            .iter()
            .zip(case.atoms().iter())
            .all(|(observed, reference)| observed.element_symbol() == reference.element_symbol());
    // Reference atomic numbers are derived from the reference element symbols
    // (never stored separately), and `ReferenceCase` construction guarantees a
    // mapped atomic number for every reference atom. Comparing against
    // `Some(observed)` therefore fails closed: an atom pair cannot satisfy
    // nuclear-identity compatibility unless the reference atomic number is
    // known and exactly equal to the observed one.
    let atomic_number_sequence_match = atom_count_match
        && request
            .atoms()
            .iter()
            .zip(case.atoms().iter())
            .all(|(observed, reference)| {
                reference.atomic_number() == Some(observed.atomic_number())
            });
    let charge_match = request.total_charge_e() == case.electronic_state().charge();
    let multiplicity_match = request.multiplicity() == case.electronic_state().multiplicity();
    let solvation_environment_match =
        request.solvation_environment() == SolvationEnvironment::GasPhase;
    let finite_positions = coordinates
        .iter()
        .flatten()
        .all(|component| component.is_finite());

    let mut reasons = Vec::new();
    if !atom_count_match {
        reasons.push(format!(
            "request has {} atoms but reference case {} has {}",
            request.atoms().len(),
            case.formula(),
            case.atom_count()
        ));
    }
    if atom_count_match && !element_sequence_match {
        reasons.push(
            "element symbols do not match the reference case exactly in reference input order"
                .to_owned(),
        );
    }
    if atom_count_match && !atomic_number_sequence_match {
        reasons.push(
            "atomic numbers do not match the reference element atomic numbers exactly in reference input order"
                .to_owned(),
        );
    }
    if !charge_match {
        reasons.push(format!(
            "request charge {} e does not match reference charge {} e",
            request.total_charge_e(),
            case.electronic_state().charge()
        ));
    }
    if !multiplicity_match {
        reasons.push(format!(
            "request multiplicity {} does not match reference multiplicity {}",
            request.multiplicity(),
            case.electronic_state().multiplicity()
        ));
    }
    if !solvation_environment_match {
        let detail = if let Some(solvation) = request.solvation_environment().implicit_solvation() {
            format!(
                "{} implicit solvation in canonical solvent `{}`",
                solvation.model().identifier(),
                solvation.solvent().identifier()
            )
        } else {
            format!(
                "non-gas-phase environment {:?}",
                request.solvation_environment()
            )
        };
        reasons.push(format!(
            "request uses {detail} but reference cases are gas-phase; the scientific model is not comparable"
        ));
    }
    if !finite_positions {
        reasons.push("request contains a non-finite position component".to_owned());
    }

    let compatible = atom_count_match
        && element_sequence_match
        && atomic_number_sequence_match
        && charge_match
        && multiplicity_match
        && solvation_environment_match
        && finite_positions;
    ReferenceInputCompatibilityReport {
        status: if compatible {
            ValidationStatus::Pass
        } else {
            ValidationStatus::NotComparable
        },
        case_id: case.id(),
        atom_count_match,
        element_sequence_match,
        atomic_number_sequence_match,
        charge_match,
        multiplicity_match,
        solvation_environment_match,
        finite_positions,
        reasons,
        limitations: vec![
            "Compatibility checks chemical identity/order (exact element symbols and atomic numbers), charge, multiplicity and exact solvation environment; it does not check scientific support by any backend.".to_owned(),
            "All static reference cases are neutral gas-phase species; implicit-solvent requests are therefore not comparable with them even when every other input field matches.".to_owned(),
            "Exact reference atom ordering is required because observable indices are defined in that order.".to_owned(),
        ],
        scope: VALIDATION_SCOPE_NOTE,
    }
}

/// Returns reference-case identifiers whose chemical identity, exact atom order,
/// charge and multiplicity match the request.
///
/// Geometric deviations are deliberately not part of this lookup; they are
/// evaluated separately by geometry screening.
pub fn input_compatible_reference_case_ids(request: &SinglePointRequest) -> Vec<ReferenceCaseId> {
    reference_cases()
        .iter()
        .filter(|case| {
            assess_reference_input_compatibility(request, case).status() == ValidationStatus::Pass
        })
        .map(ReferenceCase::id)
        .collect()
}

/// Numerical shape/convergence usability report for one backend output.
#[derive(Clone, Debug, PartialEq)]
pub struct BackendOutputValidationReport {
    status: ValidationStatus,
    converged: bool,
    shape_and_finite_values_valid: bool,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

impl BackendOutputValidationReport {
    /// Output usability status.
    pub const fn status(&self) -> ValidationStatus {
        self.status
    }

    /// Backend-reported convergence flag.
    pub const fn converged(&self) -> bool {
        self.converged
    }

    /// Whether dimensions and values passed backend-output validation.
    pub const fn shape_and_finite_values_valid(&self) -> bool {
        self.shape_and_finite_values_valid
    }

    /// Failure reasons.
    pub fn reasons(&self) -> &[String] {
        &self.reasons
    }

    /// Explicit limitations.
    pub fn limitations(&self) -> &[String] {
        &self.limitations
    }

    /// Fixed scope statement.
    pub const fn scope(&self) -> &'static str {
        self.scope
    }
}

/// Validates output shape, finite values and explicit convergence.
///
/// This is numerical usability validation only. It does not compare the result
/// with reference data and does not establish scientific correctness.
pub fn validate_backend_output_usability(
    request: &SinglePointRequest,
    output: &SinglePointOutput,
) -> BackendOutputValidationReport {
    let shape_result = output.validate_for_atom_count(request.atoms().len());
    let shape_and_finite_values_valid = shape_result.is_ok();
    let mut reasons = Vec::new();
    if let Err(error) = shape_result {
        reasons.push(error.to_string());
    }
    if !output.converged() {
        reasons.push("backend output is explicitly marked as not converged".to_owned());
    }
    let valid = shape_and_finite_values_valid && output.converged();
    BackendOutputValidationReport {
        status: if valid {
            ValidationStatus::Pass
        } else {
            ValidationStatus::Fail
        },
        converged: output.converged(),
        shape_and_finite_values_valid,
        reasons,
        limitations: vec![
            "Shape, finiteness and convergence checks are necessary input/output hygiene only; they do not validate chemical accuracy.".to_owned(),
        ],
        scope: VALIDATION_SCOPE_NOTE,
    }
}

/// Explicit geometry type/provenance of coordinates being compared.
///
/// These labels are semantically distinct. In particular, an equilibrium `re`
/// geometry is not interchangeable with vibrationally averaged or effective
/// `r0`, substitution `rs`, thermal-average `rg`, or unclear legacy geometry.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ObservedGeometryKind {
    /// Equilibrium internuclear geometry (`re`).
    EquilibriumRe,
    /// A backend- or method-dependent computed equilibrium/stationary-point geometry.
    ComputedEquilibrium,
    /// Coordinates are the static reference-case input construction. This validates
    /// input construction/fidelity only, not backend geometry prediction.
    ReferenceInputConstruction,
    /// Vibrationally averaged effective ground-state geometry (`r0`).
    VibrationallyAveragedR0,
    /// Substitution geometry (`rs`).
    SubstitutionRs,
    /// Thermal-average geometry (`rg`).
    ThermalAverageRg,
    /// Legacy spectroscopic geometry whose precise operational type is unclear.
    LegacySpectroscopicTypeUnclear,
    /// A single isolated atom conventionally placed at a point.
    IsolatedAtomPoint,
    /// Geometry type/provenance was not supplied.
    Unspecified,
}

impl ObservedGeometryKind {
    /// Stable label for reports.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EquilibriumRe => "re",
            Self::ComputedEquilibrium => "computed equilibrium",
            Self::ReferenceInputConstruction => "reference input construction",
            Self::VibrationallyAveragedR0 => "r0 vibrationally averaged",
            Self::SubstitutionRs => "rs substitution",
            Self::ThermalAverageRg => "rg thermal average",
            Self::LegacySpectroscopicTypeUnclear => "legacy spectroscopic, type unclear",
            Self::IsolatedAtomPoint => "isolated atom point",
            Self::Unspecified => "unspecified",
        }
    }
}

/// Relationship between reference and observed geometry types.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum GeometryKindCompatibility {
    /// Geometry types are conceptually compatible for the limited screen.
    Compatible,
    /// Numerical observables may be extracted, but unclear or missing typing
    /// prevents an unqualified pass. Numeric outcomes remain explicitly visible.
    Qualified,
    /// Known geometry types are distinct (for example `re` versus `r0`), so a
    /// scientific comparison is not asserted.
    Incompatible,
    /// There is no internal geometry to compare.
    NotApplicableNoInternalGeometry,
}

/// Structured result for one symmetry-equivalent observable group.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservableGroupValidationReport {
    label: &'static str,
    kind: ObservableKind,
    reference_value: f64,
    reference_value_status: ReferenceValueStatus,
    screening_limit: f64,
    values: Option<Vec<f64>>,
    max_abs_deviation: Option<f64>,
    max_pairwise_spread: Option<f64>,
    within_screening_limit: Option<bool>,
    status: ValidationStatus,
    extraction_error: Option<String>,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

impl ObservableGroupValidationReport {
    /// Human-readable group label.
    pub const fn label(&self) -> &'static str {
        self.label
    }

    /// Observable kind.
    pub const fn kind(&self) -> ObservableKind {
        self.kind
    }

    /// Reference value in the observable unit.
    pub const fn reference_value(&self) -> f64 {
        self.reference_value
    }

    /// Directly reported versus construction/symmetry-derived status.
    pub const fn reference_value_status(&self) -> ReferenceValueStatus {
        self.reference_value_status
    }

    /// Provisional screening limit in the observable unit.
    pub const fn screening_limit(&self) -> f64 {
        self.screening_limit
    }

    /// Extracted member values in group member order when extraction succeeded.
    pub fn values(&self) -> Option<&[f64]> {
        self.values.as_deref()
    }

    /// Maximum absolute deviation from the reference value when extraction succeeded.
    pub const fn max_abs_deviation(&self) -> Option<f64> {
        self.max_abs_deviation
    }

    /// Maximum spread among symmetry-equivalent members when extraction succeeded.
    pub const fn max_pairwise_spread(&self) -> Option<f64> {
        self.max_pairwise_spread
    }

    /// Numeric threshold outcome independent of qualified warning status.
    pub const fn within_screening_limit(&self) -> Option<bool> {
        self.within_screening_limit
    }

    /// Group screening status.
    pub const fn status(&self) -> ValidationStatus {
        self.status
    }

    /// Extraction/degeneracy error when present.
    pub fn extraction_error(&self) -> Option<&str> {
        self.extraction_error.as_deref()
    }

    /// Human-readable reasons.
    pub fn reasons(&self) -> &[String] {
        &self.reasons
    }

    /// Explicit limitations.
    pub fn limitations(&self) -> &[String] {
        &self.limitations
    }

    /// Fixed scope statement.
    pub const fn scope(&self) -> &'static str {
        self.scope
    }
}

/// Structured geometry-screening report for one reference case.
#[derive(Clone, Debug, PartialEq)]
pub struct GeometryValidationReport {
    status: ValidationStatus,
    case_id: ReferenceCaseId,
    reference_kind: GeometryReferenceKind,
    reference_note: &'static str,
    reference_source_labels: Vec<&'static str>,
    observed_geometry_kind: ObservedGeometryKind,
    kind_compatibility: GeometryKindCompatibility,
    group_results: Vec<ObservableGroupValidationReport>,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

impl GeometryValidationReport {
    /// Overall geometry-screening status.
    pub const fn status(&self) -> ValidationStatus {
        self.status
    }

    /// Reference case identifier.
    pub const fn case_id(&self) -> ReferenceCaseId {
        self.case_id
    }

    /// Explicit geometry reference type (`re`, unclear legacy, or isolated point).
    pub const fn reference_kind(&self) -> GeometryReferenceKind {
        self.reference_kind
    }

    /// Provenance/interpretation note from the reference case.
    pub const fn reference_note(&self) -> &'static str {
        self.reference_note
    }

    /// Labels of geometry provenance sources, when present.
    pub fn reference_source_labels(&self) -> &[&'static str] {
        &self.reference_source_labels
    }

    /// Caller-supplied type/provenance of the observed coordinates.
    pub const fn observed_geometry_kind(&self) -> ObservedGeometryKind {
        self.observed_geometry_kind
    }

    /// Compatibility classification of the two geometry types.
    pub const fn kind_compatibility(&self) -> GeometryKindCompatibility {
        self.kind_compatibility
    }

    /// Per-equivalence-group results.
    pub fn group_results(&self) -> &[ObservableGroupValidationReport] {
        &self.group_results
    }

    /// Human-readable reasons.
    pub fn reasons(&self) -> &[String] {
        &self.reasons
    }

    /// Explicit limitations.
    pub fn limitations(&self) -> &[String] {
        &self.limitations
    }

    /// Fixed scope statement.
    pub const fn scope(&self) -> &'static str {
        self.scope
    }
}

fn geometry_report_shell(
    case: &ReferenceCase,
    observed_geometry_kind: ObservedGeometryKind,
) -> GeometryValidationReport {
    GeometryValidationReport {
        status: ValidationStatus::NotComparable,
        case_id: case.id(),
        reference_kind: case.geometry_provenance().kind(),
        reference_note: case.geometry_provenance().note(),
        reference_source_labels: case
            .geometry_provenance()
            .sources()
            .iter()
            .map(|source| source.label())
            .collect(),
        observed_geometry_kind,
        kind_compatibility: GeometryKindCompatibility::Qualified,
        group_results: Vec::new(),
        reasons: Vec::new(),
        limitations: vec![
            GEOMETRY_ACCURACY_LIMITATION.to_owned(),
            case.geometry_provenance().note().to_owned(),
        ],
        scope: GEOMETRY_VALIDATION_SCOPE_NOTE,
    }
}

fn assess_geometry_kind_compatibility(
    reference: GeometryReferenceKind,
    observed: ObservedGeometryKind,
) -> (GeometryKindCompatibility, Vec<String>, Vec<String>) {
    let mut reasons = Vec::new();
    let mut limitations = Vec::new();

    let compatibility = match reference {
        GeometryReferenceKind::IsolatedAtomPoint => {
            reasons.push(
                "isolated-atom reference cases have no internal bond lengths or angles to screen"
                    .to_owned(),
            );
            GeometryKindCompatibility::NotApplicableNoInternalGeometry
        }
        GeometryReferenceKind::EquilibriumRe => match observed {
            ObservedGeometryKind::EquilibriumRe => GeometryKindCompatibility::Compatible,
            ObservedGeometryKind::ComputedEquilibrium => {
                limitations.push(
                    "A computed equilibrium geometry is method-dependent; screening it against experimental re is not an experimental accuracy certification.".to_owned(),
                );
                GeometryKindCompatibility::Compatible
            }
            ObservedGeometryKind::ReferenceInputConstruction => {
                limitations.push(
                    "Reference-input coordinates check construction/input fidelity only; a single-point backend does not predict a geometry by reproducing its input.".to_owned(),
                );
                GeometryKindCompatibility::Compatible
            }
            ObservedGeometryKind::VibrationallyAveragedR0
            | ObservedGeometryKind::SubstitutionRs
            | ObservedGeometryKind::ThermalAverageRg => {
                reasons.push(format!(
                    "reference geometry is equilibrium re, but observed coordinates are {}; these geometry types are not interchangeable",
                    observed.as_str()
                ));
                GeometryKindCompatibility::Incompatible
            }
            ObservedGeometryKind::LegacySpectroscopicTypeUnclear
            | ObservedGeometryKind::Unspecified => {
                limitations.push(
                    "Observed geometry type is unclear or unspecified, so numerical agreement cannot become an unqualified re comparison.".to_owned(),
                );
                GeometryKindCompatibility::Qualified
            }
            ObservedGeometryKind::IsolatedAtomPoint => {
                reasons.push(
                    "an isolated-atom point cannot be compared with a molecular equilibrium geometry"
                        .to_owned(),
                );
                GeometryKindCompatibility::Incompatible
            }
        },
        GeometryReferenceKind::LegacySpectroscopicTypeUnclear => match observed {
            ObservedGeometryKind::IsolatedAtomPoint => {
                reasons.push(
                    "an isolated-atom point cannot be compared with a molecular legacy spectroscopic geometry"
                        .to_owned(),
                );
                GeometryKindCompatibility::Incompatible
            }
            ObservedGeometryKind::ReferenceInputConstruction => {
                limitations.push(
                    "The reference geometry type is unclear; matching these coordinates validates only use of the owner-approved legacy input values, not equilibrium-structure agreement.".to_owned(),
                );
                GeometryKindCompatibility::Qualified
            }
            _ => {
                limitations.push(
                    "The reference geometry is legacy spectroscopic data of unclear type (re/r0/rs/rg not established); numerical deviations are screening information only and cannot support an unqualified pass.".to_owned(),
                );
                GeometryKindCompatibility::Qualified
            }
        },
    };

    (compatibility, reasons, limitations)
}

/// Compares coordinates with the symmetry-equivalent geometric observables of a
/// reference case.
///
/// Known unlike geometry types (for example equilibrium `re` versus `r0`, `rs`
/// or `rg`) are not compared as pass/fail science. Unclear or unspecified typing
/// produces qualified warning outcomes when numeric extraction is possible; the
/// raw numeric threshold outcome remains available in each group report.
pub fn validate_geometry_against_reference(
    case: &ReferenceCase,
    candidate_positions_angstrom: &[[f64; 3]],
    observed_geometry_kind: ObservedGeometryKind,
) -> GeometryValidationReport {
    let mut report = geometry_report_shell(case, observed_geometry_kind);
    let (kind_compatibility, mut kind_reasons, kind_limitations) =
        assess_geometry_kind_compatibility(
            case.geometry_provenance().kind(),
            observed_geometry_kind,
        );
    report.kind_compatibility = kind_compatibility;
    report.reasons.append(&mut kind_reasons);
    report.limitations.extend(kind_limitations);

    if kind_compatibility == GeometryKindCompatibility::Incompatible {
        report.status = ValidationStatus::NotComparable;
        return report;
    }
    if candidate_positions_angstrom.len() != case.atom_count() {
        report.status = ValidationStatus::NotComparable;
        report.reasons.push(format!(
            "candidate geometry has {} atoms but reference case {} has {}",
            candidate_positions_angstrom.len(),
            case.formula(),
            case.atom_count()
        ));
        return report;
    }
    if kind_compatibility == GeometryKindCompatibility::NotApplicableNoInternalGeometry {
        report.status = ValidationStatus::Warning;
        return report;
    }
    if case.screened_observable_groups().is_empty() {
        report.status = ValidationStatus::Warning;
        report.reasons.push(
            "reference case has no screened internal-coordinate observable groups".to_owned(),
        );
        return report;
    }

    let qualified = kind_compatibility == GeometryKindCompatibility::Qualified;
    let mut aggregate = ValidationStatus::Pass;
    for group in case.screened_observable_groups() {
        let mut limitations = vec![GEOMETRY_ACCURACY_LIMITATION.to_owned()];
        if group.reference_value_status() == ReferenceValueStatus::ConstructionOrSymmetryDerived {
            limitations.push(
                "This numerical reference value is construction/symmetry-derived and is not an independent experimental measurement.".to_owned(),
            );
        }
        if qualified {
            limitations.push(
                "Geometry typing is qualified or unclear; the numeric threshold outcome is informational screening evidence, not an unqualified pass.".to_owned(),
            );
        }

        match extract_observable_group(candidate_positions_angstrom, group) {
            Ok(values) => {
                let deviation_result = max_abs_deviation(&values, group.reference_value());
                let spread_result = max_pairwise_spread(&values);
                match (deviation_result, spread_result) {
                    (Ok(max_deviation), Ok(max_spread)) => {
                        let within_limit = max_deviation <= group.screening_limit();
                        let mut status = if within_limit {
                            ValidationStatus::Pass
                        } else {
                            ValidationStatus::Fail
                        };
                        let mut reasons = Vec::new();
                        if within_limit && qualified {
                            status = ValidationStatus::Warning;
                            reasons.push(
                                "numeric deviations are within the screening limit but geometry typing is qualified or unclear".to_owned(),
                            );
                        } else if !within_limit {
                            reasons.push(format!(
                                "maximum absolute deviation {:.6e} exceeds the provisional screening limit {:.6e} {}",
                                max_deviation,
                                group.screening_limit(),
                                group.kind().unit()
                            ));
                        }
                        aggregate = aggregate.combine(status);
                        report.group_results.push(ObservableGroupValidationReport {
                            label: group.label(),
                            kind: group.kind(),
                            reference_value: group.reference_value(),
                            reference_value_status: group.reference_value_status(),
                            screening_limit: group.screening_limit(),
                            values: Some(values),
                            max_abs_deviation: Some(max_deviation),
                            max_pairwise_spread: Some(max_spread),
                            within_screening_limit: Some(within_limit),
                            status,
                            extraction_error: None,
                            reasons,
                            limitations,
                            scope: GEOMETRY_VALIDATION_SCOPE_NOTE,
                        });
                    }
                    (Err(error), _) | (_, Err(error)) => {
                        aggregate = aggregate.combine(ValidationStatus::NotComparable);
                        report.group_results.push(ObservableGroupValidationReport {
                            label: group.label(),
                            kind: group.kind(),
                            reference_value: group.reference_value(),
                            reference_value_status: group.reference_value_status(),
                            screening_limit: group.screening_limit(),
                            values: Some(values),
                            max_abs_deviation: None,
                            max_pairwise_spread: None,
                            within_screening_limit: None,
                            status: ValidationStatus::NotComparable,
                            extraction_error: Some(error.to_string()),
                            reasons: vec![format!(
                                "derived deviation/spread could not be computed: {error}"
                            )],
                            limitations,
                            scope: GEOMETRY_VALIDATION_SCOPE_NOTE,
                        });
                    }
                }
            }
            Err(error) => {
                aggregate = aggregate.combine(ValidationStatus::NotComparable);
                report.group_results.push(ObservableGroupValidationReport {
                    label: group.label(),
                    kind: group.kind(),
                    reference_value: group.reference_value(),
                    reference_value_status: group.reference_value_status(),
                    screening_limit: group.screening_limit(),
                    values: None,
                    max_abs_deviation: None,
                    max_pairwise_spread: None,
                    within_screening_limit: None,
                    status: ValidationStatus::NotComparable,
                    extraction_error: Some(error.to_string()),
                    reasons: vec![format!("observable group could not be extracted: {error}")],
                    limitations,
                    scope: GEOMETRY_VALIDATION_SCOPE_NOTE,
                });
            }
        }
    }
    report.status = aggregate;
    report
}

/// Validates request coordinates against a reference case after checking exact
/// chemical identity/order, charge and multiplicity.
pub fn validate_request_geometry_against_reference(
    request: &SinglePointRequest,
    case: &ReferenceCase,
    observed_geometry_kind: ObservedGeometryKind,
) -> GeometryValidationReport {
    let input = assess_reference_input_compatibility(request, case);
    if input.status() != ValidationStatus::Pass {
        let mut report = geometry_report_shell(case, observed_geometry_kind);
        report.status = ValidationStatus::NotComparable;
        report.reasons.push(
            "request is not chemically/electronically compatible with the reference case"
                .to_owned(),
        );
        report.reasons.extend(input.reasons().iter().cloned());
        // The geometry-type relationship is a type-level property of the
        // reference case and the caller-supplied observed kind; it is honestly
        // assessable even when the chemical input itself is not comparable, so
        // the report must not silently keep the shell's placeholder default.
        let (kind_compatibility, mut kind_reasons, kind_limitations) =
            assess_geometry_kind_compatibility(
                case.geometry_provenance().kind(),
                observed_geometry_kind,
            );
        report.kind_compatibility = kind_compatibility;
        report.reasons.append(&mut kind_reasons);
        report.limitations.extend(kind_limitations);
        return report;
    }
    validate_geometry_against_reference(
        case,
        &request_coordinates_angstrom(request),
        observed_geometry_kind,
    )
}

/// Errors while constructing a vetted energy-regression reference record.
#[derive(Clone, Debug, PartialEq)]
pub enum EnergyRegressionReferenceError {
    /// Reference energy was NaN or infinite.
    NonFiniteEnergy {
        /// Invalid energy in hartree.
        energy_hartree: f64,
    },
    /// Energy tolerance was negative, NaN or infinite.
    InvalidEnergyTolerance {
        /// Invalid tolerance in hartree.
        tolerance_hartree: f64,
    },
    /// Geometry tolerance was negative, NaN or infinite.
    InvalidGeometryTolerance {
        /// Length tolerance in angstroms.
        length_tolerance_angstrom: f64,
        /// Angle tolerance in degrees.
        angle_tolerance_degrees: f64,
    },
    /// Source/provenance label was empty.
    EmptySourceLabel,
    /// An additional limitation string was empty.
    EmptyLimitation,
}

impl fmt::Display for EnergyRegressionReferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NonFiniteEnergy { energy_hartree } => {
                write!(f, "reference energy {energy_hartree} hartree is not finite")
            }
            Self::InvalidEnergyTolerance { tolerance_hartree } => write!(
                f,
                "energy-regression tolerance {tolerance_hartree} hartree is negative or non-finite"
            ),
            Self::InvalidGeometryTolerance {
                length_tolerance_angstrom,
                angle_tolerance_degrees,
            } => write!(
                f,
                "geometry-regression tolerances {length_tolerance_angstrom} Å and {angle_tolerance_degrees}° must be finite and nonnegative"
            ),
            Self::EmptySourceLabel => write!(f, "energy-reference source label is empty"),
            Self::EmptyLimitation => {
                write!(f, "energy-reference limitation strings must be non-empty")
            }
        }
    }
}

impl Error for EnergyRegressionReferenceError {}

/// Geometry deviations tolerated when establishing that a regression input is
/// the same reference-case geometry.
///
/// These tolerances are part of a vetted reference record. They are not invented
/// by this module and need not equal the provisional geometry-screening limits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyRegressionGeometryTolerances {
    length_tolerance_angstrom: f64,
    angle_tolerance_degrees: f64,
}

impl EnergyRegressionGeometryTolerances {
    /// Constructs finite nonnegative geometry tolerances.
    pub fn new(
        length_tolerance_angstrom: f64,
        angle_tolerance_degrees: f64,
    ) -> Result<Self, EnergyRegressionReferenceError> {
        if !length_tolerance_angstrom.is_finite()
            || !angle_tolerance_degrees.is_finite()
            || length_tolerance_angstrom < 0.0
            || angle_tolerance_degrees < 0.0
        {
            return Err(EnergyRegressionReferenceError::InvalidGeometryTolerance {
                length_tolerance_angstrom,
                angle_tolerance_degrees,
            });
        }
        Ok(Self {
            length_tolerance_angstrom,
            angle_tolerance_degrees,
        })
    }

    /// Bond-length tolerance in angstroms.
    pub const fn length_tolerance_angstrom(self) -> f64 {
        self.length_tolerance_angstrom
    }

    /// Angle tolerance in degrees.
    pub const fn angle_tolerance_degrees(self) -> f64 {
        self.angle_tolerance_degrees
    }
}

/// A caller-supplied vetted same-code regression energy point.
///
/// No instances of this type are shipped or fabricated by this module. Future
/// reference data must be vetted externally and must carry exact provenance,
/// tolerance, source label, geometry tolerances and limitations.
#[derive(Clone, Debug, PartialEq)]
pub struct EnergyRegressionReference {
    case_id: ReferenceCaseId,
    energy_hartree: f64,
    tolerance_hartree: f64,
    geometry_tolerances: EnergyRegressionGeometryTolerances,
    provenance: BackendRunProvenance,
    source_label: String,
    limitations: Vec<String>,
}

impl EnergyRegressionReference {
    /// Constructs a vetted regression-energy record. The source label must
    /// identify the vetting provenance; synthetic labels should be used only in tests.
    pub fn new(
        case_id: ReferenceCaseId,
        energy_hartree: f64,
        tolerance_hartree: f64,
        geometry_tolerances: EnergyRegressionGeometryTolerances,
        provenance: BackendRunProvenance,
        source_label: impl Into<String>,
        limitations: Vec<String>,
    ) -> Result<Self, EnergyRegressionReferenceError> {
        if !energy_hartree.is_finite() {
            return Err(EnergyRegressionReferenceError::NonFiniteEnergy { energy_hartree });
        }
        if !tolerance_hartree.is_finite() || tolerance_hartree < 0.0 {
            return Err(EnergyRegressionReferenceError::InvalidEnergyTolerance {
                tolerance_hartree,
            });
        }
        let source_label = source_label.into();
        if source_label.trim().is_empty() {
            return Err(EnergyRegressionReferenceError::EmptySourceLabel);
        }
        if limitations
            .iter()
            .any(|limitation| limitation.trim().is_empty())
        {
            return Err(EnergyRegressionReferenceError::EmptyLimitation);
        }
        Ok(Self {
            case_id,
            energy_hartree,
            tolerance_hartree,
            geometry_tolerances,
            provenance,
            source_label,
            limitations,
        })
    }

    /// Reference case this energy belongs to.
    pub const fn case_id(&self) -> ReferenceCaseId {
        self.case_id
    }

    /// Vetted regression energy in hartree.
    pub const fn energy_hartree(&self) -> f64 {
        self.energy_hartree
    }

    /// Allowed absolute energy difference in hartree.
    pub const fn tolerance_hartree(&self) -> f64 {
        self.tolerance_hartree
    }

    /// Input-geometry match tolerances for this energy point.
    pub const fn geometry_tolerances(&self) -> EnergyRegressionGeometryTolerances {
        self.geometry_tolerances
    }

    /// Exact provenance required for compatibility.
    pub fn provenance(&self) -> &BackendRunProvenance {
        &self.provenance
    }

    /// Source/vetting label.
    pub fn source_label(&self) -> &str {
        &self.source_label
    }

    /// Additional vetted-data limitations.
    pub fn limitations(&self) -> &[String] {
        &self.limitations
    }
}

/// Structured same-code energy-regression report.
#[derive(Clone, Debug, PartialEq)]
pub struct EnergyRegressionReport {
    status: ValidationStatus,
    case_id: ReferenceCaseId,
    reference_case_id: Option<ReferenceCaseId>,
    source_label: Option<String>,
    observed_energy_hartree: Option<f64>,
    reference_energy_hartree: Option<f64>,
    signed_difference_hartree: Option<f64>,
    abs_difference_hartree: Option<f64>,
    tolerance_hartree: Option<f64>,
    within_tolerance: Option<bool>,
    provenance_compatibility: Option<ProvenanceCompatibilityReport>,
    geometry_validation: Option<GeometryValidationReport>,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

impl EnergyRegressionReport {
    /// Overall regression-screening status.
    pub const fn status(&self) -> ValidationStatus {
        self.status
    }

    /// Reference case being validated.
    pub const fn case_id(&self) -> ReferenceCaseId {
        self.case_id
    }

    /// Case identifier carried by the energy reference, when one was supplied.
    pub const fn reference_case_id(&self) -> Option<ReferenceCaseId> {
        self.reference_case_id
    }

    /// Vetting/source label when a reference was supplied.
    pub fn source_label(&self) -> Option<&str> {
        self.source_label.as_deref()
    }

    /// Observed total energy in hartree.
    pub const fn observed_energy_hartree(&self) -> Option<f64> {
        self.observed_energy_hartree
    }

    /// Reference total energy in hartree.
    pub const fn reference_energy_hartree(&self) -> Option<f64> {
        self.reference_energy_hartree
    }

    /// `observed - reference` in hartree when a compatible numeric comparison was made.
    pub const fn signed_difference_hartree(&self) -> Option<f64> {
        self.signed_difference_hartree
    }

    /// Absolute energy difference in hartree when comparable.
    pub const fn abs_difference_hartree(&self) -> Option<f64> {
        self.abs_difference_hartree
    }

    /// Allowed absolute difference in hartree.
    pub const fn tolerance_hartree(&self) -> Option<f64> {
        self.tolerance_hartree
    }

    /// Numeric tolerance outcome independent of any report qualification.
    pub const fn within_tolerance(&self) -> Option<bool> {
        self.within_tolerance
    }

    /// Strict provenance compatibility assessment when a reference was assessed.
    pub fn provenance_compatibility(&self) -> Option<&ProvenanceCompatibilityReport> {
        self.provenance_compatibility.as_ref()
    }

    /// Reference-input geometry screening evidence when assessed.
    pub fn geometry_validation(&self) -> Option<&GeometryValidationReport> {
        self.geometry_validation.as_ref()
    }

    /// Human-readable reasons.
    pub fn reasons(&self) -> &[String] {
        &self.reasons
    }

    /// Explicit limitations, including propagated reference-data limitations.
    pub fn limitations(&self) -> &[String] {
        &self.limitations
    }

    /// Fixed scope statement.
    pub const fn scope(&self) -> &'static str {
        self.scope
    }
}

fn regression_geometry_within_tolerances(
    geometry: &GeometryValidationReport,
    geometry_groups_required: bool,
    tolerances: EnergyRegressionGeometryTolerances,
) -> bool {
    if !geometry_groups_required {
        return true;
    }
    if geometry.group_results().is_empty() {
        return false;
    }
    geometry.group_results().iter().all(|group| {
        let Some(max_deviation) = group.max_abs_deviation() else {
            return false;
        };
        let tolerance = match group.kind() {
            ObservableKind::BondLength => tolerances.length_tolerance_angstrom(),
            ObservableKind::BondAngle => tolerances.angle_tolerance_degrees(),
        };
        max_deviation <= tolerance
    })
}

/// Validates an observed total energy against a caller-supplied vetted same-code
/// regression reference.
///
/// If `reference` is `None`, the result is explicitly `NotComparable`; this
/// module does not invent reference energies. Numeric differences are computed
/// only after input compatibility, output usability, strict exact provenance,
/// and reference-geometry matching have all been established.
pub fn validate_energy_regression(
    case: &ReferenceCase,
    request: &SinglePointRequest,
    output: &SinglePointOutput,
    observed_provenance: &BackendRunProvenance,
    reference: Option<&EnergyRegressionReference>,
) -> EnergyRegressionReport {
    let mut limitations = vec![
        ENERGY_ACCURACY_LIMITATION.to_owned(),
        case.energy_reference_note().to_owned(),
        "Regression geometry matching uses the tolerances supplied with the vetted energy reference; it does not prove exact numerical identity of coordinates.".to_owned(),
    ];
    if let Some(reference) = reference {
        limitations.extend(reference.limitations().iter().cloned());
    }

    let mut report = EnergyRegressionReport {
        status: ValidationStatus::Pass,
        case_id: case.id(),
        reference_case_id: reference.map(EnergyRegressionReference::case_id),
        source_label: reference.map(|value| value.source_label().to_owned()),
        observed_energy_hartree: Some(output.energy_hartree()),
        reference_energy_hartree: reference.map(EnergyRegressionReference::energy_hartree),
        signed_difference_hartree: None,
        abs_difference_hartree: None,
        tolerance_hartree: reference.map(EnergyRegressionReference::tolerance_hartree),
        within_tolerance: None,
        provenance_compatibility: None,
        geometry_validation: None,
        reasons: Vec::new(),
        limitations,
        scope: ENERGY_REGRESSION_SCOPE_NOTE,
    };

    let output_validation = validate_backend_output_usability(request, output);
    if output_validation.status() != ValidationStatus::Pass {
        report.status = ValidationStatus::Fail;
        report
            .reasons
            .push("backend output is not numerically usable for energy regression".to_owned());
        report
            .reasons
            .extend(output_validation.reasons().iter().cloned());
        return report;
    }

    let input = assess_reference_input_compatibility(request, case);
    if input.status() != ValidationStatus::Pass {
        report.status = ValidationStatus::NotComparable;
        report.reasons.push(
            "request is not chemically/electronically compatible with the reference case"
                .to_owned(),
        );
        report.reasons.extend(input.reasons().iter().cloned());
        return report;
    }

    let Some(reference) = reference else {
        report.status = ValidationStatus::NotComparable;
        report.reasons.push(
            "no vetted same-code regression energy reference was supplied; no reference energy was fabricated".to_owned(),
        );
        return report;
    };
    if reference.case_id() != case.id() {
        report.status = ValidationStatus::NotComparable;
        report.reasons.push(format!(
            "energy reference belongs to {:?}, not {:?}",
            reference.case_id(),
            case.id()
        ));
        return report;
    }

    let provenance = assess_provenance_compatibility(
        observed_provenance,
        reference.provenance(),
        ProvenanceCompatibilityMode::EnergyRegression,
    );
    report.provenance_compatibility = Some(provenance.clone());
    if provenance.status() != ValidationStatus::Pass {
        report.status = ValidationStatus::NotComparable;
        report.reasons.push(
            "exact same-code/method/version/settings provenance was not established for energy regression".to_owned(),
        );
        report.reasons.extend(provenance.reasons().iter().cloned());
        return report;
    }

    let geometry = validate_geometry_against_reference(
        case,
        &request_coordinates_angstrom(request),
        ObservedGeometryKind::ReferenceInputConstruction,
    );
    report.geometry_validation = Some(geometry.clone());
    let geometry_matches = regression_geometry_within_tolerances(
        &geometry,
        !case.screened_observable_groups().is_empty(),
        reference.geometry_tolerances(),
    );
    if !geometry_matches {
        report.status = ValidationStatus::NotComparable;
        report.reasons.push(
            "request geometry does not match the reference-case internal geometry within the vetted energy-reference tolerances".to_owned(),
        );
        return report;
    }

    let signed_difference = output.energy_hartree() - reference.energy_hartree();
    let abs_difference = signed_difference.abs();
    if !signed_difference.is_finite() || !abs_difference.is_finite() {
        report.status = ValidationStatus::NotComparable;
        report.reasons.push(
            "energy difference overflowed or became non-finite even though both inputs were finite"
                .to_owned(),
        );
        return report;
    }
    report.signed_difference_hartree = Some(signed_difference);
    report.abs_difference_hartree = Some(abs_difference);
    let within_tolerance = abs_difference <= reference.tolerance_hartree();
    report.within_tolerance = Some(within_tolerance);
    if within_tolerance {
        report.status = ValidationStatus::Pass;
    } else {
        report.status = ValidationStatus::Fail;
        report.reasons.push(format!(
            "absolute energy regression difference {:.6e} hartree exceeds tolerance {:.6e} hartree",
            abs_difference,
            reference.tolerance_hartree()
        ));
    }
    report
}

/// Direction of one Cartesian finite-difference displacement.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum FiniteDifferenceDirection {
    /// Positive displacement `+h`.
    Positive,
    /// Negative displacement `-h`.
    Negative,
}

impl FiniteDifferenceDirection {
    /// Stable machine-readable label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Positive => "positive",
            Self::Negative => "negative",
        }
    }

    const fn signed_multiplier(self) -> f64 {
        match self {
            Self::Positive => 1.0,
            Self::Negative => -1.0,
        }
    }
}

/// One finite-difference evaluation in a deterministic central-difference plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct FiniteDifferenceEvaluationPoint {
    atom_index: usize,
    component_index: usize,
    direction: FiniteDifferenceDirection,
}

impl FiniteDifferenceEvaluationPoint {
    /// Zero-based atom index.
    pub const fn atom_index(&self) -> usize {
        self.atom_index
    }

    /// Cartesian component index: 0=x, 1=y, 2=z.
    pub const fn component_index(&self) -> usize {
        self.component_index
    }

    /// Positive or negative displacement direction.
    pub const fn direction(&self) -> FiniteDifferenceDirection {
        self.direction
    }
}

/// Errors while constructing a finite-difference evaluation plan.
#[derive(Clone, Debug, PartialEq)]
pub enum FiniteDifferencePlanError {
    /// A backend validation plan requires at least one atom.
    EmptyGeometry,
    /// Displacement was zero, negative, NaN or infinite.
    InvalidDisplacement {
        /// Invalid displacement in bohr.
        displacement_bohr: f64,
    },
    /// Input coordinate was NaN or infinite.
    NonFiniteCoordinate {
        /// Zero-based atom index.
        atom_index: usize,
        /// Cartesian component index.
        component_index: usize,
    },
    /// Adding the displacement overflowed or otherwise became non-finite.
    NonFiniteDisplacedCoordinate {
        /// Zero-based atom index.
        atom_index: usize,
        /// Cartesian component index.
        component_index: usize,
    },
}

impl fmt::Display for FiniteDifferencePlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyGeometry => write!(
                f,
                "cannot construct a finite-difference plan for an empty geometry"
            ),
            Self::InvalidDisplacement { displacement_bohr } => write!(
                f,
                "finite-difference displacement {displacement_bohr} bohr must be finite and positive"
            ),
            Self::NonFiniteCoordinate {
                atom_index,
                component_index,
            } => write!(
                f,
                "coordinate component {component_index} of atom {atom_index} is not finite"
            ),
            Self::NonFiniteDisplacedCoordinate {
                atom_index,
                component_index,
            } => write!(
                f,
                "displaced coordinate component {component_index} of atom {atom_index} is not finite"
            ),
        }
    }
}

impl Error for FiniteDifferencePlanError {}

/// Backend-independent central-difference evaluation plan.
///
/// Coordinates are stored and emitted in angstroms because that is the backend
/// input unit. The displacement itself is specified in bohr so that the finite
/// difference quotient is directly in hartree/bohr. Evaluation ordering is
/// deterministic: for each atom, then x/y/z component, the positive displacement
/// immediately precedes the negative displacement.
#[derive(Clone, Debug, PartialEq)]
pub struct CentralDifferencePlan {
    central_positions_angstrom: Vec<[f64; 3]>,
    displacement_bohr: f64,
    displacement_angstrom: f64,
    evaluations: Vec<FiniteDifferenceEvaluationPoint>,
}

impl CentralDifferencePlan {
    /// Undisplaced positions in angstroms.
    pub fn central_positions_angstrom(&self) -> &[[f64; 3]] {
        &self.central_positions_angstrom
    }

    /// Coordinate displacement in bohr.
    pub const fn displacement_bohr(&self) -> f64 {
        self.displacement_bohr
    }

    /// Equivalent coordinate displacement in angstroms using the crate's fixed documented Bohr conversion.
    pub const fn displacement_angstrom(&self) -> f64 {
        self.displacement_angstrom
    }

    /// Evaluation specifications in deterministic energy-vector order.
    pub fn evaluations(&self) -> &[FiniteDifferenceEvaluationPoint] {
        &self.evaluations
    }

    /// Number of atoms in the plan.
    pub fn atom_count(&self) -> usize {
        self.central_positions_angstrom.len()
    }

    /// Number of displaced single-point evaluations, `6 * atom_count`.
    pub fn evaluation_count(&self) -> usize {
        self.evaluations.len()
    }

    /// Returns `(positive_index, negative_index)` in the energy vector for one atom/component.
    pub fn pair_indices(
        &self,
        atom_index: usize,
        component_index: usize,
    ) -> Option<(usize, usize)> {
        if atom_index >= self.atom_count() || component_index >= 3 {
            return None;
        }
        let positive = (atom_index * 3 + component_index) * 2;
        Some((positive, positive + 1))
    }

    /// Materializes positions in angstroms for one evaluation index.
    pub fn evaluation_positions_angstrom(&self, evaluation_index: usize) -> Option<Vec<[f64; 3]>> {
        let evaluation = self.evaluations.get(evaluation_index)?;
        let mut positions = self.central_positions_angstrom.clone();
        positions[evaluation.atom_index()][evaluation.component_index()] +=
            evaluation.direction().signed_multiplier() * self.displacement_angstrom;
        Some(positions)
    }
}

/// Constructs a central-difference plan without invoking any backend.
pub fn build_central_difference_plan(
    positions_angstrom: &[[f64; 3]],
    displacement_bohr: f64,
) -> Result<CentralDifferencePlan, FiniteDifferencePlanError> {
    if positions_angstrom.is_empty() {
        return Err(FiniteDifferencePlanError::EmptyGeometry);
    }
    if !displacement_bohr.is_finite() || displacement_bohr <= 0.0 {
        return Err(FiniteDifferencePlanError::InvalidDisplacement { displacement_bohr });
    }
    for (atom_index, position) in positions_angstrom.iter().enumerate() {
        for (component_index, component) in position.iter().copied().enumerate() {
            if !component.is_finite() {
                return Err(FiniteDifferencePlanError::NonFiniteCoordinate {
                    atom_index,
                    component_index,
                });
            }
        }
    }

    let displacement_angstrom = displacement_bohr * BOHR_ANGSTROMS;
    if !displacement_angstrom.is_finite() || displacement_angstrom <= 0.0 {
        return Err(FiniteDifferencePlanError::InvalidDisplacement { displacement_bohr });
    }

    let mut evaluations = Vec::with_capacity(positions_angstrom.len() * 6);
    for (atom_index, position) in positions_angstrom.iter().enumerate() {
        for (component_index, component) in position.iter().copied().enumerate() {
            for direction in [
                FiniteDifferenceDirection::Positive,
                FiniteDifferenceDirection::Negative,
            ] {
                let displaced = component + direction.signed_multiplier() * displacement_angstrom;
                if !displaced.is_finite() {
                    return Err(FiniteDifferencePlanError::NonFiniteDisplacedCoordinate {
                        atom_index,
                        component_index,
                    });
                }
                evaluations.push(FiniteDifferenceEvaluationPoint {
                    atom_index,
                    component_index,
                    direction,
                });
            }
        }
    }

    Ok(CentralDifferencePlan {
        central_positions_angstrom: positions_angstrom.to_vec(),
        displacement_bohr,
        displacement_angstrom,
        evaluations,
    })
}

/// Constructs a central-difference plan for a backend request.
pub fn central_difference_plan_for_request(
    request: &SinglePointRequest,
    displacement_bohr: f64,
) -> Result<CentralDifferencePlan, FiniteDifferencePlanError> {
    build_central_difference_plan(&request_coordinates_angstrom(request), displacement_bohr)
}

/// Terminal state of one planned displaced single-point evaluation.
///
/// This is execution-evidence bookkeeping, not a scientific pass/fail status.
/// In particular, `Success` means only that the backend returned converged,
/// finite, correctly shaped output usable as one energy/force evidence row.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum FiniteDifferenceEvaluationStatus {
    /// The backend returned output whose shape, finite values and convergence flag passed usability validation.
    Success,
    /// The backend call returned a non-cancellation error before usable output existed.
    BackendError,
    /// The backend returned output, but convergence, shape or finiteness validation failed.
    OutputNotUsable,
    /// The displaced input could not be constructed even though the plan itself was structurally valid.
    InputConstructionError,
    /// Cooperative cancellation prevented the displaced backend call, was reported by the backend as
    /// [`BackendError::Cancelled`], or was observed before an otherwise usable result could be
    /// accepted as successful evidence. Cancellation is control-flow bookkeeping, not scientific or
    /// backend-failure evidence. `wall_time`, `output` and `error` record whether a backend call had
    /// already been attempted or what it returned; no such evidence is fabricated for a call
    /// cancellation prevented.
    Cancelled,
    /// The evaluation was planned but never attempted. Execution is fail-fast, so rows after the first
    /// missing/unusable/cancelled evidence row remain explicitly unexecuted rather than being omitted or fabricated.
    NotExecuted,
}

impl FiniteDifferenceEvaluationStatus {
    /// Stable lowercase machine-readable label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::BackendError => "backend-error",
            Self::OutputNotUsable => "output-not-usable",
            Self::InputConstructionError => "input-construction-error",
            Self::Cancelled => "cancelled",
            Self::NotExecuted => "not-executed",
        }
    }
}

/// Completion state of a central-difference execution batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum FiniteDifferenceExecutionCompletion {
    /// Every planned displaced evaluation was attempted and produced usable evidence.
    Complete,
    /// Execution stopped at the first error or unusable output; later planned rows were not attempted.
    StoppedAfterFirstUnusableEvidence,
    /// Cooperative cancellation stopped execution before a complete accepted energy vector existed.
    /// Rows already accepted before the cancellation checkpoint remain honest partial evidence; the
    /// cancellation-boundary row is explicitly cancelled whether its call was prevented or had
    /// already returned, and later planned rows are not successful evidence.
    Cancelled,
    /// No backend evaluation was attempted because a structural precondition failed before execution.
    NotStarted,
}

impl FiniteDifferenceExecutionCompletion {
    /// Stable lowercase machine-readable label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::StoppedAfterFirstUnusableEvidence => "stopped-after-first-unusable-evidence",
            Self::Cancelled => "cancelled",
            Self::NotStarted => "not-started",
        }
    }
}

/// Structured outcome row for one planned displaced single-point evaluation.
///
/// The row preserves the exact displaced positions intended for the backend,
/// timing when a backend call was attempted, either the exact backend error or
/// the returned output plus independent usability validation, and explicit
/// reasons. A missing output is therefore distinguishable from a zero energy or
/// any other fabricated numeric value. Cancellation before a call records no
/// timing, output or backend error because none exists.
#[derive(Clone, Debug)]
pub struct FiniteDifferenceEvaluationOutcome {
    evaluation_index: usize,
    point: FiniteDifferenceEvaluationPoint,
    positions_angstrom: Vec<[f64; 3]>,
    status: FiniteDifferenceEvaluationStatus,
    wall_time: Option<Duration>,
    output: Option<SinglePointOutput>,
    output_validation: Option<BackendOutputValidationReport>,
    error: Option<BackendError>,
    reasons: Vec<String>,
}

impl FiniteDifferenceEvaluationOutcome {
    /// Zero-based index in the deterministic plan energy-vector order.
    pub const fn evaluation_index(&self) -> usize {
        self.evaluation_index
    }

    /// Atom/component/direction specification for this evaluation.
    pub const fn point(&self) -> FiniteDifferenceEvaluationPoint {
        self.point
    }

    /// Exact positions in angstroms intended for the backend request.
    pub fn positions_angstrom(&self) -> &[[f64; 3]] {
        &self.positions_angstrom
    }

    /// Terminal execution-evidence state.
    pub const fn status(&self) -> FiniteDifferenceEvaluationStatus {
        self.status
    }

    /// Wall time of the backend call when one was attempted.
    pub const fn wall_time(&self) -> Option<Duration> {
        self.wall_time
    }

    /// Backend output when the call returned one, including unusable output retained as evidence.
    /// Output on a `cancelled` row is raw returned data only; the row status prevents it from being
    /// accepted as successful finite-difference evidence.
    pub fn output(&self) -> Option<&SinglePointOutput> {
        self.output.as_ref()
    }

    /// Independent output usability validation when output was returned.
    pub fn output_validation(&self) -> Option<&BackendOutputValidationReport> {
        self.output_validation.as_ref()
    }

    /// Exact backend error when the call failed before usable output existed. A pre-call
    /// cancellation has no backend error because no backend call was made.
    pub fn error(&self) -> Option<&BackendError> {
        self.error.as_ref()
    }

    /// Explicit execution/evidence reasons. Successful rows normally have no reasons.
    pub fn reasons(&self) -> &[String] {
        &self.reasons
    }
}

/// Structured execution evidence for one backend-independent central-difference plan.
///
/// This report deliberately has no scientific pass/fail status. It records
/// whether the displaced calculations exist and are usable. Numerical screening
/// is a separate step requiring protocol-compliant metadata and a complete
/// energy vector.
#[derive(Clone, Debug)]
pub struct CentralDifferenceExecutionReport {
    plan: CentralDifferencePlan,
    plan_matches_request: bool,
    completion: FiniteDifferenceExecutionCompletion,
    termination_reason: Option<String>,
    outcomes: Vec<FiniteDifferenceEvaluationOutcome>,
    limitations: Vec<String>,
    scope: &'static str,
}

impl CentralDifferenceExecutionReport {
    /// Plan that was executed or explicitly not executed.
    pub fn plan(&self) -> &CentralDifferencePlan {
        &self.plan
    }

    /// Whether the plan's undisplaced positions exactly matched the request positions.
    pub const fn plan_matches_request(&self) -> bool {
        self.plan_matches_request
    }

    /// Batch completion state.
    pub const fn completion(&self) -> FiniteDifferenceExecutionCompletion {
        self.completion
    }

    /// Reason execution stopped or did not start, when applicable.
    pub fn termination_reason(&self) -> Option<&str> {
        self.termination_reason.as_deref()
    }

    /// All planned outcome rows in deterministic energy-vector order, including rows not attempted.
    pub fn outcomes(&self) -> &[FiniteDifferenceEvaluationOutcome] {
        &self.outcomes
    }

    /// Planned displaced evaluation count, normally `6 * atom_count`.
    pub fn planned_evaluation_count(&self) -> usize {
        self.outcomes.len()
    }

    /// Number of rows for which a backend call was attempted and returned control to this executor.
    ///
    /// Wall time is recorded exactly at that boundary. In particular, rows whose displaced call was
    /// prevented by cancellation and rows whose input construction failed before a call are not
    /// counted as attempted merely because they have a terminal row status.
    pub fn attempted_evaluation_count(&self) -> usize {
        self.outcomes
            .iter()
            .filter(|outcome| outcome.wall_time().is_some())
            .count()
    }

    /// Number of rows producing converged, finite, correctly shaped output.
    pub fn successful_evaluation_count(&self) -> usize {
        self.outcomes
            .iter()
            .filter(|outcome| outcome.status() == FiniteDifferenceEvaluationStatus::Success)
            .count()
    }

    /// Number of rows whose backend call returned a non-cancellation error.
    pub fn backend_error_evaluation_count(&self) -> usize {
        self.outcomes
            .iter()
            .filter(|outcome| outcome.status() == FiniteDifferenceEvaluationStatus::BackendError)
            .count()
    }

    /// Number of rows where cooperative cancellation prevented the displaced call or invalidated
    /// the row before acceptance. Attempted cancelled rows are distinguishable by their wall time,
    /// retained output or exact backend error.
    pub fn cancelled_evaluation_count(&self) -> usize {
        self.outcomes
            .iter()
            .filter(|outcome| outcome.status() == FiniteDifferenceEvaluationStatus::Cancelled)
            .count()
    }

    /// Number of rows whose returned output failed convergence, shape or finiteness validation.
    pub fn unusable_output_evaluation_count(&self) -> usize {
        self.outcomes
            .iter()
            .filter(|outcome| outcome.status() == FiniteDifferenceEvaluationStatus::OutputNotUsable)
            .count()
    }

    /// Number of rows whose displaced backend input could not be constructed.
    pub fn input_construction_error_evaluation_count(&self) -> usize {
        self.outcomes
            .iter()
            .filter(|outcome| {
                outcome.status() == FiniteDifferenceEvaluationStatus::InputConstructionError
            })
            .count()
    }

    /// Number of planned rows left in the explicit `not-executed` state.
    pub fn not_executed_evaluation_count(&self) -> usize {
        self.outcomes
            .iter()
            .filter(|outcome| outcome.status() == FiniteDifferenceEvaluationStatus::NotExecuted)
            .count()
    }

    /// Complete energy vector aligned with the plan when, and only when, every evaluation succeeded.
    ///
    /// No partial vector is returned for numerical differentiation because a
    /// missing value cannot be substituted honestly. Individual row outputs remain
    /// available as partial execution evidence.
    pub fn energy_vector_hartree(&self) -> Option<Vec<f64>> {
        if self.completion() != FiniteDifferenceExecutionCompletion::Complete {
            return None;
        }
        self.outcomes
            .iter()
            .map(|outcome| {
                if outcome.status() != FiniteDifferenceEvaluationStatus::Success {
                    return None;
                }
                outcome.output().map(SinglePointOutput::energy_hartree)
            })
            .collect()
    }

    /// Explicit limitations applying to this execution evidence.
    pub fn limitations(&self) -> &[String] {
        &self.limitations
    }

    /// Fixed scope statement.
    pub const fn scope(&self) -> &'static str {
        self.scope
    }
}

fn planned_finite_difference_outcome(
    plan: &CentralDifferencePlan,
    evaluation_index: usize,
    point: FiniteDifferenceEvaluationPoint,
) -> FiniteDifferenceEvaluationOutcome {
    let positions = plan
        .evaluation_positions_angstrom(evaluation_index)
        .unwrap_or_else(|| plan.central_positions_angstrom().to_vec());
    FiniteDifferenceEvaluationOutcome {
        evaluation_index,
        point,
        positions_angstrom: positions,
        status: FiniteDifferenceEvaluationStatus::NotExecuted,
        wall_time: None,
        output: None,
        output_validation: None,
        error: None,
        reasons: vec![
            "planned evaluation was not attempted; no energy, gradient or success evidence is fabricated".to_owned(),
        ],
    }
}

fn request_with_positions(
    request: &SinglePointRequest,
    positions_angstrom: &[[f64; 3]],
) -> Result<SinglePointRequest, String> {
    if positions_angstrom.len() != request.atoms().len() {
        return Err(format!(
            "displaced position row count {} does not match request atom count {}",
            positions_angstrom.len(),
            request.atoms().len()
        ));
    }
    let mut atoms = Vec::with_capacity(request.atoms().len());
    for (atom_index, (atom, [x, y, z])) in request
        .atoms()
        .iter()
        .zip(positions_angstrom.iter().copied())
        .enumerate()
    {
        let position = Position::new(x, y, z).map_err(|error| {
            format!("displaced position for atom index {atom_index} is invalid: {error}")
        })?;
        atoms.push(BackendGeometryAtom::new(
            atom.atom_id(),
            atom.atomic_number(),
            atom.element_symbol().to_owned(),
            position,
        ));
    }
    Ok(SinglePointRequest::new_with_solvation(
        atoms,
        request.total_charge_e(),
        request.multiplicity(),
        request.solvation_environment(),
    ))
}

fn mark_finite_difference_cancelled_before_call(
    outcome: &mut FiniteDifferenceEvaluationOutcome,
    evaluation_index: usize,
    completion: &mut FiniteDifferenceExecutionCompletion,
    termination_reason: &mut Option<String>,
) {
    outcome.status = FiniteDifferenceEvaluationStatus::Cancelled;
    outcome.reasons.clear();
    outcome.reasons.push(
        "cancellation was requested before the displaced backend call; the call was not attempted and no output, backend error or success evidence is fabricated".to_owned(),
    );
    *completion = FiniteDifferenceExecutionCompletion::Cancelled;
    *termination_reason = Some(format!(
        "execution was cancelled before evaluation index {evaluation_index}; that displaced call and all later planned evaluations were not attempted"
    ));
}

/// Executes every displaced single point in a central-difference plan until the
/// first missing/unusable/cancelled evidence row.
///
/// The function is intentionally explicit about execution: it calls
/// [`QuantumBackend::calculate_single_point`] on whatever backend object the
/// caller supplies. It does not inspect environment variables or perform
/// backend discovery. Real-backend use belongs behind an application/harness
/// execution gate; deterministic tests should supply a fake backend.
///
/// Execution is sequential and deterministic. It is fail-fast because a finite
/// difference vector with one missing/nonconverged/malformed energy can never
/// become complete by running later points. Later rows remain present with
/// `not-executed` status. Outputs returned by the backend are independently
/// checked for convergence, shape and finite values before their energies are
/// accepted. Cancellation is also checked independently of backend cooperation
/// before each displaced call and again after a backend returns but before an
/// otherwise usable row is accepted. Cancellation does not reclassify a genuine
/// backend error or independently unusable output; it prevents new calls and
/// prevents would-be successful rows from being accepted. A cancelled row is
/// control-flow evidence only and never contributes to a complete energy vector.
/// This is execution-evidence generation only; it is not scientific validation.
pub fn execute_central_difference_plan(
    backend: &dyn QuantumBackend,
    request: &SinglePointRequest,
    plan: &CentralDifferencePlan,
    cancel: &AtomicBool,
) -> CentralDifferenceExecutionReport {
    let mut outcomes: Vec<_> = plan
        .evaluations()
        .iter()
        .copied()
        .enumerate()
        .map(|(evaluation_index, point)| {
            planned_finite_difference_outcome(plan, evaluation_index, point)
        })
        .collect();
    let plan_matches_request =
        request_coordinates_angstrom(request) == plan.central_positions_angstrom();

    let mut completion = FiniteDifferenceExecutionCompletion::NotStarted;
    let mut termination_reason = None;

    if !plan_matches_request {
        termination_reason = Some(
            "the finite-difference plan central positions do not exactly match the undisplaced backend request; no displaced calculation was attempted".to_owned(),
        );
        for outcome in &mut outcomes {
            outcome.reasons.clear();
            outcome.reasons.push(
                "planned evaluation was not attempted because the plan/request central-geometry precondition failed".to_owned(),
            );
        }
    } else {
        completion = FiniteDifferenceExecutionCompletion::Complete;
        for (evaluation_index, outcome) in outcomes.iter_mut().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                mark_finite_difference_cancelled_before_call(
                    outcome,
                    evaluation_index,
                    &mut completion,
                    &mut termination_reason,
                );
                break;
            }

            let Some(positions) = plan.evaluation_positions_angstrom(evaluation_index) else {
                outcome.status = FiniteDifferenceEvaluationStatus::InputConstructionError;
                outcome.reasons.clear();
                outcome.reasons.push(format!(
                    "internal plan indexing error: evaluation index {evaluation_index} has no positions"
                ));
                completion = FiniteDifferenceExecutionCompletion::StoppedAfterFirstUnusableEvidence;
                termination_reason = Some(format!(
                    "execution stopped at evaluation index {evaluation_index}: displaced positions were missing"
                ));
                break;
            };

            let displaced_request = match request_with_positions(request, &positions) {
                Ok(displaced_request) => displaced_request,
                Err(error) => {
                    outcome.status = FiniteDifferenceEvaluationStatus::InputConstructionError;
                    outcome.reasons.clear();
                    outcome.reasons.push(error.clone());
                    completion =
                        FiniteDifferenceExecutionCompletion::StoppedAfterFirstUnusableEvidence;
                    termination_reason = Some(format!(
                        "execution stopped at evaluation index {evaluation_index}: {error}"
                    ));
                    break;
                }
            };

            // Input construction is deliberately not a cancellation checkpoint exemption:
            // if the request was superseded while the displaced input was being assembled,
            // the backend call itself is still prevented.
            if cancel.load(Ordering::Relaxed) {
                mark_finite_difference_cancelled_before_call(
                    outcome,
                    evaluation_index,
                    &mut completion,
                    &mut termination_reason,
                );
                break;
            }

            let started = Instant::now();
            let result = backend.calculate_single_point(&displaced_request, cancel);
            let wall_time = started.elapsed();
            outcome.wall_time = Some(wall_time);
            let cancellation_observed_after_backend_return = cancel.load(Ordering::Relaxed);
            match result {
                Ok(output) => {
                    let output_validation =
                        validate_backend_output_usability(&displaced_request, &output);
                    if output_validation.status() == ValidationStatus::Pass {
                        if cancellation_observed_after_backend_return
                            || cancel.load(Ordering::Relaxed)
                        {
                            outcome.status = FiniteDifferenceEvaluationStatus::Cancelled;
                            outcome.reasons.clear();
                            outcome.reasons.push(
                                "cancellation was observed after the backend returned but before this otherwise usable row was accepted; the output is retained as raw returned data, not successful finite-difference evidence".to_owned(),
                            );
                        } else {
                            outcome.status = FiniteDifferenceEvaluationStatus::Success;
                            outcome.reasons.clear();
                        }
                    } else {
                        outcome.status = FiniteDifferenceEvaluationStatus::OutputNotUsable;
                        outcome.reasons.clear();
                        outcome.reasons.push(
                            "backend returned output, but it is not usable as finite-difference evidence"
                                .to_owned(),
                        );
                        outcome
                            .reasons
                            .extend(output_validation.reasons().iter().cloned());
                    }
                    outcome.output_validation = Some(output_validation);
                    outcome.output = Some(output);
                }
                Err(error) => {
                    if error == BackendError::Cancelled {
                        outcome.status = FiniteDifferenceEvaluationStatus::Cancelled;
                        outcome.reasons.clear();
                        outcome.reasons.push(
                            "backend reported cancellation before producing usable output; the exact cancellation error is retained and no success evidence is fabricated".to_owned(),
                        );
                    } else {
                        outcome.status = FiniteDifferenceEvaluationStatus::BackendError;
                        outcome.reasons.clear();
                        outcome.reasons.push(format!(
                            "backend calculation did not produce usable output: {error}"
                        ));
                    }
                    outcome.error = Some(error);
                }
            }

            if outcome.status() == FiniteDifferenceEvaluationStatus::Cancelled {
                completion = FiniteDifferenceExecutionCompletion::Cancelled;
                termination_reason = Some(format!(
                    "execution was cancelled at evaluation index {evaluation_index}; later planned evaluations were not attempted"
                ));
                break;
            }
            if outcome.status() != FiniteDifferenceEvaluationStatus::Success {
                completion = FiniteDifferenceExecutionCompletion::StoppedAfterFirstUnusableEvidence;
                termination_reason = Some(format!(
                    "execution stopped at evaluation index {evaluation_index} with status `{}`; later planned evaluations were not attempted",
                    outcome.status().as_str()
                ));
                break;
            }
        }
    }

    CentralDifferenceExecutionReport {
        plan: plan.clone(),
        plan_matches_request,
        completion,
        termination_reason,
        outcomes,
        limitations: vec![
            "Finite-difference execution rows are execution evidence only; they are not force or energy accuracy validation.".to_owned(),
            "Execution is fail-fast: after the first backend error, nonconverged/malformed output, input-construction failure, or cancellation, later planned rows remain explicitly not executed.".to_owned(),
            "Cancellation is cooperative control-flow bookkeeping: a cancelled row is never successful evidence, and no output, error or timing is fabricated for a displaced call that cancellation prevented.".to_owned(),
            "A complete energy vector is a necessary input to numerical screening, but protocol metadata compliance and the separate analytic/finite-difference comparison still determine comparability.".to_owned(),
        ],
        scope: GRADIENT_SCREENING_SCOPE_NOTE,
    }
}

/// Constructs the exact central-difference plan for `request` and executes it.
///
/// This convenience function has the same explicit execution and honesty
/// contract as [`execute_central_difference_plan`]. Plan-construction errors are
/// returned before any backend call is made.
pub fn execute_central_difference_for_request(
    backend: &dyn QuantumBackend,
    request: &SinglePointRequest,
    displacement_bohr: f64,
    cancel: &AtomicBool,
) -> Result<CentralDifferenceExecutionReport, FiniteDifferencePlanError> {
    let plan = central_difference_plan_for_request(request, displacement_bohr)?;
    Ok(execute_central_difference_plan(
        backend, request, &plan, cancel,
    ))
}

/// Protocol metadata reported for an actual finite-difference run.
///
/// All fields are optional so incomplete provenance can be represented honestly.
/// When assessed against the owner-approved PySCF DFT protocol, every field is
/// required: central differences, exact displacement, sufficiently tight SCF
/// convergence, sufficiently high DFT grid level, and no grid pruning.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FiniteDifferenceRunMetadata {
    scheme: Option<FiniteDifferenceScheme>,
    displacement_bohr: Option<f64>,
    scf_conv_tol_hartree: Option<f64>,
    dft_grid_level: Option<u32>,
    dft_grid_pruning_policy: Option<PyscfDftGridPruningPolicy>,
}

impl FiniteDifferenceRunMetadata {
    /// Constructs fully specified metadata.
    pub const fn new(
        scheme: Option<FiniteDifferenceScheme>,
        displacement_bohr: Option<f64>,
        scf_conv_tol_hartree: Option<f64>,
        dft_grid_level: Option<u32>,
        dft_grid_pruning_policy: Option<PyscfDftGridPruningPolicy>,
    ) -> Self {
        Self {
            scheme,
            displacement_bohr,
            scf_conv_tol_hartree,
            dft_grid_level,
            dft_grid_pruning_policy,
        }
    }

    /// Constructs metadata with every field unknown.
    pub const fn unknown() -> Self {
        Self::new(None, None, None, None, None)
    }

    /// Finite-difference scheme.
    pub const fn scheme(&self) -> Option<FiniteDifferenceScheme> {
        self.scheme
    }

    /// Displacement in bohr.
    pub const fn displacement_bohr(&self) -> Option<f64> {
        self.displacement_bohr
    }

    /// SCF convergence tolerance in hartree.
    pub const fn scf_conv_tol_hartree(&self) -> Option<f64> {
        self.scf_conv_tol_hartree
    }

    /// DFT grid level.
    pub const fn dft_grid_level(&self) -> Option<u32> {
        self.dft_grid_level
    }

    /// DFT grid-pruning policy.
    pub const fn dft_grid_pruning_policy(&self) -> Option<PyscfDftGridPruningPolicy> {
        self.dft_grid_pruning_policy
    }
}

/// Exact owner-approved SCC accuracy multiplier for xTB finite-difference screening.
///
/// This is an exact protocol value, not a maximum or minimum. In particular,
/// the tighter value `0.0001` is numerically representable by xtb but is not
/// the owner-approved validation protocol value.
pub const XTB_FINITE_DIFFERENCE_SCC_ACCURACY: f64 = 0.01;

/// Owner-approved xTB finite-difference protocol metadata.
///
/// The protocol is deliberately narrower than a claim about xTB in general:
/// central differences, displacement exactly 0.001 bohr, the pinned native xtb
/// executable version, the pinned native GFN2-xTB method identity, and an
/// explicit `--acc 0.01` command-line setting for central and displaced points.
/// A tighter `--acc` value is a different protocol, even though it may be
/// numerically tighter, because exact provenance rather than informal "at least
/// as good" reasoning determines comparability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XtbFiniteDifferenceProtocol {
    scheme: FiniteDifferenceScheme,
    displacement_bohr: f64,
    scc_accuracy: f64,
    backend_version: &'static str,
    method_name: &'static str,
    note: &'static str,
}

impl XtbFiniteDifferenceProtocol {
    /// Required finite-difference scheme.
    pub const fn scheme(self) -> FiniteDifferenceScheme {
        self.scheme
    }

    /// Exact coordinate displacement in bohr.
    pub const fn displacement_bohr(self) -> f64 {
        self.displacement_bohr
    }

    /// Exact SCC accuracy multiplier passed through `--acc`.
    pub const fn scc_accuracy(self) -> f64 {
        self.scc_accuracy
    }

    /// Exact pinned native xtb version.
    pub const fn backend_version(self) -> &'static str {
        self.backend_version
    }

    /// Exact pinned method identifier.
    pub const fn method_name(self) -> &'static str {
        self.method_name
    }

    /// Fixed protocol note and limitation.
    pub const fn note(self) -> &'static str {
        self.note
    }
}

/// Owner-approved xTB finite-difference screening protocol.
pub const XTB_FINITE_DIFFERENCE_PROTOCOL: XtbFiniteDifferenceProtocol =
    XtbFiniteDifferenceProtocol {
        scheme: FiniteDifferenceScheme::Central,
        displacement_bohr: 0.001,
        scc_accuracy: XTB_FINITE_DIFFERENCE_SCC_ACCURACY,
        backend_version: XTB_PINNED_VERSION,
        method_name: XTB_METHOD_NAME,
        note: "Metadata only: central-difference xTB validation requires displacement exactly 0.001 bohr, pinned native xtb 6.8.0, GFN2-xTB, and explicit --acc exactly 0.01 for central and displaced points; --acc 0.0001 is tighter but is not this exact owner-approved protocol. xtb documents --acc as controlling integral screening thresholds and SCC convergence criteria, with lower values tighter; that execution metadata is not scientific validation.",
    };

/// Protocol metadata reported for an actual xTB finite-difference run.
///
/// Every field is optional so incomplete provenance can be represented honestly.
/// Backend identity is part of the protocol because the owner approval is for
/// pinned native xtb 6.8.0/GFN2-xTB, not for tblite, xtb-python, another xtb
/// version, or another xTB-family parametrization. The executable path is not
/// part of this value because installation locations are platform-specific;
/// harnesses must report it separately as probe provenance.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct XtbFiniteDifferenceRunMetadata {
    scheme: Option<FiniteDifferenceScheme>,
    displacement_bohr: Option<f64>,
    scc_accuracy: Option<f64>,
    scc_accuracy_explicit: Option<bool>,
    backend_kind: Option<BackendKind>,
    backend_version: Option<String>,
    method_name: Option<String>,
}

impl XtbFiniteDifferenceRunMetadata {
    /// Constructs fully specified metadata. Exactness is assessed separately;
    /// this constructor does not validate the values.
    pub fn new(
        scheme: Option<FiniteDifferenceScheme>,
        displacement_bohr: Option<f64>,
        scc_accuracy: Option<f64>,
        scc_accuracy_explicit: Option<bool>,
        backend_kind: Option<BackendKind>,
        backend_version: Option<String>,
        method_name: Option<String>,
    ) -> Self {
        Self {
            scheme,
            displacement_bohr,
            scc_accuracy,
            scc_accuracy_explicit,
            backend_kind,
            backend_version,
            method_name,
        }
    }

    /// Constructs metadata with every field unknown.
    pub fn unknown() -> Self {
        Self::default()
    }

    /// Finite-difference scheme.
    pub const fn scheme(&self) -> Option<FiniteDifferenceScheme> {
        self.scheme
    }

    /// Displacement in bohr.
    pub const fn displacement_bohr(&self) -> Option<f64> {
        self.displacement_bohr
    }

    /// SCC accuracy multiplier passed through `--acc`.
    pub const fn scc_accuracy(&self) -> Option<f64> {
        self.scc_accuracy
    }

    /// Whether `--acc` was explicitly present on the command line.
    pub const fn scc_accuracy_explicit(&self) -> Option<bool> {
        self.scc_accuracy_explicit
    }

    /// Backend family.
    pub const fn backend_kind(&self) -> Option<BackendKind> {
        self.backend_kind
    }

    /// Exact backend version string, when reported.
    pub fn backend_version(&self) -> Option<&str> {
        self.backend_version.as_deref()
    }

    /// Exact method identifier, when reported.
    pub fn method_name(&self) -> Option<&str> {
        self.method_name.as_deref()
    }
}

/// xTB finite-difference metadata requirement identifier.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum XtbFiniteDifferenceMetadataRequirement {
    /// Central-difference scheme.
    Scheme,
    /// Exact coordinate displacement in bohr.
    Displacement,
    /// Exact SCC accuracy multiplier.
    SccAccuracy,
    /// The accuracy multiplier must be explicit through `--acc`.
    SccAccuracyExplicit,
    /// Backend family must be xTB.
    BackendKind,
    /// Backend version must be the pinned native xtb version.
    BackendVersion,
    /// Method identity must be pinned native GFN2-xTB.
    MethodName,
}

/// One structured xTB finite-difference protocol metadata check.
#[derive(Clone, Debug, PartialEq)]
pub struct XtbFiniteDifferenceMetadataCheck {
    requirement: XtbFiniteDifferenceMetadataRequirement,
    expected: String,
    actual: Option<String>,
    status: ValidationStatus,
    reason: String,
}

impl XtbFiniteDifferenceMetadataCheck {
    /// Requirement being checked.
    pub const fn requirement(&self) -> XtbFiniteDifferenceMetadataRequirement {
        self.requirement
    }

    /// Required value/policy.
    pub fn expected(&self) -> &str {
        &self.expected
    }

    /// Actual metadata when supplied.
    pub fn actual(&self) -> Option<&str> {
        self.actual.as_deref()
    }

    /// Check status.
    pub const fn status(&self) -> ValidationStatus {
        self.status
    }

    /// Exact reason.
    pub fn reason(&self) -> &str {
        &self.reason
    }
}

/// Aggregate xTB finite-difference protocol metadata report.
#[derive(Clone, Debug, PartialEq)]
pub struct XtbFiniteDifferenceMetadataReport {
    status: ValidationStatus,
    checks: Vec<XtbFiniteDifferenceMetadataCheck>,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

impl XtbFiniteDifferenceMetadataReport {
    /// Overall metadata compliance status.
    pub const fn status(&self) -> ValidationStatus {
        self.status
    }

    /// Individual checks.
    pub fn checks(&self) -> &[XtbFiniteDifferenceMetadataCheck] {
        &self.checks
    }

    /// Non-compliance reasons.
    pub fn reasons(&self) -> &[String] {
        &self.reasons
    }

    /// Explicit limitations.
    pub fn limitations(&self) -> &[String] {
        &self.limitations
    }

    /// Fixed scope statement.
    pub const fn scope(&self) -> &'static str {
        self.scope
    }
}

fn xtb_metadata_check(
    requirement: XtbFiniteDifferenceMetadataRequirement,
    expected: String,
    actual: Option<String>,
    compliant: bool,
    missing_or_invalid_reason: String,
) -> XtbFiniteDifferenceMetadataCheck {
    let status = if compliant {
        ValidationStatus::Pass
    } else {
        ValidationStatus::NotComparable
    };
    let reason = if compliant {
        "metadata requirement satisfied".to_owned()
    } else {
        missing_or_invalid_reason
    };
    XtbFiniteDifferenceMetadataCheck {
        requirement,
        expected,
        actual,
        status,
        reason,
    }
}

/// Assesses xTB finite-difference run metadata against the owner-approved protocol.
///
/// Missing or non-compliant metadata makes a gradient comparison not comparable.
/// The `--acc` comparison is exact rather than a "tightness" inequality: the
/// documented owner-approved protocol is `--acc 0.01`, and using a tighter value
/// silently would make the artifact describe a different numerical experiment.
pub fn assess_xtb_finite_difference_metadata(
    metadata: &XtbFiniteDifferenceRunMetadata,
    protocol: XtbFiniteDifferenceProtocol,
) -> XtbFiniteDifferenceMetadataReport {
    let scheme_compliant = metadata.scheme() == Some(protocol.scheme());
    let scheme_check = xtb_metadata_check(
        XtbFiniteDifferenceMetadataRequirement::Scheme,
        protocol.scheme().as_str().to_owned(),
        metadata
            .scheme()
            .map(FiniteDifferenceScheme::as_str)
            .map(str::to_owned),
        scheme_compliant,
        if metadata.scheme().is_none() {
            "finite-difference scheme metadata is missing".to_owned()
        } else {
            format!(
                "finite-difference scheme must be exactly `{}`",
                protocol.scheme().as_str()
            )
        },
    );

    let displacement_compliant = metadata
        .displacement_bohr()
        .is_some_and(|value| value == protocol.displacement_bohr());
    let displacement_check = xtb_metadata_check(
        XtbFiniteDifferenceMetadataRequirement::Displacement,
        format!("{:.17e} bohr", protocol.displacement_bohr()),
        metadata
            .displacement_bohr()
            .map(|value| format!("{value:.17e} bohr")),
        displacement_compliant,
        if metadata.displacement_bohr().is_none() {
            "finite-difference displacement metadata is missing".to_owned()
        } else {
            format!(
                "finite-difference displacement must be exactly {:.17e} bohr for this protocol",
                protocol.displacement_bohr()
            )
        },
    );

    let accuracy_compliant = metadata
        .scc_accuracy()
        .is_some_and(|value| value.is_finite() && value == protocol.scc_accuracy());
    let accuracy_check = xtb_metadata_check(
        XtbFiniteDifferenceMetadataRequirement::SccAccuracy,
        format!("--acc exactly {:.17e}", protocol.scc_accuracy()),
        metadata.scc_accuracy().map(|value| format!("{value:.17e}")),
        accuracy_compliant,
        if metadata.scc_accuracy().is_none() {
            "xTB SCC accuracy metadata is missing".to_owned()
        } else {
            format!(
                "xTB SCC accuracy must be exactly {:.17e}; tighter or looser values are a different protocol",
                protocol.scc_accuracy()
            )
        },
    );

    let explicit_compliant = metadata.scc_accuracy_explicit() == Some(true);
    // Rust evaluates function arguments eagerly, so the failure reason must be
    // computed lazily behind this branch: for compliant metadata the
    // `Some(true)` match arm below would be unreachable logic but would still
    // panic if placed directly in the call expression.
    let explicit_failure_reason = if explicit_compliant {
        String::new()
    } else {
        match metadata.scc_accuracy_explicit() {
            None => "xTB --acc explicitness metadata is missing".to_owned(),
            Some(false) => {
                "xTB SCC accuracy was not explicitly passed with --acc, so the owner-approved explicit protocol is absent".to_owned()
            }
            Some(true) => unreachable!("the compliant case does not use this failure reason"),
        }
    };
    let explicit_check = xtb_metadata_check(
        XtbFiniteDifferenceMetadataRequirement::SccAccuracyExplicit,
        "explicit --acc present".to_owned(),
        metadata
            .scc_accuracy_explicit()
            .map(|explicit| explicit.to_string()),
        explicit_compliant,
        explicit_failure_reason,
    );

    let backend_kind_compliant = metadata.backend_kind() == Some(BackendKind::Xtb);
    let backend_kind_check = xtb_metadata_check(
        XtbFiniteDifferenceMetadataRequirement::BackendKind,
        BackendKind::Xtb.as_str().to_owned(),
        metadata
            .backend_kind()
            .map(BackendKind::as_str)
            .map(str::to_owned),
        backend_kind_compliant,
        if metadata.backend_kind().is_none() {
            "backend-kind metadata is missing".to_owned()
        } else {
            "backend kind must be exactly `xtb`".to_owned()
        },
    );

    let backend_version_compliant = metadata.backend_version() == Some(protocol.backend_version());
    let backend_version_check = xtb_metadata_check(
        XtbFiniteDifferenceMetadataRequirement::BackendVersion,
        protocol.backend_version().to_owned(),
        metadata.backend_version().map(str::to_owned),
        backend_version_compliant,
        match metadata.backend_version() {
            None => "xTB backend-version metadata is missing".to_owned(),
            Some("") => "xTB backend-version metadata is empty".to_owned(),
            Some(_) => format!(
                "xTB backend version must be exactly the pinned native version {}",
                protocol.backend_version()
            ),
        },
    );

    let method_name_compliant = metadata.method_name() == Some(protocol.method_name());
    let method_name_check = xtb_metadata_check(
        XtbFiniteDifferenceMetadataRequirement::MethodName,
        protocol.method_name().to_owned(),
        metadata.method_name().map(str::to_owned),
        method_name_compliant,
        match metadata.method_name() {
            None => "xTB method-name metadata is missing".to_owned(),
            Some("") => "xTB method-name metadata is empty".to_owned(),
            Some(_) => format!(
                "xTB method name must be exactly `{}`; tblite, xtb-python and other xTB parametrizations are not this protocol",
                protocol.method_name()
            ),
        },
    );

    let checks = vec![
        scheme_check,
        displacement_check,
        accuracy_check,
        explicit_check,
        backend_kind_check,
        backend_version_check,
        method_name_check,
    ];
    let status = if checks
        .iter()
        .all(|check| check.status() == ValidationStatus::Pass)
    {
        ValidationStatus::Pass
    } else {
        ValidationStatus::NotComparable
    };
    let reasons = checks
        .iter()
        .filter(|check| check.status() != ValidationStatus::Pass)
        .map(|check| format!("{:?}: {}", check.requirement(), check.reason()))
        .collect();
    XtbFiniteDifferenceMetadataReport {
        status,
        checks,
        reasons,
        limitations: vec![
            GRADIENT_ACCURACY_LIMITATION.to_owned(),
            protocol.note().to_owned(),
            "xTB protocol metadata compliance does not execute or validate a backend calculation; it only establishes whether supplied finite-difference evidence has the required provenance.".to_owned(),
            "The executable path is installation-specific probe provenance rather than part of this backend/version/method protocol identity; it must be reported by the harness separately.".to_owned(),
        ],
        scope: GRADIENT_SCREENING_SCOPE_NOTE,
    }
}

/// Structured xTB analytic-gradient versus finite-difference screening report.
#[derive(Clone, Debug, PartialEq)]
pub struct XtbFiniteDifferenceGradientScreeningReport {
    status: ValidationStatus,
    screening_limit_hartree_per_bohr: f64,
    metadata_report: XtbFiniteDifferenceMetadataReport,
    component_comparisons: Vec<GradientComponentComparison>,
    max_abs_difference_hartree_per_bohr: Option<f64>,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

impl XtbFiniteDifferenceGradientScreeningReport {
    /// Overall screening status.
    pub const fn status(&self) -> ValidationStatus {
        self.status
    }

    /// Provisional screening limit in hartree/bohr.
    pub const fn screening_limit_hartree_per_bohr(&self) -> f64 {
        self.screening_limit_hartree_per_bohr
    }

    /// xTB protocol metadata compliance report.
    pub fn metadata_report(&self) -> &XtbFiniteDifferenceMetadataReport {
        &self.metadata_report
    }

    /// Component comparisons when a comparable numeric evaluation was performed.
    pub fn component_comparisons(&self) -> &[GradientComponentComparison] {
        &self.component_comparisons
    }

    /// Maximum absolute componentwise difference when numeric comparison was performed.
    pub const fn max_abs_difference_hartree_per_bohr(&self) -> Option<f64> {
        self.max_abs_difference_hartree_per_bohr
    }

    /// Human-readable reasons.
    pub fn reasons(&self) -> &[String] {
        &self.reasons
    }

    /// Explicit limitations.
    pub fn limitations(&self) -> &[String] {
        &self.limitations
    }

    /// Fixed scope statement.
    pub const fn scope(&self) -> &'static str {
        self.scope
    }
}

/// Compares an xTB analytic Cartesian gradient with central finite-difference energies.
///
/// The numerical quotient is identical to the backend-independent central
/// difference formula, but comparability is gated on the exact pinned native
/// xtb/GFN2-xTB/`--acc 0.01` protocol metadata. Passing or failing here is a
/// provisional internal-consistency screen only, never force accuracy validation.
pub fn compare_xtb_analytic_gradient_with_central_difference(
    analytic_gradient_hartree_per_bohr: &[[f64; 3]],
    plan: &CentralDifferencePlan,
    evaluation_energies_hartree: &[f64],
    run_metadata: &XtbFiniteDifferenceRunMetadata,
    protocol: XtbFiniteDifferenceProtocol,
) -> XtbFiniteDifferenceGradientScreeningReport {
    let metadata_report = assess_xtb_finite_difference_metadata(run_metadata, protocol);
    let mut report = XtbFiniteDifferenceGradientScreeningReport {
        status: ValidationStatus::NotComparable,
        screening_limit_hartree_per_bohr: SCREENING_GRADIENT_LIMIT_HARTREE_PER_BOHR,
        metadata_report: metadata_report.clone(),
        component_comparisons: Vec::new(),
        max_abs_difference_hartree_per_bohr: None,
        reasons: Vec::new(),
        limitations: vec![
            GRADIENT_ACCURACY_LIMITATION.to_owned(),
            protocol.note().to_owned(),
            "Central-difference truncation error, SCC/integral-screening noise, electronic-temperature effects and geometry-unit conversion are screening limitations even when all components pass.".to_owned(),
        ],
        scope: GRADIENT_SCREENING_SCOPE_NOTE,
    };

    if metadata_report.status() != ValidationStatus::Pass {
        report
            .reasons
            .push("xTB finite-difference protocol metadata is missing or non-compliant".to_owned());
        report
            .reasons
            .extend(metadata_report.reasons().iter().cloned());
        return report;
    }
    if plan.displacement_bohr() != protocol.displacement_bohr() {
        report.reasons.push(format!(
            "evaluation-plan displacement {:.17e} bohr does not match required protocol displacement {:.17e} bohr",
            plan.displacement_bohr(),
            protocol.displacement_bohr()
        ));
        return report;
    }
    if analytic_gradient_hartree_per_bohr.len() != plan.atom_count() {
        report.reasons.push(format!(
            "analytic gradient has {} rows but the plan has {} atoms",
            analytic_gradient_hartree_per_bohr.len(),
            plan.atom_count()
        ));
        return report;
    }
    if evaluation_energies_hartree.len() != plan.evaluation_count() {
        report.reasons.push(format!(
            "energy vector has {} entries but the plan requires {} evaluations",
            evaluation_energies_hartree.len(),
            plan.evaluation_count()
        ));
        return report;
    }
    if analytic_gradient_hartree_per_bohr
        .iter()
        .flatten()
        .any(|component| !component.is_finite())
    {
        report
            .reasons
            .push("analytic gradient contains a non-finite component".to_owned());
        return report;
    }
    if evaluation_energies_hartree
        .iter()
        .any(|energy| !energy.is_finite())
    {
        report
            .reasons
            .push("finite-difference energy vector contains a non-finite energy".to_owned());
        return report;
    }

    let denominator = 2.0 * plan.displacement_bohr();
    let mut comparisons = Vec::with_capacity(plan.atom_count() * 3);
    for (atom_index, analytic_gradient) in analytic_gradient_hartree_per_bohr.iter().enumerate() {
        for (component_index, analytic) in analytic_gradient.iter().copied().enumerate() {
            let Some((positive_index, negative_index)) =
                plan.pair_indices(atom_index, component_index)
            else {
                report.reasons.push(format!(
                    "internal plan indexing error for atom {atom_index}, component {component_index}"
                ));
                return report;
            };
            let positive_energy = evaluation_energies_hartree[positive_index];
            let negative_energy = evaluation_energies_hartree[negative_index];
            let finite_difference = (positive_energy - negative_energy) / denominator;
            let signed_difference = finite_difference - analytic;
            let abs_difference = signed_difference.abs();
            if !finite_difference.is_finite()
                || !signed_difference.is_finite()
                || !abs_difference.is_finite()
            {
                report.reasons.push(format!(
                    "finite-difference derivative became non-finite for atom {atom_index}, component {component_index}"
                ));
                return report;
            }
            comparisons.push(GradientComponentComparison {
                atom_index,
                component_index,
                analytic_hartree_per_bohr: analytic,
                finite_difference_hartree_per_bohr: finite_difference,
                signed_difference_hartree_per_bohr: signed_difference,
                abs_difference_hartree_per_bohr: abs_difference,
                within_screening_limit: abs_difference <= SCREENING_GRADIENT_LIMIT_HARTREE_PER_BOHR,
            });
        }
    }

    let max_abs_difference = comparisons
        .iter()
        .map(|comparison| comparison.abs_difference_hartree_per_bohr())
        .fold(0.0, f64::max);
    report.max_abs_difference_hartree_per_bohr = Some(max_abs_difference);
    report.component_comparisons = comparisons;
    if max_abs_difference <= SCREENING_GRADIENT_LIMIT_HARTREE_PER_BOHR {
        report.status = ValidationStatus::Pass;
    } else {
        report.status = ValidationStatus::Fail;
        report.reasons.push(format!(
            "maximum absolute analytic/finite-difference gradient difference {:.6e} hartree/bohr exceeds provisional screening limit {:.6e} hartree/bohr",
            max_abs_difference, SCREENING_GRADIENT_LIMIT_HARTREE_PER_BOHR
        ));
    }
    report
}

/// Finite-difference metadata requirement identifier.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum FiniteDifferenceMetadataRequirement {
    /// Central-difference scheme.
    Scheme,
    /// Exact coordinate displacement in bohr.
    Displacement,
    /// SCF convergence tolerance upper bound.
    ScfTolerance,
    /// Minimum DFT grid level.
    DftGridLevel,
    /// Required DFT grid-pruning policy.
    DftGridPruning,
}

/// One structured finite-difference protocol metadata check.
#[derive(Clone, Debug, PartialEq)]
pub struct FiniteDifferenceMetadataCheck {
    requirement: FiniteDifferenceMetadataRequirement,
    expected: String,
    actual: Option<String>,
    status: ValidationStatus,
    reason: String,
}

impl FiniteDifferenceMetadataCheck {
    /// Requirement being checked.
    pub const fn requirement(&self) -> FiniteDifferenceMetadataRequirement {
        self.requirement
    }

    /// Required value/policy.
    pub fn expected(&self) -> &str {
        &self.expected
    }

    /// Actual metadata when supplied.
    pub fn actual(&self) -> Option<&str> {
        self.actual.as_deref()
    }

    /// Check status.
    pub const fn status(&self) -> ValidationStatus {
        self.status
    }

    /// Exact reason.
    pub fn reason(&self) -> &str {
        &self.reason
    }
}

/// Aggregate finite-difference protocol metadata report.
#[derive(Clone, Debug, PartialEq)]
pub struct FiniteDifferenceMetadataReport {
    status: ValidationStatus,
    checks: Vec<FiniteDifferenceMetadataCheck>,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

impl FiniteDifferenceMetadataReport {
    /// Overall metadata compliance status.
    pub const fn status(&self) -> ValidationStatus {
        self.status
    }

    /// Individual checks.
    pub fn checks(&self) -> &[FiniteDifferenceMetadataCheck] {
        &self.checks
    }

    /// Non-compliance reasons.
    pub fn reasons(&self) -> &[String] {
        &self.reasons
    }

    /// Explicit limitations.
    pub fn limitations(&self) -> &[String] {
        &self.limitations
    }

    /// Fixed scope statement.
    pub const fn scope(&self) -> &'static str {
        self.scope
    }
}

fn metadata_check(
    requirement: FiniteDifferenceMetadataRequirement,
    expected: String,
    actual: Option<String>,
    compliant: bool,
    missing_or_invalid_reason: String,
) -> FiniteDifferenceMetadataCheck {
    let status = if compliant {
        ValidationStatus::Pass
    } else {
        ValidationStatus::NotComparable
    };
    let reason = if compliant {
        "metadata requirement satisfied".to_owned()
    } else {
        missing_or_invalid_reason
    };
    FiniteDifferenceMetadataCheck {
        requirement,
        expected,
        actual,
        status,
        reason,
    }
}

/// Assesses finite-difference run metadata against an explicit protocol.
///
/// Missing or non-compliant protocol metadata makes a gradient comparison not
/// comparable; numerical agreement cannot compensate for an unknown or wrong
/// finite-difference protocol.
pub fn assess_finite_difference_metadata(
    metadata: &FiniteDifferenceRunMetadata,
    protocol: PyscfFiniteDifferenceProtocol,
) -> FiniteDifferenceMetadataReport {
    let scheme_compliant = metadata.scheme() == Some(protocol.scheme());
    let scheme_check = metadata_check(
        FiniteDifferenceMetadataRequirement::Scheme,
        protocol.scheme().as_str().to_owned(),
        metadata
            .scheme()
            .map(FiniteDifferenceScheme::as_str)
            .map(str::to_owned),
        scheme_compliant,
        if metadata.scheme().is_none() {
            "finite-difference scheme metadata is missing".to_owned()
        } else {
            format!(
                "finite-difference scheme must be exactly `{}`",
                protocol.scheme().as_str()
            )
        },
    );

    let displacement_compliant = metadata
        .displacement_bohr()
        .is_some_and(|value| value == protocol.displacement_bohr());
    let displacement_check = metadata_check(
        FiniteDifferenceMetadataRequirement::Displacement,
        format!("{:.17e} bohr", protocol.displacement_bohr()),
        metadata
            .displacement_bohr()
            .map(|value| format!("{value:.17e} bohr")),
        displacement_compliant,
        if metadata.displacement_bohr().is_none() {
            "finite-difference displacement metadata is missing".to_owned()
        } else {
            format!(
                "finite-difference displacement must be exactly {:.17e} bohr for this protocol",
                protocol.displacement_bohr()
            )
        },
    );

    let scf_compliant = metadata.scf_conv_tol_hartree().is_some_and(|value| {
        value.is_finite() && value > 0.0 && value <= protocol.scf_conv_tol_upper_bound()
    });
    let scf_check = metadata_check(
        FiniteDifferenceMetadataRequirement::ScfTolerance,
        format!(
            "0 < conv_tol <= {:.3e} hartree",
            protocol.scf_conv_tol_upper_bound()
        ),
        metadata
            .scf_conv_tol_hartree()
            .map(|value| format!("{value:.3e} hartree")),
        scf_compliant,
        if metadata.scf_conv_tol_hartree().is_none() {
            "SCF convergence-tolerance metadata is missing".to_owned()
        } else {
            format!(
                "SCF convergence tolerance must be finite, positive and <= {:.3e} hartree",
                protocol.scf_conv_tol_upper_bound()
            )
        },
    );

    let grid_compliant = metadata
        .dft_grid_level()
        .is_some_and(|level| level >= protocol.dft_grid_level_minimum());
    let grid_check = metadata_check(
        FiniteDifferenceMetadataRequirement::DftGridLevel,
        format!("grid level >= {}", protocol.dft_grid_level_minimum()),
        metadata.dft_grid_level().map(|level| level.to_string()),
        grid_compliant,
        if metadata.dft_grid_level().is_none() {
            "DFT grid-level metadata is missing".to_owned()
        } else {
            format!(
                "DFT grid level must be at least {}",
                protocol.dft_grid_level_minimum()
            )
        },
    );

    let pruning_compliant =
        metadata.dft_grid_pruning_policy() == Some(protocol.dft_grid_pruning_policy());
    let pruning_check = metadata_check(
        FiniteDifferenceMetadataRequirement::DftGridPruning,
        protocol.dft_grid_pruning_policy().as_str().to_owned(),
        metadata
            .dft_grid_pruning_policy()
            .map(PyscfDftGridPruningPolicy::as_str)
            .map(str::to_owned),
        pruning_compliant,
        if metadata.dft_grid_pruning_policy().is_none() {
            "DFT grid-pruning policy metadata is missing".to_owned()
        } else {
            format!(
                "DFT grid-pruning policy must be `{}`",
                protocol.dft_grid_pruning_policy().as_str()
            )
        },
    );

    let checks = vec![
        scheme_check,
        displacement_check,
        scf_check,
        grid_check,
        pruning_check,
    ];
    let status = if checks
        .iter()
        .all(|check| check.status() == ValidationStatus::Pass)
    {
        ValidationStatus::Pass
    } else {
        ValidationStatus::NotComparable
    };
    let reasons = checks
        .iter()
        .filter(|check| check.status() != ValidationStatus::Pass)
        .map(|check| format!("{:?}: {}", check.requirement(), check.reason()))
        .collect();
    FiniteDifferenceMetadataReport {
        status,
        checks,
        reasons,
        limitations: vec![
            GRADIENT_ACCURACY_LIMITATION.to_owned(),
            protocol.note().to_owned(),
            "Protocol metadata compliance does not execute or validate a backend calculation; it only establishes whether supplied finite-difference evidence has the required provenance.".to_owned(),
        ],
        scope: GRADIENT_SCREENING_SCOPE_NOTE,
    }
}

/// Comparison for one Cartesian gradient component.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradientComponentComparison {
    atom_index: usize,
    component_index: usize,
    analytic_hartree_per_bohr: f64,
    finite_difference_hartree_per_bohr: f64,
    signed_difference_hartree_per_bohr: f64,
    abs_difference_hartree_per_bohr: f64,
    within_screening_limit: bool,
}

impl GradientComponentComparison {
    /// Zero-based atom index.
    pub const fn atom_index(&self) -> usize {
        self.atom_index
    }

    /// Cartesian component index: 0=x, 1=y, 2=z.
    pub const fn component_index(&self) -> usize {
        self.component_index
    }

    /// Analytic gradient component in hartree/bohr.
    pub const fn analytic_hartree_per_bohr(&self) -> f64 {
        self.analytic_hartree_per_bohr
    }

    /// Central finite-difference derivative in hartree/bohr.
    pub const fn finite_difference_hartree_per_bohr(&self) -> f64 {
        self.finite_difference_hartree_per_bohr
    }

    /// `finite_difference - analytic` in hartree/bohr.
    pub const fn signed_difference_hartree_per_bohr(&self) -> f64 {
        self.signed_difference_hartree_per_bohr
    }

    /// Absolute component difference in hartree/bohr.
    pub const fn abs_difference_hartree_per_bohr(&self) -> f64 {
        self.abs_difference_hartree_per_bohr
    }

    /// Whether the component is within the provisional screening limit.
    pub const fn within_screening_limit(&self) -> bool {
        self.within_screening_limit
    }
}

/// Structured analytic-gradient versus finite-difference screening report.
#[derive(Clone, Debug, PartialEq)]
pub struct FiniteDifferenceGradientScreeningReport {
    status: ValidationStatus,
    screening_limit_hartree_per_bohr: f64,
    metadata_report: FiniteDifferenceMetadataReport,
    component_comparisons: Vec<GradientComponentComparison>,
    max_abs_difference_hartree_per_bohr: Option<f64>,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

impl FiniteDifferenceGradientScreeningReport {
    /// Overall screening status.
    pub const fn status(&self) -> ValidationStatus {
        self.status
    }

    /// Provisional screening limit in hartree/bohr.
    pub const fn screening_limit_hartree_per_bohr(&self) -> f64 {
        self.screening_limit_hartree_per_bohr
    }

    /// Protocol metadata compliance report.
    pub fn metadata_report(&self) -> &FiniteDifferenceMetadataReport {
        &self.metadata_report
    }

    /// Component comparisons when a comparable numeric evaluation was performed.
    pub fn component_comparisons(&self) -> &[GradientComponentComparison] {
        &self.component_comparisons
    }

    /// Maximum absolute componentwise difference when numeric comparison was performed.
    pub const fn max_abs_difference_hartree_per_bohr(&self) -> Option<f64> {
        self.max_abs_difference_hartree_per_bohr
    }

    /// Human-readable reasons.
    pub fn reasons(&self) -> &[String] {
        &self.reasons
    }

    /// Explicit limitations.
    pub fn limitations(&self) -> &[String] {
        &self.limitations
    }

    /// Fixed scope statement.
    pub const fn scope(&self) -> &'static str {
        self.scope
    }
}

/// Compares an analytic Cartesian gradient with central finite-difference energies.
///
/// `evaluation_energies_hartree` must be aligned exactly with
/// [`CentralDifferencePlan::evaluations`]. No backend calculation is performed
/// here. The quotient is `(E(+h) - E(-h))/(2h)` in hartree/bohr. Protocol
/// metadata must pass before any numeric pass/fail is asserted.
pub fn compare_analytic_gradient_with_central_difference(
    analytic_gradient_hartree_per_bohr: &[[f64; 3]],
    plan: &CentralDifferencePlan,
    evaluation_energies_hartree: &[f64],
    run_metadata: &FiniteDifferenceRunMetadata,
    protocol: PyscfFiniteDifferenceProtocol,
) -> FiniteDifferenceGradientScreeningReport {
    let metadata_report = assess_finite_difference_metadata(run_metadata, protocol);
    let mut report = FiniteDifferenceGradientScreeningReport {
        status: ValidationStatus::NotComparable,
        screening_limit_hartree_per_bohr: SCREENING_GRADIENT_LIMIT_HARTREE_PER_BOHR,
        metadata_report: metadata_report.clone(),
        component_comparisons: Vec::new(),
        max_abs_difference_hartree_per_bohr: None,
        reasons: Vec::new(),
        limitations: vec![
            GRADIENT_ACCURACY_LIMITATION.to_owned(),
            protocol.note().to_owned(),
            "Central-difference truncation error, SCF noise, grid noise and geometry-unit conversion are screening limitations even when all components pass.".to_owned(),
        ],
        scope: GRADIENT_SCREENING_SCOPE_NOTE,
    };

    if metadata_report.status() != ValidationStatus::Pass {
        report
            .reasons
            .push("finite-difference protocol metadata is missing or non-compliant".to_owned());
        report
            .reasons
            .extend(metadata_report.reasons().iter().cloned());
        return report;
    }
    // The displacement is an exact protocol requirement, not a floating-point
    // tolerance comparison. A different displacement is a different validation protocol.
    if plan.displacement_bohr() != protocol.displacement_bohr() {
        report.reasons.push(format!(
            "evaluation-plan displacement {:.17e} bohr does not match required protocol displacement {:.17e} bohr",
            plan.displacement_bohr(),
            protocol.displacement_bohr()
        ));
        return report;
    }
    if analytic_gradient_hartree_per_bohr.len() != plan.atom_count() {
        report.reasons.push(format!(
            "analytic gradient has {} rows but the plan has {} atoms",
            analytic_gradient_hartree_per_bohr.len(),
            plan.atom_count()
        ));
        return report;
    }
    if evaluation_energies_hartree.len() != plan.evaluation_count() {
        report.reasons.push(format!(
            "energy vector has {} entries but the plan requires {} evaluations",
            evaluation_energies_hartree.len(),
            plan.evaluation_count()
        ));
        return report;
    }
    if analytic_gradient_hartree_per_bohr
        .iter()
        .flatten()
        .any(|component| !component.is_finite())
    {
        report
            .reasons
            .push("analytic gradient contains a non-finite component".to_owned());
        return report;
    }
    if evaluation_energies_hartree
        .iter()
        .any(|energy| !energy.is_finite())
    {
        report
            .reasons
            .push("finite-difference energy vector contains a non-finite energy".to_owned());
        return report;
    }

    let denominator = 2.0 * plan.displacement_bohr();
    let mut comparisons = Vec::with_capacity(plan.atom_count() * 3);
    for (atom_index, analytic_gradient) in analytic_gradient_hartree_per_bohr.iter().enumerate() {
        for (component_index, analytic) in analytic_gradient.iter().copied().enumerate() {
            let Some((positive_index, negative_index)) =
                plan.pair_indices(atom_index, component_index)
            else {
                report.reasons.push(format!(
                    "internal plan indexing error for atom {atom_index}, component {component_index}"
                ));
                return report;
            };
            let positive_energy = evaluation_energies_hartree[positive_index];
            let negative_energy = evaluation_energies_hartree[negative_index];
            let finite_difference = (positive_energy - negative_energy) / denominator;
            let signed_difference = finite_difference - analytic;
            let abs_difference = signed_difference.abs();
            if !finite_difference.is_finite()
                || !signed_difference.is_finite()
                || !abs_difference.is_finite()
            {
                report.reasons.push(format!(
                    "finite-difference derivative became non-finite for atom {atom_index}, component {component_index}"
                ));
                return report;
            }
            comparisons.push(GradientComponentComparison {
                atom_index,
                component_index,
                analytic_hartree_per_bohr: analytic,
                finite_difference_hartree_per_bohr: finite_difference,
                signed_difference_hartree_per_bohr: signed_difference,
                abs_difference_hartree_per_bohr: abs_difference,
                within_screening_limit: abs_difference <= SCREENING_GRADIENT_LIMIT_HARTREE_PER_BOHR,
            });
        }
    }

    let max_abs_difference = comparisons
        .iter()
        .map(|comparison| comparison.abs_difference_hartree_per_bohr())
        .fold(0.0, f64::max);
    report.max_abs_difference_hartree_per_bohr = Some(max_abs_difference);
    report.component_comparisons = comparisons;
    if max_abs_difference <= SCREENING_GRADIENT_LIMIT_HARTREE_PER_BOHR {
        report.status = ValidationStatus::Pass;
    } else {
        report.status = ValidationStatus::Fail;
        report.reasons.push(format!(
            "maximum absolute analytic/finite-difference gradient difference {:.6e} hartree/bohr exceeds provisional screening limit {:.6e} hartree/bohr",
            max_abs_difference, SCREENING_GRADIENT_LIMIT_HARTREE_PER_BOHR
        ));
    }
    report
}

/// Input bundle for validating one single-point calculation against one reference case.
///
/// The energy reference is optional because this module ships no vetted energy
/// values. When present, strict same-code regression validation is attempted.
#[derive(Clone, Copy, Debug)]
pub struct SinglePointReferenceValidationInput<'a> {
    request: &'a SinglePointRequest,
    output: &'a SinglePointOutput,
    observed_provenance: &'a BackendRunProvenance,
    reference_case: &'a ReferenceCase,
    observed_geometry_kind: ObservedGeometryKind,
    energy_reference: Option<&'a EnergyRegressionReference>,
}

impl<'a> SinglePointReferenceValidationInput<'a> {
    /// Constructs a validation input bundle.
    pub const fn new(
        request: &'a SinglePointRequest,
        output: &'a SinglePointOutput,
        observed_provenance: &'a BackendRunProvenance,
        reference_case: &'a ReferenceCase,
        observed_geometry_kind: ObservedGeometryKind,
        energy_reference: Option<&'a EnergyRegressionReference>,
    ) -> Self {
        Self {
            request,
            output,
            observed_provenance,
            reference_case,
            observed_geometry_kind,
            energy_reference,
        }
    }
}

/// Aggregate structured report for one single-point/reference-case comparison.
#[derive(Clone, Debug, PartialEq)]
pub struct SinglePointReferenceValidationReport {
    status: ValidationStatus,
    case_id: ReferenceCaseId,
    input_compatibility: ReferenceInputCompatibilityReport,
    output_validation: BackendOutputValidationReport,
    observed_provenance: ObservedProvenanceReport,
    geometry_validation: GeometryValidationReport,
    energy_regression: Option<EnergyRegressionReport>,
    limitations: Vec<String>,
    scope: &'static str,
}

impl SinglePointReferenceValidationReport {
    /// Conservative aggregate status over performed required checks and any requested energy regression.
    pub const fn status(&self) -> ValidationStatus {
        self.status
    }

    /// Reference case identifier.
    pub const fn case_id(&self) -> ReferenceCaseId {
        self.case_id
    }

    /// Chemical/electronic input compatibility report.
    pub fn input_compatibility(&self) -> &ReferenceInputCompatibilityReport {
        &self.input_compatibility
    }

    /// Backend output shape/finiteness/convergence report.
    pub fn output_validation(&self) -> &BackendOutputValidationReport {
        &self.output_validation
    }

    /// Observed provenance completeness/consistency report.
    pub fn observed_provenance(&self) -> &ObservedProvenanceReport {
        &self.observed_provenance
    }

    /// Geometry screening report.
    pub fn geometry_validation(&self) -> &GeometryValidationReport {
        &self.geometry_validation
    }

    /// Requested energy-regression report, if a caller-supplied vetted reference existed.
    pub fn energy_regression(&self) -> Option<&EnergyRegressionReport> {
        self.energy_regression.as_ref()
    }

    /// Aggregated explicit limitations.
    pub fn limitations(&self) -> &[String] {
        &self.limitations
    }

    /// Fixed scope statement.
    pub const fn scope(&self) -> &'static str {
        self.scope
    }
}

/// Validates one backend single-point calculation against one explicitly selected
/// reference case.
///
/// The aggregate status combines chemical-input compatibility, output usability,
/// observed-provenance completeness, geometry screening, and (only when a vetted
/// reference was supplied) energy regression. An absent energy reference does not
/// fabricate or penalize a regression result; it simply means that optional check
/// was not performed.
pub fn validate_single_point_against_reference_case(
    input: SinglePointReferenceValidationInput<'_>,
) -> SinglePointReferenceValidationReport {
    let input_compatibility =
        assess_reference_input_compatibility(input.request, input.reference_case);
    let output_validation = validate_backend_output_usability(input.request, input.output);
    let observed_provenance =
        assess_observed_output_provenance(input.observed_provenance, input.output);
    let geometry_validation = validate_request_geometry_against_reference(
        input.request,
        input.reference_case,
        input.observed_geometry_kind,
    );
    let energy_regression = input.energy_reference.map(|energy_reference| {
        validate_energy_regression(
            input.reference_case,
            input.request,
            input.output,
            input.observed_provenance,
            Some(energy_reference),
        )
    });

    let mut status = input_compatibility
        .status()
        .combine(output_validation.status())
        .combine(observed_provenance.status())
        .combine(geometry_validation.status());
    if let Some(energy) = &energy_regression {
        status = status.combine(energy.status());
    }

    let mut limitations = vec![
        VALIDATION_SCOPE_NOTE.to_owned(),
        "No part of this report is a broad scientific accuracy certification or a claim of transferability beyond the explicitly screened case.".to_owned(),
    ];
    limitations.extend(input_compatibility.limitations().iter().cloned());
    limitations.extend(output_validation.limitations().iter().cloned());
    limitations.extend(observed_provenance.limitations().iter().cloned());
    limitations.extend(geometry_validation.limitations().iter().cloned());
    if let Some(energy) = &energy_regression {
        limitations.extend(energy.limitations().iter().cloned());
    } else {
        limitations.push(
            "No vetted same-code regression energy reference was supplied, so energy regression was not performed.".to_owned(),
        );
    }

    SinglePointReferenceValidationReport {
        status,
        case_id: input.reference_case.id(),
        input_compatibility,
        output_validation,
        observed_provenance,
        geometry_validation,
        energy_regression,
        limitations,
        scope: VALIDATION_SCOPE_NOTE,
    }
}

/// Validates a calculation against every reference case whose exact chemical
/// identity/order, charge and multiplicity match the request.
///
/// Cases that do not match are omitted rather than silently permuted or compared.
/// For each matched case, the first supplied energy-regression reference with the
/// same case identifier is used; duplicate vetted references are not merged or
/// disambiguated here.
pub fn validate_single_point_against_compatible_cases(
    request: &SinglePointRequest,
    output: &SinglePointOutput,
    observed_provenance: &BackendRunProvenance,
    observed_geometry_kind: ObservedGeometryKind,
    energy_references: &[EnergyRegressionReference],
) -> Vec<SinglePointReferenceValidationReport> {
    input_compatible_reference_case_ids(request)
        .into_iter()
        .map(|case_id| {
            let case = reference_case(case_id);
            let energy_reference = energy_references
                .iter()
                .find(|reference| reference.case_id() == case_id);
            validate_single_point_against_reference_case(SinglePointReferenceValidationInput::new(
                request,
                output,
                observed_provenance,
                case,
                observed_geometry_kind,
                energy_reference,
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendGeometryAtom;
    use crate::backend::reference_cases::PYSCF_FINITE_DIFFERENCE_PROTOCOL;
    use crate::domain::{
        AtomId, CanonicalSolvent, ImplicitSolvationModel, Position, SolvationEnvironment,
    };
    use std::collections::BTreeMap;
    use std::sync::atomic::Ordering;

    const TEST_BACKEND_VERSION: &str = "backend-1.0";
    const TEST_METHOD_NAME: &str = "test-method";
    const TEST_METHOD_VERSION: &str = "method-v1";
    const TEST_BASIS_NAME: &str = "test-basis";
    const SYNTHETIC_REFERENCE_LIMITATION: &str =
        "synthetic unit-test data only; not a vetted scientific reference";

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual {actual:?} differed from expected {expected:?} by more than {tolerance:?}"
        );
    }

    fn atomic_number(symbol: &str) -> u16 {
        match symbol {
            "H" => 1,
            "C" => 6,
            "N" => 7,
            "O" => 8,
            _ => panic!("test helper does not know element symbol {symbol}"),
        }
    }

    fn backend_atom(index: usize, symbol: &str, position: [f64; 3]) -> BackendGeometryAtom {
        BackendGeometryAtom::new(
            AtomId::new(index as u64).expect("positive test atom ids are valid"),
            atomic_number(symbol),
            symbol,
            Position::new(position[0], position[1], position[2])
                .expect("test positions are finite"),
        )
    }

    fn custom_request(
        symbols: &[&str],
        positions: &[[f64; 3]],
        charge: i32,
        multiplicity: u32,
    ) -> SinglePointRequest {
        assert_eq!(symbols.len(), positions.len());
        let atoms = symbols
            .iter()
            .zip(positions.iter())
            .enumerate()
            .map(|(index, (&symbol, &position))| backend_atom(index + 1, symbol, position))
            .collect();
        SinglePointRequest::new(atoms, charge, multiplicity)
    }

    fn request_for_reference_case(id: ReferenceCaseId) -> SinglePointRequest {
        let case = reference_case(id);
        let symbols: Vec<&str> = case
            .atoms()
            .iter()
            .map(|atom| atom.element_symbol())
            .collect();
        custom_request(
            &symbols,
            &case.coordinates_angstrom(),
            case.electronic_state().charge(),
            case.electronic_state().multiplicity(),
        )
    }

    fn successful_output(atom_count: usize, energy_hartree: f64) -> SinglePointOutput {
        SinglePointOutput::new(
            energy_hartree,
            vec![[0.0; 3]; atom_count],
            None,
            true,
            Some(TEST_BACKEND_VERSION.to_owned()),
            TEST_METHOD_NAME,
            Some(TEST_METHOD_VERSION.to_owned()),
            Vec::new(),
        )
    }

    fn numerical_settings() -> BTreeMap<String, String> {
        BTreeMap::from([
            ("scf.conv_tol".to_owned(), "1e-9".to_owned()),
            ("dft.grid_level".to_owned(), "5".to_owned()),
            ("dft.grid_pruning".to_owned(), "none".to_owned()),
        ])
    }

    fn complete_provenance_for(kind: BackendKind) -> BackendRunProvenance {
        BackendRunProvenance::for_kind(kind)
            .with_backend_version(TEST_BACKEND_VERSION)
            .with_method_name(TEST_METHOD_NAME)
            .with_method_version(TEST_METHOD_VERSION)
            .with_basis_name(TEST_BASIS_NAME)
            .with_numerical_settings(numerical_settings(), true)
    }

    fn complete_provenance() -> BackendRunProvenance {
        complete_provenance_for(BackendKind::Pyscf)
    }

    fn synthetic_energy_reference(
        case_id: ReferenceCaseId,
        energy_hartree: f64,
        provenance: BackendRunProvenance,
    ) -> EnergyRegressionReference {
        EnergyRegressionReference::new(
            case_id,
            energy_hartree,
            1.0e-8,
            EnergyRegressionGeometryTolerances::new(1.0e-8, 1.0e-7)
                .expect("finite nonnegative test tolerances"),
            provenance,
            "synthetic unit-test regression point",
            vec![SYNTHETIC_REFERENCE_LIMITATION.to_owned()],
        )
        .expect("synthetic test reference is structurally valid")
    }

    fn compliant_fd_metadata() -> FiniteDifferenceRunMetadata {
        let protocol = PYSCF_FINITE_DIFFERENCE_PROTOCOL;
        FiniteDifferenceRunMetadata::new(
            Some(protocol.scheme()),
            Some(protocol.displacement_bohr()),
            Some(protocol.scf_conv_tol_upper_bound()),
            Some(protocol.dft_grid_level_minimum()),
            Some(protocol.dft_grid_pruning_policy()),
        )
    }

    fn compliant_xtb_fd_metadata() -> XtbFiniteDifferenceRunMetadata {
        let protocol = XTB_FINITE_DIFFERENCE_PROTOCOL;
        XtbFiniteDifferenceRunMetadata::new(
            Some(protocol.scheme()),
            Some(protocol.displacement_bohr()),
            Some(protocol.scc_accuracy()),
            Some(true),
            Some(BackendKind::Xtb),
            Some(protocol.backend_version().to_owned()),
            Some(protocol.method_name().to_owned()),
        )
    }

    #[derive(Clone, Copy, Debug)]
    enum FakeFiniteDifferenceBehavior {
        Success,
        ErrorAtCall(usize),
        CancelledErrorAtCall(usize),
        SetCancelAndReturnSuccessAtCall(usize),
        NonconvergedAtCall(usize),
        MalformedGradientAtCall(usize),
    }

    /// Deterministic quadratic-model backend used only by these unit tests.
    ///
    /// Input coordinates are angstroms. The model coordinate is `q = x_angstrom /
    /// BOHR_ANGSTROMS`, the energy is `1.25 + sum(q^2 / 2)` hartree and the
    /// analytic gradient component is `q` hartree/bohr. Central differences of
    /// this quadratic are exact, so agreement is a test of execution ordering and
    /// plumbing rather than a scientific claim.
    struct QuadraticFakeBackend {
        behavior: FakeFiniteDifferenceBehavior,
        calls: std::sync::Mutex<Vec<SinglePointRequest>>,
    }

    impl QuadraticFakeBackend {
        fn new(behavior: FakeFiniteDifferenceBehavior) -> Self {
            Self {
                behavior,
                calls: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn model_output(positions: &[[f64; 3]], atom_count: usize) -> SinglePointOutput {
            let mut energy = 1.25;
            let mut gradient = Vec::with_capacity(atom_count);
            for &[x, y, z] in positions {
                let qx = x / BOHR_ANGSTROMS;
                let qy = y / BOHR_ANGSTROMS;
                let qz = z / BOHR_ANGSTROMS;
                energy += 0.5 * (qx * qx + qy * qy + qz * qz);
                gradient.push([qx, qy, qz]);
            }
            SinglePointOutput::new(
                energy,
                gradient,
                None,
                true,
                Some("quadratic-fake-backend-1".to_owned()),
                "quadratic-fake",
                Some("deterministic-unit-test-only".to_owned()),
                Vec::new(),
            )
        }

        fn calls(&self) -> Vec<SinglePointRequest> {
            self.calls
                .lock()
                .expect("fake backend call log must not be poisoned")
                .clone()
        }
    }

    impl QuantumBackend for QuadraticFakeBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Pyscf
        }

        fn probe(&self) -> Result<BackendDescriptor, BackendError> {
            Ok(BackendDescriptor::new(
                BackendKind::Pyscf,
                Some("quadratic-fake-backend-1".to_owned()),
                "quadratic-fake",
                Some("deterministic-unit-test-only".to_owned()),
                None,
            ))
        }

        fn calculate_single_point(
            &self,
            request: &SinglePointRequest,
            cancel: &AtomicBool,
        ) -> Result<SinglePointOutput, BackendError> {
            let call_number = {
                let mut calls = self
                    .calls
                    .lock()
                    .expect("fake backend call log must not be poisoned");
                calls.push(request.clone());
                calls.len()
            };
            let positions: Vec<[f64; 3]> = request
                .atoms()
                .iter()
                .map(BackendGeometryAtom::position_array_angstrom)
                .collect();
            match self.behavior {
                FakeFiniteDifferenceBehavior::ErrorAtCall(call) if call == call_number => {
                    Err(BackendError::BackendFailed(format!(
                        "deterministic fake backend failure at call {call_number}"
                    )))
                }
                FakeFiniteDifferenceBehavior::CancelledErrorAtCall(call) if call == call_number => {
                    Err(BackendError::Cancelled)
                }
                FakeFiniteDifferenceBehavior::SetCancelAndReturnSuccessAtCall(call)
                    if call == call_number =>
                {
                    cancel.store(true, Ordering::Relaxed);
                    Ok(Self::model_output(&positions, request.atoms().len()))
                }
                FakeFiniteDifferenceBehavior::NonconvergedAtCall(call) if call == call_number => {
                    let mut output = Self::model_output(&positions, request.atoms().len());
                    output = SinglePointOutput::new(
                        output.energy_hartree(),
                        output.gradient_hartree_per_bohr().to_vec(),
                        None,
                        false,
                        output.backend_version().map(str::to_owned),
                        output.method_name().to_owned(),
                        output.method_version().map(str::to_owned),
                        Vec::new(),
                    );
                    Ok(output)
                }
                FakeFiniteDifferenceBehavior::MalformedGradientAtCall(call)
                    if call == call_number =>
                {
                    let output = Self::model_output(&positions, request.atoms().len());
                    Ok(SinglePointOutput::new(
                        output.energy_hartree(),
                        vec![[0.0; 3]; request.atoms().len() + 1],
                        None,
                        true,
                        output.backend_version().map(str::to_owned),
                        output.method_name().to_owned(),
                        output.method_version().map(str::to_owned),
                        Vec::new(),
                    ))
                }
                _ => Ok(Self::model_output(&positions, request.atoms().len())),
            }
        }
    }

    #[test]
    fn central_difference_execution_runs_exact_ordered_displaced_single_points() {
        let request = custom_request(&["H", "H"], &[[0.0, 0.0, 0.0], [0.741, 0.0, 0.0]], 0, 1);
        let backend = QuadraticFakeBackend::new(FakeFiniteDifferenceBehavior::Success);
        let cancel = AtomicBool::new(false);
        let report = execute_central_difference_for_request(
            &backend,
            &request,
            PYSCF_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
            &cancel,
        )
        .expect("valid request must produce an executable plan");

        assert_eq!(
            report.completion(),
            FiniteDifferenceExecutionCompletion::Complete
        );
        assert!(report.plan_matches_request());
        assert_eq!(report.planned_evaluation_count(), 12);
        assert_eq!(report.attempted_evaluation_count(), 12);
        assert_eq!(report.successful_evaluation_count(), 12);
        assert_eq!(report.not_executed_evaluation_count(), 0);
        let energies = report
            .energy_vector_hartree()
            .expect("complete successful execution must expose an aligned energy vector");
        assert_eq!(energies.len(), 12);
        assert!(energies.iter().all(|energy| energy.is_finite()));

        let calls = backend.calls();
        assert_eq!(calls.len(), 12);
        for (evaluation_index, call) in calls.iter().enumerate() {
            let expected_positions = report
                .plan()
                .evaluation_positions_angstrom(evaluation_index)
                .expect("planned evaluation positions exist");
            let actual_positions: Vec<[f64; 3]> = call
                .atoms()
                .iter()
                .map(BackendGeometryAtom::position_array_angstrom)
                .collect();
            assert_eq!(actual_positions, expected_positions);
            assert_eq!(call.total_charge_e(), request.total_charge_e());
            assert_eq!(call.multiplicity(), request.multiplicity());
            assert_eq!(
                call.solvation_environment(),
                request.solvation_environment()
            );
        }

        let central_positions: Vec<[f64; 3]> = request
            .atoms()
            .iter()
            .map(BackendGeometryAtom::position_array_angstrom)
            .collect();
        let central_output = QuadraticFakeBackend::model_output(&central_positions, 2);
        let screening = compare_analytic_gradient_with_central_difference(
            central_output.gradient_hartree_per_bohr(),
            report.plan(),
            &energies,
            &compliant_fd_metadata(),
            PYSCF_FINITE_DIFFERENCE_PROTOCOL,
        );
        assert_eq!(
            screening.status(),
            ValidationStatus::Pass,
            "deterministic quadratic execution and analytic model must agree: {:?}",
            screening.reasons()
        );
        assert_eq!(screening.component_comparisons().len(), 6);
    }

    #[test]
    fn central_difference_execution_is_fail_fast_and_preserves_unexecuted_rows() {
        let request = custom_request(&["H"], &[[0.0, 0.0, 0.0]], 0, 2);
        let backend = QuadraticFakeBackend::new(FakeFiniteDifferenceBehavior::ErrorAtCall(3));
        let cancel = AtomicBool::new(false);
        let report = execute_central_difference_for_request(
            &backend,
            &request,
            PYSCF_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
            &cancel,
        )
        .expect("valid request must produce an executable plan");

        assert_eq!(
            report.completion(),
            FiniteDifferenceExecutionCompletion::StoppedAfterFirstUnusableEvidence
        );
        assert_eq!(report.planned_evaluation_count(), 6);
        assert_eq!(report.attempted_evaluation_count(), 3);
        assert_eq!(report.successful_evaluation_count(), 2);
        assert_eq!(report.backend_error_evaluation_count(), 1);
        assert_eq!(report.not_executed_evaluation_count(), 3);
        assert!(report.energy_vector_hartree().is_none());
        assert_eq!(backend.calls().len(), 3);
        assert_eq!(
            report.outcomes()[2].status(),
            FiniteDifferenceEvaluationStatus::BackendError
        );
        assert!(
            report.outcomes()[2]
                .error()
                .expect("backend error evidence must be retained")
                .to_string()
                .contains("deterministic fake backend failure")
        );
        assert!(
            report
                .outcomes()
                .iter()
                .skip(3)
                .all(|outcome| outcome.status() == FiniteDifferenceEvaluationStatus::NotExecuted)
        );
    }

    #[test]
    fn central_difference_execution_treats_nonconverged_output_as_missing_evidence() {
        let request = custom_request(&["H"], &[[0.0, 0.0, 0.0]], 0, 2);
        let backend =
            QuadraticFakeBackend::new(FakeFiniteDifferenceBehavior::NonconvergedAtCall(1));
        let cancel = AtomicBool::new(false);
        let report = execute_central_difference_for_request(
            &backend,
            &request,
            PYSCF_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
            &cancel,
        )
        .expect("valid request must produce an executable plan");

        assert_eq!(report.attempted_evaluation_count(), 1);
        assert_eq!(report.unusable_output_evaluation_count(), 1);
        assert_eq!(report.not_executed_evaluation_count(), 5);
        assert!(report.energy_vector_hartree().is_none());
        let first = &report.outcomes()[0];
        assert_eq!(
            first.status(),
            FiniteDifferenceEvaluationStatus::OutputNotUsable
        );
        assert!(first.output().is_some());
        assert_eq!(
            first
                .output_validation()
                .expect("unusable output must have validation evidence")
                .status(),
            ValidationStatus::Fail
        );
        assert!(
            first
                .reasons()
                .iter()
                .any(|reason| reason.contains("not converged"))
        );
    }

    #[test]
    fn central_difference_execution_treats_malformed_output_as_missing_evidence() {
        let request = custom_request(&["H"], &[[0.0, 0.0, 0.0]], 0, 2);
        let backend =
            QuadraticFakeBackend::new(FakeFiniteDifferenceBehavior::MalformedGradientAtCall(1));
        let cancel = AtomicBool::new(false);
        let report = execute_central_difference_for_request(
            &backend,
            &request,
            PYSCF_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
            &cancel,
        )
        .expect("valid request must produce an executable plan");

        assert_eq!(report.attempted_evaluation_count(), 1);
        assert_eq!(report.unusable_output_evaluation_count(), 1);
        assert!(report.energy_vector_hartree().is_none());
        assert!(
            report.outcomes()[0]
                .reasons()
                .iter()
                .any(|reason| reason.contains("gradient has"))
        );
    }

    #[test]
    fn central_difference_execution_cancellation_before_first_row_prevents_any_backend_call() {
        let request = custom_request(&["H"], &[[0.0, 0.0, 0.0]], 0, 2);
        let backend = QuadraticFakeBackend::new(FakeFiniteDifferenceBehavior::Success);
        let cancel = AtomicBool::new(true);
        let report = execute_central_difference_for_request(
            &backend,
            &request,
            PYSCF_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
            &cancel,
        )
        .expect("valid request must produce an executable plan");

        assert_eq!(
            report.completion(),
            FiniteDifferenceExecutionCompletion::Cancelled
        );
        assert_eq!(report.attempted_evaluation_count(), 0);
        assert_eq!(report.successful_evaluation_count(), 0);
        assert_eq!(report.backend_error_evaluation_count(), 0);
        assert_eq!(report.cancelled_evaluation_count(), 1);
        assert_eq!(report.not_executed_evaluation_count(), 5);
        assert!(report.energy_vector_hartree().is_none());
        assert!(backend.calls().is_empty());
        assert!(
            report
                .termination_reason()
                .expect("pre-call cancellation must have an explicit termination reason")
                .contains("cancelled before evaluation index 0")
        );
        let cancelled = &report.outcomes()[0];
        assert_eq!(
            cancelled.status(),
            FiniteDifferenceEvaluationStatus::Cancelled
        );
        assert!(cancelled.wall_time().is_none());
        assert!(cancelled.output().is_none());
        assert!(cancelled.error().is_none());
        assert!(cancelled.reasons().iter().any(|reason| {
            reason.contains("cancellation was requested before the displaced backend call")
        }));
        assert!(
            report
                .outcomes()
                .iter()
                .skip(1)
                .all(
                    |outcome| outcome.status() == FiniteDifferenceEvaluationStatus::NotExecuted
                        && outcome.wall_time().is_none()
                        && outcome.output().is_none()
                        && outcome.error().is_none()
                )
        );
    }

    #[test]
    fn central_difference_execution_post_return_cancellation_is_not_success_evidence() {
        let gas_request = custom_request(&["H"], &[[0.0, 0.0, 0.0]], 0, 2);
        let solvation =
            SolvationEnvironment::implicit(ImplicitSolvationModel::Alpb, CanonicalSolvent::Water);
        let request = SinglePointRequest::new_with_solvation(
            gas_request.atoms().to_vec(),
            gas_request.total_charge_e(),
            gas_request.multiplicity(),
            solvation,
        );
        let backend = QuadraticFakeBackend::new(
            FakeFiniteDifferenceBehavior::SetCancelAndReturnSuccessAtCall(2),
        );
        let cancel = AtomicBool::new(false);
        let report = execute_central_difference_for_request(
            &backend,
            &request,
            PYSCF_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
            &cancel,
        )
        .expect("valid request must produce an executable plan");

        assert_eq!(
            report.completion(),
            FiniteDifferenceExecutionCompletion::Cancelled
        );
        assert_eq!(report.attempted_evaluation_count(), 2);
        assert_eq!(report.successful_evaluation_count(), 1);
        assert_eq!(report.cancelled_evaluation_count(), 1);
        assert_eq!(report.not_executed_evaluation_count(), 4);
        assert!(report.energy_vector_hartree().is_none());
        let calls = backend.calls();
        assert_eq!(
            calls.len(),
            2,
            "cancellation observed at the second row must prevent later displaced calls"
        );
        for call in &calls {
            assert_eq!(call.total_charge_e(), request.total_charge_e());
            assert_eq!(call.multiplicity(), request.multiplicity());
            assert_eq!(call.solvation_environment(), solvation);
        }

        assert_eq!(
            report.outcomes()[0].status(),
            FiniteDifferenceEvaluationStatus::Success,
            "the row accepted before cancellation remains honest partial execution evidence"
        );
        let cancelled = &report.outcomes()[1];
        assert_eq!(
            cancelled.status(),
            FiniteDifferenceEvaluationStatus::Cancelled
        );
        assert!(cancelled.wall_time().is_some());
        assert!(
            cancelled.output().is_some(),
            "raw returned output may be retained even though it is not accepted evidence"
        );
        assert_eq!(
            cancelled
                .output_validation()
                .expect("returned output must retain independent usability validation")
                .status(),
            ValidationStatus::Pass
        );
        assert!(cancelled.error().is_none());
        assert!(
            cancelled
                .reasons()
                .iter()
                .any(|reason| reason.contains("after the backend returned")
                    && reason.contains("not successful finite-difference evidence"))
        );
        assert!(
            report
                .outcomes()
                .iter()
                .skip(2)
                .all(|outcome| outcome.status() == FiniteDifferenceEvaluationStatus::NotExecuted)
        );
    }

    #[test]
    fn central_difference_execution_classifies_exact_backend_cancellation_without_success_evidence()
    {
        let request = custom_request(&["H"], &[[0.0, 0.0, 0.0]], 0, 2);
        let backend =
            QuadraticFakeBackend::new(FakeFiniteDifferenceBehavior::CancelledErrorAtCall(1));
        let cancel = AtomicBool::new(false);
        let report = execute_central_difference_for_request(
            &backend,
            &request,
            PYSCF_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
            &cancel,
        )
        .expect("valid request must produce an executable plan");

        assert_eq!(
            report.completion(),
            FiniteDifferenceExecutionCompletion::Cancelled
        );
        assert_eq!(report.attempted_evaluation_count(), 1);
        assert_eq!(report.successful_evaluation_count(), 0);
        assert_eq!(report.backend_error_evaluation_count(), 0);
        assert_eq!(report.cancelled_evaluation_count(), 1);
        assert_eq!(report.not_executed_evaluation_count(), 5);
        assert!(report.energy_vector_hartree().is_none());
        assert_eq!(backend.calls().len(), 1);
        let first = &report.outcomes()[0];
        assert_eq!(first.status(), FiniteDifferenceEvaluationStatus::Cancelled);
        assert!(first.wall_time().is_some());
        assert_eq!(first.error(), Some(&BackendError::Cancelled));
        assert!(first.output().is_none());
        assert!(
            first
                .reasons()
                .iter()
                .any(|reason| reason.contains("backend reported cancellation"))
        );
    }

    #[test]
    fn central_difference_execution_refuses_plan_request_mismatch_without_backend_call() {
        let planned_request = custom_request(&["H"], &[[0.0, 0.0, 0.0]], 0, 2);
        let mismatched_request = custom_request(&["H"], &[[0.1, 0.0, 0.0]], 0, 2);
        let plan = central_difference_plan_for_request(
            &planned_request,
            PYSCF_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
        )
        .expect("planned request must construct a plan");
        let backend = QuadraticFakeBackend::new(FakeFiniteDifferenceBehavior::Success);
        let cancel = AtomicBool::new(false);
        let report = execute_central_difference_plan(&backend, &mismatched_request, &plan, &cancel);

        assert_eq!(
            report.completion(),
            FiniteDifferenceExecutionCompletion::NotStarted
        );
        assert!(!report.plan_matches_request());
        assert_eq!(report.attempted_evaluation_count(), 0);
        assert_eq!(report.not_executed_evaluation_count(), 6);
        assert!(backend.calls().is_empty());
        assert!(
            report
                .termination_reason()
                .expect("mismatch termination reason must be explicit")
                .contains("do not exactly match")
        );
    }

    #[test]
    fn validation_status_combines_failure_above_not_comparable() {
        assert_eq!(
            ValidationStatus::Pass.combine(ValidationStatus::Warning),
            ValidationStatus::Warning
        );
        assert_eq!(
            ValidationStatus::Warning.combine(ValidationStatus::NotComparable),
            ValidationStatus::NotComparable
        );
        assert_eq!(
            ValidationStatus::NotComparable.combine(ValidationStatus::Fail),
            ValidationStatus::Fail
        );
    }

    #[test]
    fn exact_provenance_passes_strict_energy_regression_compatibility() {
        let observed = complete_provenance();
        let reference = complete_provenance();
        let report = assess_provenance_compatibility(
            &observed,
            &reference,
            ProvenanceCompatibilityMode::EnergyRegression,
        );
        assert_eq!(report.status(), ValidationStatus::Pass);
        assert!(report.reasons().is_empty());
        assert!(
            report
                .limitations()
                .iter()
                .any(|limitation| limitation.contains("never silently treated as equal"))
        );
    }

    #[test]
    fn provenance_backend_and_settings_mismatches_are_not_comparable() {
        let observed = complete_provenance_for(BackendKind::Pyscf);
        let wrong_backend = complete_provenance_for(BackendKind::Xtb);
        let report = assess_provenance_compatibility(
            &observed,
            &wrong_backend,
            ProvenanceCompatibilityMode::EnergyRegression,
        );
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert!(
            report
                .reasons()
                .iter()
                .any(|reason| reason.contains("backend kind"))
        );

        let mut changed_settings = numerical_settings();
        changed_settings.insert("dft.grid_level".to_owned(), "4".to_owned());
        let wrong_settings = complete_provenance().with_numerical_settings(changed_settings, true);
        let settings_report = assess_provenance_compatibility(
            &observed,
            &wrong_settings,
            ProvenanceCompatibilityMode::EnergyRegression,
        );
        assert_eq!(settings_report.status(), ValidationStatus::NotComparable);
        assert!(
            settings_report
                .numerical_setting_comparisons()
                .iter()
                .any(|comparison| comparison.status() == NumericalSettingStatus::ValueMismatch)
        );
    }

    #[test]
    fn missing_noncritical_provenance_warns_in_screening_and_blocks_energy_regression() {
        let sparse = BackendRunProvenance::for_kind(BackendKind::Pyscf)
            .with_method_name(TEST_METHOD_NAME)
            .with_numerical_settings(numerical_settings(), true);
        let reference = complete_provenance();

        let screening = assess_provenance_compatibility(
            &sparse,
            &reference,
            ProvenanceCompatibilityMode::Screening,
        );
        assert_eq!(screening.status(), ValidationStatus::Warning);
        assert!(
            screening
                .reasons()
                .iter()
                .any(|reason| reason.contains("backend version"))
        );

        let strict = assess_provenance_compatibility(
            &sparse,
            &reference,
            ProvenanceCompatibilityMode::EnergyRegression,
        );
        assert_eq!(strict.status(), ValidationStatus::NotComparable);
    }

    #[test]
    fn explicit_not_applicable_fields_can_be_exactly_compatible() {
        let explicit = BackendRunProvenance::for_kind(BackendKind::Pyscf)
            .with_backend_version(TEST_BACKEND_VERSION)
            .with_method_name(TEST_METHOD_NAME)
            .with_method_version_not_applicable()
            .with_basis_not_applicable()
            .with_numerical_settings(BTreeMap::new(), true);
        let reference = explicit.clone();
        let report = assess_provenance_compatibility(
            &explicit,
            &reference,
            ProvenanceCompatibilityMode::EnergyRegression,
        );
        assert_eq!(report.status(), ValidationStatus::Pass);
        assert!(
            report
                .field_comparisons()
                .iter()
                .any(|comparison| comparison.status() == ProvenanceFieldStatus::NotApplicableMatch)
        );
    }

    #[test]
    fn empty_numerical_setting_is_invalid_even_when_textually_matching() {
        let settings = BTreeMap::from([("scf.conv_tol".to_owned(), "   ".to_owned())]);
        let provenance = complete_provenance().with_numerical_settings(settings, true);
        let reference = provenance.clone();
        let report = assess_provenance_compatibility(
            &provenance,
            &reference,
            ProvenanceCompatibilityMode::EnergyRegression,
        );
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert!(
            report
                .numerical_setting_comparisons()
                .iter()
                .any(|comparison| comparison.status() == NumericalSettingStatus::EmptyKeyOrValue)
        );
    }

    #[test]
    fn output_provenance_constructor_preserves_known_fields_and_marks_settings_incomplete() {
        let output = successful_output(2, -1.0);
        let provenance = BackendRunProvenance::from_output(BackendKind::Pyscf, &output);
        assert_eq!(provenance.backend_kind(), Some(BackendKind::Pyscf));
        assert_eq!(
            provenance.backend_version().as_str(),
            Some(TEST_BACKEND_VERSION)
        );
        assert_eq!(provenance.method_name().as_str(), Some(TEST_METHOD_NAME));
        assert_eq!(
            provenance.method_version().as_str(),
            Some(TEST_METHOD_VERSION)
        );
        assert!(!provenance.numerical_settings_complete());
    }

    #[test]
    fn descriptor_provenance_constructor_copies_exact_metadata_without_inventing() {
        // Synthetic test-only descriptor strings; no real backend installation
        // is represented or claimed here.
        let descriptor = BackendDescriptor::new(
            BackendKind::Pyscf,
            Some("descriptor-backend-version".to_owned()),
            "descriptor-method-name",
            Some("descriptor-method-version".to_owned()),
            None,
        );
        let provenance = BackendRunProvenance::from_descriptor(&descriptor);
        assert_eq!(provenance.backend_kind(), Some(BackendKind::Pyscf));
        assert_eq!(
            provenance.backend_version().as_str(),
            Some("descriptor-backend-version")
        );
        assert_eq!(
            provenance.method_name().as_str(),
            Some("descriptor-method-name")
        );
        assert_eq!(
            provenance.method_version().as_str(),
            Some("descriptor-method-version")
        );
        // The descriptor carries no separate basis/parameter-set identity and
        // no numerical settings, so both remain explicitly unknown/incomplete
        // rather than being invented.
        assert!(provenance.basis_name().is_unknown());
        assert!(provenance.numerical_settings().is_empty());
        assert!(!provenance.numerical_settings_complete());
    }

    #[test]
    fn descriptor_provenance_constructor_leaves_absent_optional_metadata_unknown() {
        let descriptor =
            BackendDescriptor::new(BackendKind::Xtb, None, "xtb-test-method", None, None);
        let provenance = BackendRunProvenance::from_descriptor(&descriptor);
        assert_eq!(provenance.backend_kind(), Some(BackendKind::Xtb));
        assert_eq!(provenance.method_name().as_str(), Some("xtb-test-method"));
        // Absent optional descriptor metadata is neither invented nor positively
        // asserted as not-applicable; it remains explicitly unknown.
        assert!(matches!(
            provenance.backend_version(),
            ProvenanceFieldValue::Unknown
        ));
        assert!(matches!(
            provenance.method_version(),
            ProvenanceFieldValue::Unknown
        ));
    }

    #[test]
    fn descriptor_provenance_copies_values_exactly_without_normalization() {
        // Exact, case-sensitive copying: mixed case, whitespace and punctuation
        // are preserved verbatim because provenance comparison never normalizes.
        let descriptor = BackendDescriptor::new(
            BackendKind::Pyscf,
            Some("  Version-2.0 RC1 ".to_owned()),
            "MixedCase Method/x.y",
            Some("METHOD-version-BETA".to_owned()),
            None,
        );
        let provenance = BackendRunProvenance::from_descriptor(&descriptor);
        assert_eq!(
            provenance.backend_version().as_str(),
            Some("  Version-2.0 RC1 ")
        );
        assert_eq!(
            provenance.method_name().as_str(),
            Some("MixedCase Method/x.y")
        );
        assert_eq!(
            provenance.method_version().as_str(),
            Some("METHOD-version-BETA")
        );
    }

    #[test]
    fn not_applicable_method_version_conflicts_with_versioned_output() {
        let output = successful_output(2, -1.0);
        let provenance = complete_provenance().with_method_version_not_applicable();
        let report = assess_observed_output_provenance(&provenance, &output);
        assert_eq!(report.status(), ValidationStatus::Warning);
        assert!(
            report
                .reasons()
                .iter()
                .any(|reason| reason.contains("marked not applicable but the output carries"))
        );
    }

    #[test]
    fn unknown_observed_output_provenance_is_warning_never_silent_pass() {
        let output = successful_output(2, -1.0);
        let report = assess_observed_output_provenance(&BackendRunProvenance::unknown(), &output);
        assert_eq!(report.status(), ValidationStatus::Warning);
        assert!(
            report
                .reasons()
                .iter()
                .any(|reason| reason.contains("backend kind is unknown"))
        );
        assert!(
            report
                .reasons()
                .iter()
                .any(|reason| reason.contains("numerically relevant settings"))
        );
    }

    #[test]
    fn input_compatibility_requires_exact_state_and_reference_order() {
        let request = request_for_reference_case(ReferenceCaseId::H2);
        assert_eq!(
            input_compatible_reference_case_ids(&request),
            vec![ReferenceCaseId::H2]
        );

        let wrong_charge = custom_request(
            &["H", "H"],
            &reference_case(ReferenceCaseId::H2).coordinates_angstrom(),
            1,
            1,
        );
        let report = assess_reference_input_compatibility(
            &wrong_charge,
            reference_case(ReferenceCaseId::H2),
        );
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert!(!report.charge_match());

        let water = reference_case(ReferenceCaseId::H2O);
        let water_positions = water.coordinates_angstrom();
        let permuted_positions = [water_positions[1], water_positions[0], water_positions[2]];
        let permuted = custom_request(&["H", "O", "H"], &permuted_positions, 0, 1);
        let permuted_report = assess_reference_input_compatibility(&permuted, water);
        assert_eq!(permuted_report.status(), ValidationStatus::NotComparable);
        assert!(!permuted_report.element_sequence_match());
    }

    #[test]
    fn mismatched_atomic_numbers_are_not_comparable_even_when_symbols_match() {
        let case = reference_case(ReferenceCaseId::H2);
        let positions = case.coordinates_angstrom();
        // Both atoms carry the exact reference symbol "H", but the second
        // atom's atomic number 8 contradicts hydrogen's atomic number 1: the
        // nuclear identity of the request differs from the reference case even
        // though every element symbol string matches exactly.
        let atoms = vec![
            backend_atom(1, "H", positions[0]),
            BackendGeometryAtom::new(
                AtomId::new(2).expect("positive test atom ids are valid"),
                8,
                "H",
                Position::new(positions[1][0], positions[1][1], positions[1][2])
                    .expect("test positions are finite"),
            ),
        ];
        let request = SinglePointRequest::new(atoms, 0, 1);
        let report = assess_reference_input_compatibility(&request, case);
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert!(report.atom_count_match());
        assert!(report.element_sequence_match());
        assert!(!report.atomic_number_sequence_match());
        assert!(report.charge_match());
        assert!(report.multiplicity_match());
        assert!(
            report
                .reasons()
                .iter()
                .any(|reason| reason.contains("atomic numbers do not match"))
        );
        // The contradictory input must not select the reference case in the
        // compatible-case lookup either.
        assert!(input_compatible_reference_case_ids(&request).is_empty());

        // The same input geometry with consistent nuclear identity stays
        // comparable, confirming the mismatch above is the atomic number.
        let consistent = request_for_reference_case(ReferenceCaseId::H2);
        let consistent_report = assess_reference_input_compatibility(&consistent, case);
        assert_eq!(consistent_report.status(), ValidationStatus::Pass);
        assert!(consistent_report.atomic_number_sequence_match());
    }

    #[test]
    fn mismatched_atomic_numbers_block_geometry_and_energy_comparison() {
        // Geometry and energy-regression entry points both gate on input
        // compatibility, so a nuclear-identity contradiction must propagate
        // there as not-comparable rather than being screened numerically.
        let case = reference_case(ReferenceCaseId::H2);
        let positions = case.coordinates_angstrom();
        let atoms = vec![
            backend_atom(1, "H", positions[0]),
            BackendGeometryAtom::new(
                AtomId::new(2).expect("positive test atom ids are valid"),
                6,
                "H",
                Position::new(positions[1][0], positions[1][1], positions[1][2])
                    .expect("test positions are finite"),
            ),
        ];
        let request = SinglePointRequest::new(atoms, 0, 1);

        let geometry = validate_request_geometry_against_reference(
            &request,
            case,
            ObservedGeometryKind::ReferenceInputConstruction,
        );
        assert_eq!(geometry.status(), ValidationStatus::NotComparable);
        assert!(geometry.group_results().is_empty());

        let output = successful_output(request.atoms().len(), -1.0);
        let provenance = complete_provenance();
        let reference =
            synthetic_energy_reference(ReferenceCaseId::H2, -1.0, complete_provenance());
        let energy =
            validate_energy_regression(case, &request, &output, &provenance, Some(&reference));
        assert_eq!(energy.status(), ValidationStatus::NotComparable);
        assert_eq!(energy.signed_difference_hartree(), None);
    }

    #[test]
    fn exact_h2_reference_input_geometry_passes_screening() {
        let case = reference_case(ReferenceCaseId::H2);
        let report = validate_geometry_against_reference(
            case,
            &case.coordinates_angstrom(),
            ObservedGeometryKind::ReferenceInputConstruction,
        );
        assert_eq!(report.status(), ValidationStatus::Pass);
        assert_eq!(
            report.reference_kind(),
            GeometryReferenceKind::EquilibriumRe
        );
        assert_eq!(report.group_results().len(), 1);
        assert_eq!(
            report.group_results()[0].within_screening_limit(),
            Some(true)
        );
        assert!(
            report
                .limitations()
                .iter()
                .any(|limitation| limitation.contains("input fidelity"))
        );
    }

    #[test]
    fn water_symmetry_equivalent_observables_are_extracted_as_groups() {
        let case = reference_case(ReferenceCaseId::H2O);
        let report = validate_geometry_against_reference(
            case,
            &case.coordinates_angstrom(),
            ObservedGeometryKind::ReferenceInputConstruction,
        );
        assert_eq!(report.status(), ValidationStatus::Pass);
        assert_eq!(report.group_results().len(), 2);
        let lengths = &report.group_results()[0];
        assert_eq!(lengths.kind(), ObservableKind::BondLength);
        assert_eq!(lengths.values().unwrap().len(), 2);
        assert!(lengths.max_pairwise_spread().unwrap() < 1.0e-10);
        let angle = &report.group_results()[1];
        assert_eq!(angle.kind(), ObservableKind::BondAngle);
        assert_eq!(angle.within_screening_limit(), Some(true));
    }

    #[test]
    fn perturbed_water_geometry_can_fail_angle_screening() {
        let case = reference_case(ReferenceCaseId::H2O);
        let mut positions = case.coordinates_angstrom();
        positions[1][2] -= 0.25;
        let report = validate_geometry_against_reference(
            case,
            &positions,
            ObservedGeometryKind::ReferenceInputConstruction,
        );
        assert_eq!(report.status(), ValidationStatus::Fail);
        let angle = report
            .group_results()
            .iter()
            .find(|group| group.kind() == ObservableKind::BondAngle)
            .expect("water has an angle group");
        assert_eq!(angle.within_screening_limit(), Some(false));
    }

    #[test]
    fn perturbed_h2_geometry_fails_bond_length_screening() {
        let case = reference_case(ReferenceCaseId::H2);
        let mut positions = case.coordinates_angstrom();
        positions[1][2] += 0.04;
        let report = validate_geometry_against_reference(
            case,
            &positions,
            ObservedGeometryKind::ReferenceInputConstruction,
        );
        assert_eq!(report.status(), ValidationStatus::Fail);
        assert_eq!(
            report.group_results()[0].within_screening_limit(),
            Some(false)
        );
        assert!(
            report.group_results()[0]
                .reasons()
                .iter()
                .any(|reason| reason.contains("exceeds the provisional screening limit"))
        );
    }

    #[test]
    fn vibrationally_averaged_geometry_is_not_comparable_with_equilibrium_re() {
        let case = reference_case(ReferenceCaseId::H2);
        let report = validate_geometry_against_reference(
            case,
            &case.coordinates_angstrom(),
            ObservedGeometryKind::VibrationallyAveragedR0,
        );
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert_eq!(
            report.kind_compatibility(),
            GeometryKindCompatibility::Incompatible
        );
        assert!(report.group_results().is_empty());
        assert!(
            report
                .reasons()
                .iter()
                .any(|reason| reason.contains("not interchangeable"))
        );
    }

    #[test]
    fn unclear_legacy_nh3_reference_is_numeric_but_never_unqualified_pass() {
        let case = reference_case(ReferenceCaseId::NH3);
        let report = validate_geometry_against_reference(
            case,
            &case.coordinates_angstrom(),
            ObservedGeometryKind::ReferenceInputConstruction,
        );
        assert_eq!(report.status(), ValidationStatus::Warning);
        assert_eq!(
            report.reference_kind(),
            GeometryReferenceKind::LegacySpectroscopicTypeUnclear
        );
        assert!(
            report
                .group_results()
                .iter()
                .all(|group| group.within_screening_limit() == Some(true))
        );
        assert!(
            report
                .limitations()
                .iter()
                .any(|limitation| limitation.contains("unclear"))
        );
    }

    #[test]
    fn unspecified_geometry_type_is_qualified_even_when_numbers_match() {
        let case = reference_case(ReferenceCaseId::H2);
        let report = validate_geometry_against_reference(
            case,
            &case.coordinates_angstrom(),
            ObservedGeometryKind::Unspecified,
        );
        assert_eq!(report.status(), ValidationStatus::Warning);
        assert_eq!(
            report.kind_compatibility(),
            GeometryKindCompatibility::Qualified
        );
        assert!(
            report
                .group_results()
                .iter()
                .all(|group| group.status() == ValidationStatus::Warning)
        );
    }

    #[test]
    fn absent_energy_reference_is_not_comparable_and_not_fabricated() {
        let request = request_for_reference_case(ReferenceCaseId::H2);
        let output = successful_output(request.atoms().len(), -1.0);
        let provenance = complete_provenance();
        let report = validate_energy_regression(
            reference_case(ReferenceCaseId::H2),
            &request,
            &output,
            &provenance,
            None,
        );
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert_eq!(report.reference_energy_hartree(), None);
        assert!(
            report
                .reasons()
                .iter()
                .any(|reason| reason.contains("no reference energy was fabricated"))
        );
    }

    #[test]
    fn exact_same_code_energy_regression_passes_within_tolerance() {
        let request = request_for_reference_case(ReferenceCaseId::H2);
        let output = successful_output(request.atoms().len(), -0.999999995);
        let provenance = complete_provenance();
        let reference =
            synthetic_energy_reference(ReferenceCaseId::H2, -1.0, complete_provenance());
        let report = validate_energy_regression(
            reference_case(ReferenceCaseId::H2),
            &request,
            &output,
            &provenance,
            Some(&reference),
        );
        assert_eq!(report.status(), ValidationStatus::Pass);
        assert_eq!(report.within_tolerance(), Some(true));
        assert!(report.abs_difference_hartree().unwrap() <= 1.0e-8);
        assert!(
            report
                .limitations()
                .iter()
                .any(|limitation| limitation == SYNTHETIC_REFERENCE_LIMITATION)
        );
    }

    #[test]
    fn energy_regression_outside_tolerance_fails_after_exact_compatibility() {
        let request = request_for_reference_case(ReferenceCaseId::H2);
        let output = successful_output(request.atoms().len(), -0.9999995);
        let provenance = complete_provenance();
        let reference =
            synthetic_energy_reference(ReferenceCaseId::H2, -1.0, complete_provenance());
        let report = validate_energy_regression(
            reference_case(ReferenceCaseId::H2),
            &request,
            &output,
            &provenance,
            Some(&reference),
        );
        assert_eq!(report.status(), ValidationStatus::Fail);
        assert_eq!(report.within_tolerance(), Some(false));
    }

    #[test]
    fn energy_regression_provenance_mismatch_is_not_comparable_without_numeric_delta() {
        let request = request_for_reference_case(ReferenceCaseId::H2);
        let output = successful_output(request.atoms().len(), -1.0);
        let provenance = complete_provenance();
        let reference = synthetic_energy_reference(
            ReferenceCaseId::H2,
            -1.0,
            complete_provenance().with_backend_version("other-backend-version"),
        );
        let report = validate_energy_regression(
            reference_case(ReferenceCaseId::H2),
            &request,
            &output,
            &provenance,
            Some(&reference),
        );
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert_eq!(report.signed_difference_hartree(), None);
        assert!(
            report
                .reasons()
                .iter()
                .any(|reason| reason.contains("exact same-code"))
        );
    }

    #[test]
    fn energy_regression_requires_reference_geometry_within_vetted_tolerance() {
        let case = reference_case(ReferenceCaseId::H2);
        let mut positions = case.coordinates_angstrom();
        positions[1][2] += 1.0e-5;
        let request = custom_request(&["H", "H"], &positions, 0, 1);
        let output = successful_output(request.atoms().len(), -1.0);
        let provenance = complete_provenance();
        let reference =
            synthetic_energy_reference(ReferenceCaseId::H2, -1.0, complete_provenance());
        let report =
            validate_energy_regression(case, &request, &output, &provenance, Some(&reference));
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert_eq!(report.signed_difference_hartree(), None);
        assert!(
            report
                .reasons()
                .iter()
                .any(|reason| reason.contains("reference-case internal geometry"))
        );
    }

    #[test]
    fn energy_reference_constructor_rejects_invalid_or_empty_metadata() {
        let provenance = complete_provenance();
        let tolerances = EnergyRegressionGeometryTolerances::new(0.03, 3.0).unwrap();
        assert!(matches!(
            EnergyRegressionReference::new(
                ReferenceCaseId::H2,
                f64::NAN,
                1.0e-8,
                tolerances,
                provenance.clone(),
                "synthetic",
                Vec::new(),
            ),
            Err(EnergyRegressionReferenceError::NonFiniteEnergy { .. })
        ));
        assert!(matches!(
            EnergyRegressionReference::new(
                ReferenceCaseId::H2,
                -1.0,
                -1.0e-8,
                tolerances,
                provenance.clone(),
                "synthetic",
                Vec::new(),
            ),
            Err(EnergyRegressionReferenceError::InvalidEnergyTolerance { .. })
        ));
        assert!(matches!(
            EnergyRegressionReference::new(
                ReferenceCaseId::H2,
                -1.0,
                1.0e-8,
                tolerances,
                provenance,
                "   ",
                Vec::new(),
            ),
            Err(EnergyRegressionReferenceError::EmptySourceLabel)
        ));
    }

    #[test]
    fn central_difference_plan_has_required_ordering_conversion_and_positions() {
        let positions = [[0.2, -0.1, 0.3]];
        let displacement_bohr = PYSCF_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr();
        let plan = build_central_difference_plan(&positions, displacement_bohr).unwrap();
        assert_eq!(plan.atom_count(), 1);
        assert_eq!(plan.evaluation_count(), 6);
        assert_close(
            plan.displacement_angstrom(),
            displacement_bohr * BOHR_ANGSTROMS,
            1.0e-15,
        );
        assert_eq!(
            plan.evaluations()[0].direction(),
            FiniteDifferenceDirection::Positive
        );
        assert_eq!(
            plan.evaluations()[1].direction(),
            FiniteDifferenceDirection::Negative
        );
        assert_eq!(plan.pair_indices(0, 0), Some((0, 1)));
        let plus = plan.evaluation_positions_angstrom(0).unwrap();
        assert_close(
            plus[0][0] - positions[0][0],
            plan.displacement_angstrom(),
            1.0e-15,
        );
    }

    #[test]
    fn finite_difference_matches_quadratic_model_gradient() {
        let protocol = PYSCF_FINITE_DIFFERENCE_PROTOCOL;
        let positions = [[0.2, 0.0, 0.0]];
        let plan = build_central_difference_plan(&positions, protocol.displacement_bohr()).unwrap();
        let force_constant = 3.5;
        let energies: Vec<f64> = (0..plan.evaluation_count())
            .map(|index| {
                let evaluation_positions = plan.evaluation_positions_angstrom(index).unwrap();
                let x_bohr = evaluation_positions[0][0] / BOHR_ANGSTROMS;
                0.5 * force_constant * x_bohr * x_bohr + 1.25
            })
            .collect();
        let x0_bohr = positions[0][0] / BOHR_ANGSTROMS;
        let analytic = [[force_constant * x0_bohr, 0.0, 0.0]];
        let report = compare_analytic_gradient_with_central_difference(
            &analytic,
            &plan,
            &energies,
            &compliant_fd_metadata(),
            protocol,
        );
        assert_eq!(report.status(), ValidationStatus::Pass);
        assert_eq!(report.component_comparisons().len(), 3);
        assert!(
            report
                .component_comparisons()
                .iter()
                .all(|comparison| comparison.within_screening_limit())
        );
    }

    #[test]
    fn gradient_screening_limit_is_inclusive_and_exceeding_it_fails() {
        let protocol = PYSCF_FINITE_DIFFERENCE_PROTOCOL;
        let plan = build_central_difference_plan(&[[0.0, 0.0, 0.0]], protocol.displacement_bohr())
            .unwrap();
        let energies = vec![0.0; plan.evaluation_count()];
        let limit = SCREENING_GRADIENT_LIMIT_HARTREE_PER_BOHR;

        let exact = compare_analytic_gradient_with_central_difference(
            &[[limit, 0.0, 0.0]],
            &plan,
            &energies,
            &compliant_fd_metadata(),
            protocol,
        );
        assert_eq!(exact.status(), ValidationStatus::Pass);

        let exceeding = compare_analytic_gradient_with_central_difference(
            &[[limit * 1.000001, 0.0, 0.0]],
            &plan,
            &energies,
            &compliant_fd_metadata(),
            protocol,
        );
        assert_eq!(exceeding.status(), ValidationStatus::Fail);
        assert!(
            exceeding
                .reasons()
                .iter()
                .any(|reason| reason.contains("exceeds provisional screening limit"))
        );
    }

    #[test]
    fn missing_or_wrong_finite_difference_metadata_is_not_comparable() {
        let protocol = PYSCF_FINITE_DIFFERENCE_PROTOCOL;
        let plan = build_central_difference_plan(&[[0.0, 0.0, 0.0]], protocol.displacement_bohr())
            .unwrap();
        let energies = vec![0.0; plan.evaluation_count()];
        let missing = compare_analytic_gradient_with_central_difference(
            &[[0.0, 0.0, 0.0]],
            &plan,
            &energies,
            &FiniteDifferenceRunMetadata::unknown(),
            protocol,
        );
        assert_eq!(missing.status(), ValidationStatus::NotComparable);
        assert!(missing.component_comparisons().is_empty());
        assert!(
            missing
                .metadata_report()
                .reasons()
                .iter()
                .any(|reason| reason.contains("metadata is missing"))
        );

        let wrong_scf = FiniteDifferenceRunMetadata::new(
            Some(protocol.scheme()),
            Some(protocol.displacement_bohr()),
            Some(1.0e-7),
            Some(protocol.dft_grid_level_minimum()),
            Some(protocol.dft_grid_pruning_policy()),
        );
        let wrong_report = compare_analytic_gradient_with_central_difference(
            &[[0.0, 0.0, 0.0]],
            &plan,
            &energies,
            &wrong_scf,
            protocol,
        );
        assert_eq!(wrong_report.status(), ValidationStatus::NotComparable);
        assert!(wrong_report.component_comparisons().is_empty());
    }

    #[test]
    fn finite_difference_plan_displacement_must_match_protocol_exactly() {
        let protocol = PYSCF_FINITE_DIFFERENCE_PROTOCOL;
        let wrong_plan =
            build_central_difference_plan(&[[0.0, 0.0, 0.0]], protocol.displacement_bohr() * 2.0)
                .unwrap();
        let energies = vec![0.0; wrong_plan.evaluation_count()];
        let report = compare_analytic_gradient_with_central_difference(
            &[[0.0, 0.0, 0.0]],
            &wrong_plan,
            &energies,
            &compliant_fd_metadata(),
            protocol,
        );
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert!(report.component_comparisons().is_empty());
        assert!(
            report
                .reasons()
                .iter()
                .any(|reason| reason.contains("does not match required protocol displacement"))
        );
    }

    #[test]
    fn xtb_compliant_exact_metadata_passes_protocol_assessment() {
        let report = assess_xtb_finite_difference_metadata(
            &compliant_xtb_fd_metadata(),
            XTB_FINITE_DIFFERENCE_PROTOCOL,
        );
        assert_eq!(report.status(), ValidationStatus::Pass);
        assert!(report.reasons().is_empty());
        assert!(
            report
                .checks()
                .iter()
                .all(|check| check.status() == ValidationStatus::Pass)
        );
    }

    #[test]
    fn xtb_tighter_accuracy_is_exactly_a_different_protocol_not_a_substitute() {
        let protocol = XTB_FINITE_DIFFERENCE_PROTOCOL;
        let tighter = XtbFiniteDifferenceRunMetadata::new(
            Some(protocol.scheme()),
            Some(protocol.displacement_bohr()),
            Some(0.0001),
            Some(true),
            Some(BackendKind::Xtb),
            Some(protocol.backend_version().to_owned()),
            Some(protocol.method_name().to_owned()),
        );
        let report = assess_xtb_finite_difference_metadata(&tighter, protocol);
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert!(report.checks().iter().any(|check| check.requirement()
            == XtbFiniteDifferenceMetadataRequirement::SccAccuracy
            && check.status() == ValidationStatus::NotComparable));
        assert!(
            report
                .reasons()
                .iter()
                .any(|reason| reason.contains("tighter or looser values are a different protocol"))
        );
    }

    #[test]
    fn xtb_protocol_requires_explicit_acc_and_pinned_native_method_identity() {
        let protocol = XTB_FINITE_DIFFERENCE_PROTOCOL;
        let implicit = XtbFiniteDifferenceRunMetadata::new(
            Some(protocol.scheme()),
            Some(protocol.displacement_bohr()),
            Some(protocol.scc_accuracy()),
            Some(false),
            Some(BackendKind::Xtb),
            Some(protocol.backend_version().to_owned()),
            Some(protocol.method_name().to_owned()),
        );
        let implicit_report = assess_xtb_finite_difference_metadata(&implicit, protocol);
        assert_eq!(implicit_report.status(), ValidationStatus::NotComparable);
        assert!(
            implicit_report
                .checks()
                .iter()
                .any(|check| check.requirement()
                    == XtbFiniteDifferenceMetadataRequirement::SccAccuracyExplicit
                    && check.status() == ValidationStatus::NotComparable)
        );

        let wrong_method = XtbFiniteDifferenceRunMetadata::new(
            Some(protocol.scheme()),
            Some(protocol.displacement_bohr()),
            Some(protocol.scc_accuracy()),
            Some(true),
            Some(BackendKind::Xtb),
            Some(protocol.backend_version().to_owned()),
            Some("tblite-GFN2-xTB".to_owned()),
        );
        let wrong_method_report = assess_xtb_finite_difference_metadata(&wrong_method, protocol);
        assert_eq!(
            wrong_method_report.status(),
            ValidationStatus::NotComparable
        );
        assert!(
            wrong_method_report
                .checks()
                .iter()
                .any(|check| check.requirement()
                    == XtbFiniteDifferenceMetadataRequirement::MethodName
                    && check.status() == ValidationStatus::NotComparable)
        );
    }

    #[test]
    fn xtb_finite_difference_matches_quadratic_model_gradient_under_exact_protocol() {
        let protocol = XTB_FINITE_DIFFERENCE_PROTOCOL;
        let positions = [[0.2, 0.0, 0.0]];
        let plan = build_central_difference_plan(&positions, protocol.displacement_bohr()).unwrap();
        let energies: Vec<f64> = (0..plan.evaluation_count())
            .map(|index| {
                let evaluation_positions = plan.evaluation_positions_angstrom(index).unwrap();
                let x_bohr = evaluation_positions[0][0] / BOHR_ANGSTROMS;
                0.5 * x_bohr * x_bohr + 1.25
            })
            .collect();
        let x0_bohr = positions[0][0] / BOHR_ANGSTROMS;
        let report = compare_xtb_analytic_gradient_with_central_difference(
            &[[x0_bohr, 0.0, 0.0]],
            &plan,
            &energies,
            &compliant_xtb_fd_metadata(),
            protocol,
        );
        assert_eq!(
            report.status(),
            ValidationStatus::Pass,
            "deterministic quadratic model must agree under the exact xTB protocol: {:?}",
            report.reasons()
        );
        assert_eq!(report.component_comparisons().len(), 3);
    }

    #[test]
    fn xtb_numeric_comparison_is_blocked_when_backend_identity_is_wrong() {
        let protocol = XTB_FINITE_DIFFERENCE_PROTOCOL;
        let plan = build_central_difference_plan(&[[0.0, 0.0, 0.0]], protocol.displacement_bohr())
            .unwrap();
        let energies = vec![0.0; plan.evaluation_count()];
        let wrong_version = XtbFiniteDifferenceRunMetadata::new(
            Some(protocol.scheme()),
            Some(protocol.displacement_bohr()),
            Some(protocol.scc_accuracy()),
            Some(true),
            Some(BackendKind::Xtb),
            Some("6.7.1".to_owned()),
            Some(protocol.method_name().to_owned()),
        );
        let report = compare_xtb_analytic_gradient_with_central_difference(
            &[[0.0, 0.0, 0.0]],
            &plan,
            &energies,
            &wrong_version,
            protocol,
        );
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert!(report.component_comparisons().is_empty());
        assert!(
            report
                .metadata_report()
                .checks()
                .iter()
                .any(|check| check.requirement()
                    == XtbFiniteDifferenceMetadataRequirement::BackendVersion
                    && check.status() == ValidationStatus::NotComparable)
        );
    }

    #[test]
    fn high_level_report_propagates_scope_and_reference_limitations() {
        let request = request_for_reference_case(ReferenceCaseId::H2);
        let output = successful_output(request.atoms().len(), -1.0);
        let provenance = complete_provenance();
        let reference =
            synthetic_energy_reference(ReferenceCaseId::H2, -1.0, complete_provenance());
        let report =
            validate_single_point_against_reference_case(SinglePointReferenceValidationInput::new(
                &request,
                &output,
                &provenance,
                reference_case(ReferenceCaseId::H2),
                ObservedGeometryKind::ReferenceInputConstruction,
                Some(&reference),
            ));
        assert_eq!(report.status(), ValidationStatus::Pass);
        assert!(
            report
                .scope()
                .contains("not broad scientific accuracy certification")
        );
        assert!(
            report
                .limitations()
                .iter()
                .any(|limitation| limitation == SYNTHETIC_REFERENCE_LIMITATION)
        );
        assert_eq!(
            report.energy_regression().unwrap().status(),
            ValidationStatus::Pass
        );
    }

    #[test]
    fn high_level_report_marks_nonconverged_output_as_failure() {
        let request = request_for_reference_case(ReferenceCaseId::H2);
        let mut output = successful_output(request.atoms().len(), -1.0);
        output = SinglePointOutput::new(
            output.energy_hartree(),
            output.gradient_hartree_per_bohr().to_vec(),
            None,
            false,
            Some(TEST_BACKEND_VERSION.to_owned()),
            TEST_METHOD_NAME,
            Some(TEST_METHOD_VERSION.to_owned()),
            Vec::new(),
        );
        let provenance = complete_provenance();
        let report =
            validate_single_point_against_reference_case(SinglePointReferenceValidationInput::new(
                &request,
                &output,
                &provenance,
                reference_case(ReferenceCaseId::H2),
                ObservedGeometryKind::ReferenceInputConstruction,
                None,
            ));
        assert_eq!(report.status(), ValidationStatus::Fail);
        assert_eq!(report.output_validation().status(), ValidationStatus::Fail);
    }

    #[test]
    fn compatible_case_validation_omits_nonmatching_cases() {
        let request = request_for_reference_case(ReferenceCaseId::H2);
        let output = successful_output(request.atoms().len(), -1.0);
        let provenance = complete_provenance();
        let reports = validate_single_point_against_compatible_cases(
            &request,
            &output,
            &provenance,
            ObservedGeometryKind::ReferenceInputConstruction,
            &[],
        );
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].case_id(), ReferenceCaseId::H2);
        assert!(reports[0].energy_regression().is_none());
    }

    #[test]
    fn compatible_case_report_without_energy_reference_is_explicit_about_not_performed_regression()
    {
        // Focused honesty regression test: this module ships no vetted energy
        // values, so the common case is an absent energy reference. The report
        // must represent that absence truthfully: no fabricated regression
        // outcome, no fabricated reference energy, an explicit disclosure in
        // the limitations, and an aggregate status that reflects only the
        // screening checks actually performed.
        let request = request_for_reference_case(ReferenceCaseId::H2);
        let output = successful_output(request.atoms().len(), -1.0);
        let provenance = complete_provenance();
        let reports = validate_single_point_against_compatible_cases(
            &request,
            &output,
            &provenance,
            ObservedGeometryKind::ReferenceInputConstruction,
            &[],
        );
        assert_eq!(reports.len(), 1);
        let report = &reports[0];

        // The optional regression check is structurally absent rather than
        // passed, failed or invented.
        assert!(report.energy_regression().is_none());
        // The absence is explicitly disclosed, never silent.
        assert!(
            report
                .limitations()
                .iter()
                .any(|limitation| limitation.contains("energy regression was not performed"))
        );
        // Every performed check passed here, so the aggregate status is a
        // screening pass over those checks only. It is not an energy-regression
        // result and must be read together with the disclosure above.
        assert_eq!(report.status(), ValidationStatus::Pass);
        assert_eq!(
            report.input_compatibility().status(),
            ValidationStatus::Pass
        );
        assert_eq!(report.output_validation().status(), ValidationStatus::Pass);
        assert_eq!(
            report.geometry_validation().status(),
            ValidationStatus::Pass
        );
    }

    #[test]
    fn compatible_case_report_with_reference_contrasts_absent_reference_honesty() {
        // Contrast case for the absence regression test: when a vetted
        // reference IS supplied, the regression report exists and carries real
        // numbers, confirming that `None` in the no-reference case means
        // "not performed" rather than being a hidden default outcome.
        let request = request_for_reference_case(ReferenceCaseId::H2);
        let output = successful_output(request.atoms().len(), -1.0);
        let provenance = complete_provenance();
        let reference =
            synthetic_energy_reference(ReferenceCaseId::H2, -1.0, complete_provenance());
        let reports = validate_single_point_against_compatible_cases(
            &request,
            &output,
            &provenance,
            ObservedGeometryKind::ReferenceInputConstruction,
            std::slice::from_ref(&reference),
        );
        assert_eq!(reports.len(), 1);
        let energy = reports[0]
            .energy_regression()
            .expect("a supplied vetted reference must produce a regression report");
        assert_eq!(energy.status(), ValidationStatus::Pass);
        assert_eq!(energy.reference_energy_hartree(), Some(-1.0));
        assert!(
            !reports[0]
                .limitations()
                .iter()
                .any(|limitation| limitation.contains("energy regression was not performed"))
        );
    }

    #[test]
    fn input_compatibility_atom_count_mismatch_is_not_comparable() {
        let case = reference_case(ReferenceCaseId::H2);
        let positions = case.coordinates_angstrom();
        // One hydrogen atom instead of two: charge and multiplicity happen to
        // match the H2 singlet input, but the atom count contradicts the case.
        let request = custom_request(&["H"], &[positions[0]], 0, 1);
        let report = assess_reference_input_compatibility(&request, case);
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert!(!report.atom_count_match());
        // Sequence checks fail closed when the count differs: a sequence of a
        // different length can never be exactly equal to the reference sequence.
        assert!(!report.element_sequence_match());
        assert!(!report.atomic_number_sequence_match());
        assert!(report.charge_match());
        assert!(report.multiplicity_match());
        assert!(report.solvation_environment_match());
        assert!(report.finite_positions());
        assert!(
            report
                .reasons()
                .iter()
                .any(|reason| reason.contains("request has 1 atoms but reference case H2 has 2"))
        );
    }

    #[test]
    fn input_compatibility_multiplicity_mismatch_is_not_comparable() {
        let case = reference_case(ReferenceCaseId::H2);
        let request = custom_request(&["H", "H"], &case.coordinates_angstrom(), 0, 3);
        let report = assess_reference_input_compatibility(&request, case);
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert!(report.atom_count_match());
        assert!(report.element_sequence_match());
        assert!(report.atomic_number_sequence_match());
        assert!(report.charge_match());
        assert!(!report.multiplicity_match());
        assert!(report.solvation_environment_match());
        assert!(report.finite_positions());
        assert!(report.reasons().iter().any(|reason| {
            reason.contains("multiplicity 3 does not match reference multiplicity 1")
        }));
        // No reference case has this exact chemical identity at multiplicity 3,
        // so the compatible-case lookup must be empty rather than approximated.
        assert!(input_compatible_reference_case_ids(&request).is_empty());
    }

    #[test]
    fn input_compatibility_reports_all_fields_true_for_verbatim_reference_construction() {
        for case in reference_cases() {
            let request = request_for_reference_case(case.id());
            let report = assess_reference_input_compatibility(&request, case);
            assert_eq!(
                report.status(),
                ValidationStatus::Pass,
                "case {} must be compatible with its own verbatim construction",
                case.formula()
            );
            assert!(report.atom_count_match());
            assert!(report.element_sequence_match());
            assert!(report.atomic_number_sequence_match());
            assert!(report.charge_match());
            assert!(report.multiplicity_match());
            assert!(report.solvation_environment_match());
            assert!(report.finite_positions());
            assert!(report.reasons().is_empty());
        }
    }

    #[test]
    fn implicit_solvation_is_not_comparable_with_gas_phase_reference_cases() {
        let case = reference_case(ReferenceCaseId::H2);
        let gas = request_for_reference_case(case.id());
        let environment =
            SolvationEnvironment::implicit(ImplicitSolvationModel::Alpb, CanonicalSolvent::Water);
        let solvated = SinglePointRequest::new_with_solvation(
            gas.atoms().to_vec(),
            gas.total_charge_e(),
            gas.multiplicity(),
            environment,
        );

        let report = assess_reference_input_compatibility(&solvated, case);
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert!(report.atom_count_match());
        assert!(report.element_sequence_match());
        assert!(report.atomic_number_sequence_match());
        assert!(report.charge_match());
        assert!(report.multiplicity_match());
        assert!(!report.solvation_environment_match());
        assert!(report.finite_positions());
        assert!(report.reasons().iter().any(|reason| {
            reason.contains("alpb implicit solvation in canonical solvent `water`")
                && reason.contains("reference cases are gas-phase")
        }));
        assert!(input_compatible_reference_case_ids(&solvated).is_empty());

        let displaced = request_with_positions(&solvated, &case.coordinates_angstrom()).unwrap();
        assert_eq!(displaced.solvation_environment(), environment);
    }

    #[test]
    fn incompatible_input_geometry_report_still_states_true_type_relationship() {
        // Chemical input incompatibility makes the comparison not comparable,
        // but the geometry-type relationship is a type-level property that must
        // be reported accurately rather than left at a placeholder default.
        let case = reference_case(ReferenceCaseId::H2);
        let positions = case.coordinates_angstrom();
        let atoms = vec![
            backend_atom(1, "H", positions[0]),
            BackendGeometryAtom::new(
                AtomId::new(2).expect("positive test atom ids are valid"),
                8,
                "H",
                Position::new(positions[1][0], positions[1][1], positions[1][2])
                    .expect("test positions are finite"),
            ),
        ];
        let request = SinglePointRequest::new(atoms, 0, 1);
        let compatible_types = validate_request_geometry_against_reference(
            &request,
            case,
            ObservedGeometryKind::ReferenceInputConstruction,
        );
        assert_eq!(compatible_types.status(), ValidationStatus::NotComparable);
        assert_eq!(
            compatible_types.kind_compatibility(),
            GeometryKindCompatibility::Compatible,
            "re/reference-input-construction is a compatible type pair even when the input is not"
        );
        let incompatible_types = validate_request_geometry_against_reference(
            &request,
            case,
            ObservedGeometryKind::VibrationallyAveragedR0,
        );
        assert_eq!(
            incompatible_types.kind_compatibility(),
            GeometryKindCompatibility::Incompatible,
            "re/r0 type incompatibility must be reported even when the input is not comparable"
        );
    }

    #[test]
    fn isolated_atom_geometry_screening_is_explicitly_not_applicable() {
        let request = request_for_reference_case(ReferenceCaseId::H);
        let output = successful_output(request.atoms().len(), -0.5);
        let provenance = complete_provenance();
        let reports = validate_single_point_against_compatible_cases(
            &request,
            &output,
            &provenance,
            ObservedGeometryKind::IsolatedAtomPoint,
            &[],
        );
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].case_id(), ReferenceCaseId::H);
        assert_eq!(
            reports[0].geometry_validation().kind_compatibility(),
            GeometryKindCompatibility::NotApplicableNoInternalGeometry
        );
        assert_eq!(
            reports[0].geometry_validation().status(),
            ValidationStatus::Warning,
            "an isolated atom has no internal geometry to pass or fail; the outcome is a qualified warning"
        );
        assert!(reports[0].geometry_validation().group_results().is_empty());
    }

    #[test]
    fn geometry_validation_with_wrong_atom_count_is_not_comparable() {
        let case = reference_case(ReferenceCaseId::H2);
        let positions = [[0.0, 0.0, 0.0]];
        let report = validate_geometry_against_reference(
            case,
            &positions,
            ObservedGeometryKind::ReferenceInputConstruction,
        );
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert!(report.group_results().is_empty());
        assert!(report.reasons().iter().any(|reason| {
            reason.contains("candidate geometry has 1 atoms but reference case H2 has 2")
        }));
    }

    #[test]
    fn central_difference_plan_rejects_empty_invalid_and_nonfinite_inputs() {
        assert!(matches!(
            build_central_difference_plan(&[], 0.001),
            Err(FiniteDifferencePlanError::EmptyGeometry)
        ));
        for bad in [0.0, -0.001, f64::NAN, f64::INFINITY] {
            assert!(
                matches!(
                    build_central_difference_plan(&[[0.0, 0.0, 0.0]], bad),
                    Err(FiniteDifferencePlanError::InvalidDisplacement { .. })
                ),
                "displacement {bad} must be rejected"
            );
        }
        assert!(matches!(
            build_central_difference_plan(&[[f64::NAN, 0.0, 0.0]], 0.001),
            Err(FiniteDifferencePlanError::NonFiniteCoordinate {
                atom_index: 0,
                component_index: 0
            })
        ));
        // 1.5e308 + 1e308 bohr in angstroms overflows the finite f64 range.
        assert!(matches!(
            build_central_difference_plan(&[[1.5e308, 0.0, 0.0]], 1.0e308),
            Err(FiniteDifferencePlanError::NonFiniteDisplacedCoordinate {
                atom_index: 0,
                component_index: 0
            })
        ));
    }

    #[test]
    fn central_difference_plan_validity_is_a_structural_contract_only() {
        // Multiplying by the sub-unity Bohr-to-angstrom factor can never overflow,
        // so even the largest finite displacement is accepted for positions near
        // the origin. Plan validity is a finiteness/positivity contract only;
        // conformity with the owner-approved displacement value is assessed
        // separately through the finite-difference metadata checks.
        assert!(
            build_central_difference_plan(&[[0.0, 0.0, 0.0]], f64::MAX).is_ok(),
            "a finite positive displacement is structurally valid even when physically absurd"
        );
    }

    #[test]
    fn central_difference_plan_index_helpers_return_none_out_of_range() {
        let plan = build_central_difference_plan(&[[0.0, 0.0, 0.0]], 0.001).unwrap();
        assert_eq!(plan.pair_indices(1, 0), None);
        assert_eq!(plan.pair_indices(0, 3), None);
        assert_eq!(plan.pair_indices(0, 2), Some((4, 5)));
        assert!(plan.evaluation_positions_angstrom(6).is_none());
        assert!(plan.evaluation_positions_angstrom(5).is_some());
    }

    #[test]
    fn central_difference_plan_for_request_covers_every_atom_component_pair() {
        let request = request_for_reference_case(ReferenceCaseId::H2O);
        let plan = central_difference_plan_for_request(&request, 0.001).unwrap();
        assert_eq!(plan.atom_count(), 3);
        assert_eq!(plan.evaluation_count(), 18);
        for atom_index in 0..3 {
            for component_index in 0..3 {
                let (positive, negative) = plan
                    .pair_indices(atom_index, component_index)
                    .expect("in-range indices must resolve");
                assert_eq!(
                    plan.evaluations()[positive].direction(),
                    FiniteDifferenceDirection::Positive
                );
                assert_eq!(
                    plan.evaluations()[negative].direction(),
                    FiniteDifferenceDirection::Negative
                );
            }
        }
    }

    #[test]
    fn energy_regression_geometry_tolerances_validate_finite_nonnegative() {
        assert!(EnergyRegressionGeometryTolerances::new(0.0, 0.0).is_ok());
        assert!(matches!(
            EnergyRegressionGeometryTolerances::new(-1.0e-9, 0.0),
            Err(EnergyRegressionReferenceError::InvalidGeometryTolerance { .. })
        ));
        assert!(matches!(
            EnergyRegressionGeometryTolerances::new(0.0, -1.0e-9),
            Err(EnergyRegressionReferenceError::InvalidGeometryTolerance { .. })
        ));
        assert!(matches!(
            EnergyRegressionGeometryTolerances::new(f64::NAN, 0.0),
            Err(EnergyRegressionReferenceError::InvalidGeometryTolerance { .. })
        ));
        assert!(matches!(
            EnergyRegressionGeometryTolerances::new(0.0, f64::INFINITY),
            Err(EnergyRegressionReferenceError::InvalidGeometryTolerance { .. })
        ));
    }

    #[test]
    fn energy_reference_constructor_rejects_empty_limitation_strings() {
        let tolerances = EnergyRegressionGeometryTolerances::new(0.03, 3.0).unwrap();
        assert!(matches!(
            EnergyRegressionReference::new(
                ReferenceCaseId::H2,
                -1.0,
                1.0e-8,
                tolerances,
                complete_provenance(),
                "synthetic",
                vec!["   ".to_owned()],
            ),
            Err(EnergyRegressionReferenceError::EmptyLimitation)
        ));
        // A genuine non-empty limitation is accepted, and a zero tolerance is
        // structurally valid (it demands bit-level reproduction, which is a
        // legitimate strict regression requirement).
        assert!(
            EnergyRegressionReference::new(
                ReferenceCaseId::H2,
                -1.0,
                0.0,
                tolerances,
                complete_provenance(),
                "synthetic",
                vec![SYNTHETIC_REFERENCE_LIMITATION.to_owned()],
            )
            .is_ok()
        );
    }

    #[test]
    fn energy_regression_with_reference_for_another_case_is_not_comparable() {
        let request = request_for_reference_case(ReferenceCaseId::H2);
        let output = successful_output(request.atoms().len(), -1.0);
        let provenance = complete_provenance();
        let reference =
            synthetic_energy_reference(ReferenceCaseId::H2O, -1.0, complete_provenance());
        let report = validate_energy_regression(
            reference_case(ReferenceCaseId::H2),
            &request,
            &output,
            &provenance,
            Some(&reference),
        );
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        assert_eq!(report.reference_case_id(), Some(ReferenceCaseId::H2O));
        assert_eq!(report.signed_difference_hartree(), None);
        assert_eq!(report.within_tolerance(), None);
        assert!(
            report
                .reasons()
                .iter()
                .any(|reason| reason.contains("energy reference belongs to"))
        );
    }

    #[test]
    fn fully_compliant_finite_difference_metadata_passes_every_check() {
        let report = assess_finite_difference_metadata(
            &compliant_fd_metadata(),
            PYSCF_FINITE_DIFFERENCE_PROTOCOL,
        );
        assert_eq!(report.status(), ValidationStatus::Pass);
        assert_eq!(report.checks().len(), 5);
        assert!(
            report
                .checks()
                .iter()
                .all(|check| check.status() == ValidationStatus::Pass)
        );
        assert!(report.reasons().is_empty());
    }

    #[test]
    fn finite_difference_metadata_wrong_displacement_or_grid_is_not_comparable() {
        let protocol = PYSCF_FINITE_DIFFERENCE_PROTOCOL;
        // A displacement differing even in the last bit is a different protocol.
        let wrong_displacement = FiniteDifferenceRunMetadata::new(
            Some(protocol.scheme()),
            Some(protocol.displacement_bohr() * (1.0 + f64::EPSILON)),
            Some(protocol.scf_conv_tol_upper_bound()),
            Some(protocol.dft_grid_level_minimum()),
            Some(protocol.dft_grid_pruning_policy()),
        );
        let report = assess_finite_difference_metadata(&wrong_displacement, protocol);
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        // The discovery-time PySCF default grid level 3 must fail the
        // owner-approved protocol minimum of 5 even when every other
        // requirement is satisfied.
        let low_grid = FiniteDifferenceRunMetadata::new(
            Some(protocol.scheme()),
            Some(protocol.displacement_bohr()),
            Some(protocol.scf_conv_tol_upper_bound()),
            Some(3),
            Some(protocol.dft_grid_pruning_policy()),
        );
        let report = assess_finite_difference_metadata(&low_grid, protocol);
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        let unmet: Vec<FiniteDifferenceMetadataRequirement> = report
            .checks()
            .iter()
            .filter(|check| check.status() != ValidationStatus::Pass)
            .map(|check| check.requirement())
            .collect();
        assert_eq!(
            unmet,
            vec![FiniteDifferenceMetadataRequirement::DftGridLevel]
        );
        // A pruned grid cannot even be represented in the protocol metadata
        // type (its only pruning variant is the required no-pruning policy), so
        // pruning metadata can only be present-and-correct or absent; absent
        // metadata fails the pruning requirement closed.
        let missing_pruning = FiniteDifferenceRunMetadata::new(
            Some(protocol.scheme()),
            Some(protocol.displacement_bohr()),
            Some(protocol.scf_conv_tol_upper_bound()),
            Some(protocol.dft_grid_level_minimum()),
            None,
        );
        let report = assess_finite_difference_metadata(&missing_pruning, protocol);
        assert_eq!(report.status(), ValidationStatus::NotComparable);
        let unmet: Vec<FiniteDifferenceMetadataRequirement> = report
            .checks()
            .iter()
            .filter(|check| check.status() != ValidationStatus::Pass)
            .map(|check| check.requirement())
            .collect();
        assert_eq!(
            unmet,
            vec![FiniteDifferenceMetadataRequirement::DftGridPruning]
        );
    }

    #[test]
    fn gradient_comparison_rejects_shape_and_value_mismatches_before_screening() {
        let protocol = PYSCF_FINITE_DIFFERENCE_PROTOCOL;
        let plan = build_central_difference_plan(&[[0.0, 0.0, 0.0]], protocol.displacement_bohr())
            .unwrap();
        let energies = vec![0.0; plan.evaluation_count()];

        let wrong_rows = compare_analytic_gradient_with_central_difference(
            &[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            &plan,
            &energies,
            &compliant_fd_metadata(),
            protocol,
        );
        assert_eq!(wrong_rows.status(), ValidationStatus::NotComparable);
        assert!(wrong_rows.component_comparisons().is_empty());
        assert_eq!(wrong_rows.max_abs_difference_hartree_per_bohr(), None);

        let wrong_energy_count = compare_analytic_gradient_with_central_difference(
            &[[0.0, 0.0, 0.0]],
            &plan,
            &energies[..energies.len() - 1],
            &compliant_fd_metadata(),
            protocol,
        );
        assert_eq!(wrong_energy_count.status(), ValidationStatus::NotComparable);
        assert!(wrong_energy_count.component_comparisons().is_empty());

        let nonfinite_gradient = compare_analytic_gradient_with_central_difference(
            &[[f64::NAN, 0.0, 0.0]],
            &plan,
            &energies,
            &compliant_fd_metadata(),
            protocol,
        );
        assert_eq!(nonfinite_gradient.status(), ValidationStatus::NotComparable);
        assert!(nonfinite_gradient.component_comparisons().is_empty());

        let mut bad_energies = energies.clone();
        bad_energies[0] = f64::INFINITY;
        let nonfinite_energy = compare_analytic_gradient_with_central_difference(
            &[[0.0, 0.0, 0.0]],
            &plan,
            &bad_energies,
            &compliant_fd_metadata(),
            protocol,
        );
        assert_eq!(nonfinite_energy.status(), ValidationStatus::NotComparable);
        assert!(nonfinite_energy.component_comparisons().is_empty());
    }

    #[test]
    fn screening_mode_ignores_missing_noncritical_provenance_but_not_mismatches() {
        // In screening mode a missing backend version is a warning, while an
        // exact mismatch is a definitive contradiction and stays not comparable.
        let incomplete = BackendRunProvenance::for_kind(BackendKind::Pyscf)
            .with_method_name(TEST_METHOD_NAME)
            .with_method_version(TEST_METHOD_VERSION)
            .with_basis_name(TEST_BASIS_NAME)
            .with_numerical_settings(numerical_settings(), true);
        let reference = complete_provenance();
        let screening = assess_provenance_compatibility(
            &incomplete,
            &reference,
            ProvenanceCompatibilityMode::Screening,
        );
        assert_eq!(screening.status(), ValidationStatus::Warning);

        let mismatched = complete_provenance().with_backend_version("other-version");
        let contradiction = assess_provenance_compatibility(
            &mismatched,
            &reference,
            ProvenanceCompatibilityMode::Screening,
        );
        assert_eq!(contradiction.status(), ValidationStatus::NotComparable);
    }
}
