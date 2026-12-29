//! Environment-gated real-backend validation reporting harness.
//!
//! This binary runs the owner-approved reference cases through a real quantum
//! backend installation and reports the structured screening results produced
//! by `backend::validation`. It is deliberately honest about what it is:
//!
//! * It is **not** scientific validation. Backend discovery, probe success,
//!   single-point success, and any screening `pass` are execution/screening
//!   evidence only, never broad accuracy certification.
//! * It performs **no** energy regression: no vetted same-code, same-method,
//!   same-version, same-settings energy references are supplied, so the
//!   energy-regression section is always explicitly `not-performed`.
//! * When a central single point is usable, it executes the central-difference
//!   displaced single points required by the finite-difference protocol metadata
//!   and records every planned outcome row. PySCF numerical screening is
//!   conditional on exact protocol-metadata compliance. xTB numerical screening
//!   is conditional on the separate owner-approved exact protocol: central
//!   differences, displacement exactly 0.001 bohr, pinned native xtb 6.8.0,
//!   GFN2-xTB, and explicit `--acc 0.01` for central and displaced points.
//! * It never falls back to the other backend family. Discovery/probe failure
//!   is reported with the exact [`BackendError`] classification and no cases
//!   are run.
//! * Reference-case execution is explicitly gas-phase-only. Serialized request
//!   artifacts carry the authoritative `solvation_environment` discriminator
//!   (`gas_phase` for every request this harness constructs); implicit-solvent
//!   inputs are a different scientific model, are non-comparable with these
//!   references, and are not implemented as validation cases here.
//!
//! The harness refuses to touch any backend unless the environment variable
//! `INTERACTIVE_QC_RUN_REAL_BACKEND_VALIDATION` is exactly `1`. When the gate is not
//! enabled it still emits a structured JSON report explaining that the gate is
//! disabled, and exits 0 without any discovery, probe, or subprocess work.
//!
//! Usage: `validation_harness --backend pyscf|xtb [--case all|<formula>] [--output PATH]`
//!
//! Exit codes: 0 whenever a report was generated (including gate-disabled and
//! backend-unavailable reports), 1 for report serialization/write/infrastructure
//! failure, 2 for command-line misuse.

use std::collections::BTreeMap;
use std::env;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use serde::Serialize;

use interactive_qc::backend::pyscf::{PyscfBackend, PyscfDftGridPruning, PyscfNumericalSettings};
use interactive_qc::backend::reference_cases::{
    FINITE_DIFFERENCE_SCF_CONV_TOL_UPPER_BOUND, FiniteDifferenceScheme, GeometryReferenceKind,
    ObservableKind, PYSCF_FD_DFT_GRID_LEVEL_MINIMUM, PYSCF_FINITE_DIFFERENCE_PROTOCOL,
    PyscfDftGridPruningPolicy, ReferenceCase, ReferenceCaseId, ReferenceValueStatus,
    reference_case, reference_cases,
};
use interactive_qc::backend::validation::{
    BackendOutputValidationReport, BackendRunProvenance, CentralDifferenceExecutionReport,
    CentralDifferencePlan, ENERGY_ACCURACY_LIMITATION, ENERGY_REGRESSION_SCOPE_NOTE,
    FiniteDifferenceDirection, FiniteDifferenceEvaluationOutcome, FiniteDifferenceEvaluationPoint,
    FiniteDifferenceEvaluationStatus, FiniteDifferenceExecutionCompletion,
    FiniteDifferenceGradientScreeningReport, FiniteDifferenceMetadataReport,
    FiniteDifferenceMetadataRequirement, FiniteDifferenceRunMetadata, GRADIENT_ACCURACY_LIMITATION,
    GRADIENT_SCREENING_SCOPE_NOTE, GeometryKindCompatibility, ObservedGeometryKind,
    ProvenanceFieldValue, VALIDATION_SCOPE_NOTE, ValidationStatus, XTB_FINITE_DIFFERENCE_PROTOCOL,
    XTB_FINITE_DIFFERENCE_SCC_ACCURACY, XtbFiniteDifferenceGradientScreeningReport,
    XtbFiniteDifferenceMetadataReport, XtbFiniteDifferenceMetadataRequirement,
    XtbFiniteDifferenceRunMetadata, assess_finite_difference_metadata,
    assess_xtb_finite_difference_metadata, central_difference_plan_for_request,
    compare_analytic_gradient_with_central_difference,
    compare_xtb_analytic_gradient_with_central_difference, execute_central_difference_plan,
    validate_backend_output_usability, validate_request_geometry_against_reference,
    validate_single_point_against_compatible_cases,
};
use interactive_qc::backend::xtb::{
    XTB_DEFAULT_ELECTRONIC_TEMPERATURE_KELVIN, XtbBackend, XtbConfig, XtbNumericalSettings,
};
use interactive_qc::backend::{
    BackendDescriptor, BackendError, BackendGeometryAtom, BackendKind, QuantumBackend,
    SinglePointOutput, SinglePointRequest,
};
use interactive_qc::data::element_by_symbol;
use interactive_qc::domain::{AtomId, Position, SolvationEnvironment};
use interactive_qc::i18n::{tr, tr_args};
use interactive_qc::persistence::write_text_atomic;
use interactive_qc::simulation::BOHR_ANGSTROMS;

/// Exact environment gate for real-backend execution. The value must be
/// exactly `1`; any other value or absence leaves the gate disabled.
const GATE_ENV_VAR: &str = "INTERACTIVE_QC_RUN_REAL_BACKEND_VALIDATION";

/// Machine-readable report schema version of this harness itself.
///
/// The integer is incremented for report-contract additions rather than relying
/// on consumers to discover changed shapes. Version 2 adds finite-difference
/// execution outcome rows, exact execution numerics, per-case protocol evidence,
/// backend-specific xTB protocol metadata, and aggregate execution counts.
/// Version 2 was still under development when the xTB metadata surface was
/// added, so these fields are part of the schema-v2 contract rather than a
/// separately released schema. Version 3 adds the explicit authoritative
/// `solvation_environment` discriminator to serialized request artifacts; every
/// request constructed by this harness serializes it as `gas_phase`. Version 3
/// also exposes the aggregate cancelled-row count for finite-difference
/// execution reports so cancellation bookkeeping does not have to be inferred
/// by scanning individual rows.
const HARNESS_SCHEMA_VERSION: u32 = 3;

const EXIT_REPORT_OK: u8 = 0;
const EXIT_INFRASTRUCTURE_FAILURE: u8 = 1;
const EXIT_USAGE: u8 = 2;

/// Operator-facing help text. Command flags, backend/case identifiers, the
/// environment variable, units/settings tokens and exit-status values are
/// untranslated data arguments; only the explanatory operator prose is a
/// Fluent message.
fn usage_text() -> String {
    tr_args(
        "validation-harness-usage",
        &interactive_qc::i18n_args!(
            "tool-name" => "validation_harness",
            "usage-syntax" => "--backend pyscf|xtb [--case all|H2|H2O|CH4|NH3|CO2|H|C|N|O] [--output PATH]",
            "json-format" => "JSON",
            "output-syntax" => "--output PATH",
            "backend-syntax" => "--backend pyscf|xtb",
            "case-syntax" => "--case all|FORMULA",
            "case-formula-list" => "H2, H2O, CH4, NH3, CO2, H, C, N, O",
            "option-indent" => "  ",
            "formula-continuation-indent" => "                        ",
            "all-token" => "all",
            "path-metavar" => "PATH",
            "help-syntax" => "-h, --help",
            "gate-env-var" => GATE_ENV_VAR,
            "gate-required-value" => "1",
            "report-ok-status" => "0",
            "xtb-name" => "xTB",
            "xtb-acc-option" => "--acc 0.01",
        ),
    )
}

// ---------------------------------------------------------------------------
// Command-line parsing
// ---------------------------------------------------------------------------

/// Which reference cases to execute.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CaseSelection {
    /// Every case in [`ReferenceCaseId::ALL`] order.
    All,
    /// Exactly one case.
    One(ReferenceCaseId),
}

/// Validated command-line input.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Cli {
    backend: BackendKind,
    case: CaseSelection,
    output: Option<PathBuf>,
}

/// Outcome of parsing the command line.
#[derive(Clone, Debug, Eq, PartialEq)]
enum ParseResult {
    /// Valid input; run the harness.
    Run(Cli),
    /// `-h`/`--help` was supplied; print usage to stdout and exit 0.
    Help,
    /// Invalid input; print the message plus usage to stderr and exit 2.
    Error(String),
}

/// Parses one `--case` value: exact `all` or an exact reference-case formula.
fn parse_case_value(value: &str) -> Option<CaseSelection> {
    if value == "all" {
        return Some(CaseSelection::All);
    }
    ReferenceCaseId::ALL
        .iter()
        .find(|id| id.formula() == value)
        .map(|id| CaseSelection::One(*id))
}

/// Parses the harness command line without any normalization beyond the exact
/// documented forms. `--flag value` and `--flag=value` are both accepted;
/// anything else is a usage error.
fn parse_cli(args: &[String]) -> ParseResult {
    let mut backend: Option<BackendKind> = None;
    let mut case: Option<CaseSelection> = None;
    let mut output: Option<PathBuf> = None;

    let mut index = 0;
    while index < args.len() {
        let token = args[index].as_str();
        if token == "-h" || token == "--help" {
            return ParseResult::Help;
        }
        let (flag, inline_value) = match token.split_once('=') {
            Some((name, value)) if name.starts_with("--") => (name, Some(value.to_owned())),
            _ => (token, None),
        };
        if !flag.starts_with("--") {
            // A dash-prefixed token that is neither `-h` nor `--anything` is an
            // unknown option, not a positional operand; only tokens without a
            // dash prefix (and the bare `-` conventionally meaning stdin) are
            // positional arguments. Both are usage errors with exit code 2,
            // but the classification is reported honestly.
            if token.len() > 1 && token.starts_with('-') {
                return ParseResult::Error(tr_args(
                    "validation-harness-error-unknown-option",
                    &interactive_qc::i18n_args!(
                        "option" => token,
                        "backend-flag" => "--backend",
                        "case-flag" => "--case",
                        "output-flag" => "--output",
                    ),
                ));
            }
            return ParseResult::Error(tr_args(
                "validation-harness-error-unexpected-positional",
                &interactive_qc::i18n_args!(
                    "argument" => token,
                    "backend-flag" => "--backend",
                    "case-flag" => "--case",
                    "output-flag" => "--output",
                ),
            ));
        }

        // Consumes the flag value: either the inline `--flag=value` form or the
        // following argument. The flag name is static per match arm below.
        macro_rules! flag_value {
            ($name:literal) => {
                match inline_value {
                    Some(value) => value,
                    None => {
                        index += 1;
                        match args.get(index) {
                            Some(value) => value.clone(),
                            None => {
                                return ParseResult::Error(tr_args(
                                    "validation-harness-error-option-requires-value",
                                    &interactive_qc::i18n_args!("option" => $name),
                                ));
                            }
                        }
                    }
                }
            };
        }

        match flag {
            "--backend" => {
                if backend.is_some() {
                    return ParseResult::Error(tr_args(
                        "validation-harness-error-option-repeated",
                        &interactive_qc::i18n_args!("option" => "--backend"),
                    ));
                }
                let value = flag_value!("--backend");
                match BackendKind::parse(&value) {
                    Some(kind @ (BackendKind::Pyscf | BackendKind::Xtb)) => backend = Some(kind),
                    Some(BackendKind::Tblite) | None => {
                        return ParseResult::Error(tr_args(
                            "validation-harness-error-invalid-backend",
                            &interactive_qc::i18n_args!(
                                "value" => value.as_str(),
                                "pyscf-identifier" => "pyscf",
                                "xtb-identifier" => "xtb",
                            ),
                        ));
                    }
                }
            }
            "--case" => {
                if case.is_some() {
                    return ParseResult::Error(tr_args(
                        "validation-harness-error-option-repeated",
                        &interactive_qc::i18n_args!("option" => "--case"),
                    ));
                }
                let value = flag_value!("--case");
                match parse_case_value(&value) {
                    Some(selection) => case = Some(selection),
                    None => {
                        let formulas = ReferenceCaseId::ALL
                            .iter()
                            .map(|id| id.formula())
                            .collect::<Vec<_>>()
                            .join(", ");
                        return ParseResult::Error(tr_args(
                            "validation-harness-error-invalid-case",
                            &interactive_qc::i18n_args!(
                                "value" => value.as_str(),
                                "all-token" => "all",
                                "formulas" => formulas,
                            ),
                        ));
                    }
                }
            }
            "--output" => {
                if output.is_some() {
                    return ParseResult::Error(tr_args(
                        "validation-harness-error-option-repeated",
                        &interactive_qc::i18n_args!("option" => "--output"),
                    ));
                }
                let value = flag_value!("--output");
                if value.is_empty() {
                    return ParseResult::Error(tr_args(
                        "validation-harness-error-output-path-empty",
                        &interactive_qc::i18n_args!("output-flag" => "--output"),
                    ));
                }
                output = Some(PathBuf::from(value));
            }
            other => {
                return ParseResult::Error(tr_args(
                    "validation-harness-error-unknown-option",
                    &interactive_qc::i18n_args!(
                        "option" => other,
                        "backend-flag" => "--backend",
                        "case-flag" => "--case",
                        "output-flag" => "--output",
                    ),
                ));
            }
        }
        index += 1;
    }

    match backend {
        Some(backend) => ParseResult::Run(Cli {
            backend,
            case: case.unwrap_or(CaseSelection::All),
            output,
        }),
        None => ParseResult::Error(tr_args(
            "validation-harness-error-backend-required",
            &interactive_qc::i18n_args!("backend-flag" => "--backend"),
        )),
    }
}

// ---------------------------------------------------------------------------
// Environment gate
// ---------------------------------------------------------------------------

/// Observed state of the real-backend execution gate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GateObservation {
    /// The variable was set to exactly `1`; execution is permitted.
    ExactlyOne,
    /// The variable was absent.
    Absent,
    /// The variable was present but not exactly `1` (possibly not Unicode).
    PresentButNotExactlyOne,
}

impl GateObservation {
    const fn enabled(self) -> bool {
        matches!(self, Self::ExactlyOne)
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::ExactlyOne => "exactly-1",
            Self::Absent => "absent",
            Self::PresentButNotExactlyOne => "present-but-not-exactly-1",
        }
    }
}

/// Reads the gate environment variable. This is the only environment read in
/// the harness and it happens before any backend-related work.
fn observe_gate() -> GateObservation {
    match env::var(GATE_ENV_VAR) {
        Ok(value) if value == "1" => GateObservation::ExactlyOne,
        Ok(_) => GateObservation::PresentButNotExactlyOne,
        Err(env::VarError::NotPresent) => GateObservation::Absent,
        Err(env::VarError::NotUnicode(_)) => GateObservation::PresentButNotExactlyOne,
    }
}

// ---------------------------------------------------------------------------
// Report DTOs (serde). The validation report types do not implement Serialize,
// so these DTOs copy the information out through their documented accessors.
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct ToolDto {
    name: &'static str,
    crate_version: &'static str,
    purpose: &'static str,
}

#[derive(Serialize)]
struct GateDto {
    environment_variable: &'static str,
    required_value: &'static str,
    enabled: bool,
    observed_state: &'static str,
    effect: String,
}

#[derive(Serialize)]
struct BackendErrorDto {
    classification: &'static str,
    message: String,
}

#[derive(Serialize)]
struct BackendDescriptorDto {
    kind: &'static str,
    backend_version: Option<String>,
    method_name: String,
    method_version: Option<String>,
    executable: Option<String>,
}

#[derive(Serialize)]
struct BackendSectionDto {
    requested: &'static str,
    status: &'static str,
    note: &'static str,
    descriptor: Option<BackendDescriptorDto>,
    error: Option<BackendErrorDto>,
    validation_numerical_settings: Option<BTreeMap<String, String>>,
    validation_configuration_note: Option<String>,
}

#[derive(Serialize)]
struct RequestDto {
    atom_count: usize,
    atom_ids_in_order: Vec<u64>,
    elements_in_order: Vec<String>,
    positions_angstrom_in_order: Vec<[f64; 3]>,
    total_charge_e: i32,
    multiplicity: u32,
    /// Authoritative solvation input copied from the executed request. The
    /// domain serde representation is explicit and closed: gas phase is the
    /// exact JSON string `gas_phase`, never an omitted solvent field. Harness
    /// request construction fixes that value to gas phase rather than admitting
    /// solvated reference cases.
    solvation_environment: SolvationEnvironment,
    construction_note: &'static str,
}

#[derive(Serialize)]
struct CalculationOutputDto {
    energy_hartree: f64,
    gradient_rows_hartree_per_bohr: usize,
    gradient_hartree_per_bohr: Vec<[f64; 3]>,
    converged: bool,
    backend_version: Option<String>,
    method_name: String,
    method_version: Option<String>,
    diagnostics: Vec<String>,
}

#[derive(Serialize)]
struct CalculationDto {
    status: &'static str,
    wall_time_ms: Option<u128>,
    error: Option<BackendErrorDto>,
    request_construction_error: Option<String>,
    output: Option<CalculationOutputDto>,
}

#[derive(Serialize)]
struct UsabilityDto {
    status: &'static str,
    converged: bool,
    shape_and_finite_values_valid: bool,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

#[derive(Serialize)]
struct GeometryGroupDto {
    label: &'static str,
    kind: &'static str,
    unit: &'static str,
    reference_value: f64,
    reference_value_status: &'static str,
    screening_limit: f64,
    values: Option<Vec<f64>>,
    max_abs_deviation: Option<f64>,
    max_pairwise_spread: Option<f64>,
    within_screening_limit: Option<bool>,
    status: &'static str,
    extraction_error: Option<String>,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

#[derive(Serialize)]
struct GeometryDto {
    status: &'static str,
    case_id: &'static str,
    reference_kind: &'static str,
    reference_note: &'static str,
    reference_source_labels: Vec<&'static str>,
    observed_geometry_kind: &'static str,
    kind_compatibility: &'static str,
    groups: Vec<GeometryGroupDto>,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

#[derive(Serialize)]
struct ProvenanceValueDto {
    state: &'static str,
    value: Option<String>,
}

#[derive(Serialize)]
struct ConstructedProvenanceDto {
    backend_kind: Option<&'static str>,
    backend_version: ProvenanceValueDto,
    method_name: ProvenanceValueDto,
    basis_name: ProvenanceValueDto,
    method_version: ProvenanceValueDto,
    numerical_settings: BTreeMap<String, String>,
    numerical_settings_complete: bool,
    construction_note: String,
}

#[derive(Serialize)]
struct ObservedProvenanceValidationDto {
    status: &'static str,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

#[derive(Serialize)]
struct InputCompatibilityDto {
    status: &'static str,
    case_id: &'static str,
    atom_count_match: bool,
    element_sequence_match: bool,
    atomic_number_sequence_match: bool,
    charge_match: bool,
    multiplicity_match: bool,
    finite_positions: bool,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

#[derive(Serialize)]
struct AggregateDto {
    status: &'static str,
    case_id: &'static str,
    compatible_case_report_count: usize,
    input_compatibility: InputCompatibilityDto,
    output_validation_status: &'static str,
    observed_provenance_status: &'static str,
    geometry_validation_status: &'static str,
    energy_regression: &'static str,
    limitations: Vec<String>,
    scope: &'static str,
}

#[derive(Serialize)]
struct CaseReportDto {
    case_id: &'static str,
    case_name: &'static str,
    case_phase: &'static str,
    request: Option<RequestDto>,
    calculation: CalculationDto,
    usability: Option<UsabilityDto>,
    geometry: Option<GeometryDto>,
    provenance: Option<ConstructedProvenanceDto>,
    observed_provenance_validation: Option<ObservedProvenanceValidationDto>,
    aggregate: Option<AggregateDto>,
    finite_difference: Option<CaseFiniteDifferenceDto>,
}

#[derive(Serialize)]
struct EnergyRegressionSectionDto {
    status: &'static str,
    vetted_references_supplied: usize,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

#[derive(Debug, Serialize)]
struct FiniteDifferenceCheckDto {
    requirement: &'static str,
    expected: String,
    actual: Option<String>,
    status: &'static str,
    reason: String,
}

#[derive(Serialize)]
struct PyscfFiniteDifferenceMetadataDto {
    status: &'static str,
    checks: Vec<FiniteDifferenceCheckDto>,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
    note: String,
}

#[derive(Serialize)]
struct XtbFiniteDifferenceMetadataDto {
    status: &'static str,
    checks: Vec<FiniteDifferenceCheckDto>,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
    note: String,
}

#[derive(Serialize)]
struct XtbFiniteDifferenceRunMetadataDto {
    scheme: Option<&'static str>,
    displacement_bohr: Option<f64>,
    scc_accuracy: Option<f64>,
    scc_accuracy_explicit: Option<bool>,
    backend_kind: Option<&'static str>,
    backend_version: Option<String>,
    method_name: Option<String>,
}

#[derive(Serialize)]
struct FiniteDifferenceRunMetadataDto {
    scheme: Option<&'static str>,
    displacement_bohr: Option<f64>,
    scf_conv_tol_hartree: Option<f64>,
    dft_grid_level: Option<u32>,
    dft_grid_pruning_policy: Option<&'static str>,
}

#[derive(Serialize)]
struct FiniteDifferenceProtocolDto {
    scheme: &'static str,
    displacement_bohr: f64,
    displacement_angstrom: f64,
    input_coordinate_unit: &'static str,
    energy_unit: &'static str,
    derivative_unit: &'static str,
    evaluation_ordering: &'static str,
    backend_specific_protocol: &'static str,
    backend_specific_protocol_note: String,
}

#[derive(Serialize)]
struct FiniteDifferencePlanDto {
    atom_count: usize,
    evaluation_count: usize,
    execution_policy: &'static str,
}

#[derive(Serialize)]
struct FiniteDifferenceEvaluationOutputDto {
    energy_hartree: f64,
    gradient_hartree_per_bohr: Vec<[f64; 3]>,
    converged: bool,
    backend_version: Option<String>,
    method_name: String,
    method_version: Option<String>,
}

#[derive(Serialize)]
struct FiniteDifferenceEvaluationUsabilityDto {
    status: &'static str,
    converged: bool,
    shape_and_finite_values_valid: bool,
    reasons: Vec<String>,
}

#[derive(Serialize)]
struct FiniteDifferenceEvaluationRowDto {
    evaluation_index: usize,
    atom_index: usize,
    atom_id: u64,
    element_symbol: String,
    component_index: usize,
    component: &'static str,
    direction: &'static str,
    signed_displacement_bohr: f64,
    signed_displacement_angstrom: f64,
    positions_angstrom_in_order: Vec<[f64; 3]>,
    execution_state: &'static str,
    wall_time_ms: Option<u128>,
    energy_hartree: Option<f64>,
    output: Option<FiniteDifferenceEvaluationOutputDto>,
    output_usability: Option<FiniteDifferenceEvaluationUsabilityDto>,
    backend_error: Option<BackendErrorDto>,
    included_in_complete_energy_vector: bool,
    reasons: Vec<String>,
}

#[derive(Serialize)]
struct FiniteDifferenceComponentComparisonDto {
    atom_index: usize,
    component_index: usize,
    analytic_hartree_per_bohr: f64,
    finite_difference_hartree_per_bohr: f64,
    signed_difference_hartree_per_bohr: f64,
    abs_difference_hartree_per_bohr: f64,
    within_screening_limit: bool,
}

#[derive(Serialize)]
struct FiniteDifferenceScreeningDto {
    status: &'static str,
    screening_limit_hartree_per_bohr: f64,
    max_abs_difference_hartree_per_bohr: Option<f64>,
    component_comparisons: Vec<FiniteDifferenceComponentComparisonDto>,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

#[derive(Serialize)]
struct CaseFiniteDifferenceDto {
    validation_status: &'static str,
    execution_completion: &'static str,
    plan_matches_request: bool,
    termination_reason: Option<String>,
    planned_evaluation_count: usize,
    attempted_evaluation_count: usize,
    successful_evaluation_count: usize,
    backend_error_evaluation_count: usize,
    cancelled_evaluation_count: usize,
    unusable_output_evaluation_count: usize,
    input_construction_error_evaluation_count: usize,
    not_executed_evaluation_count: usize,
    protocol: FiniteDifferenceProtocolDto,
    plan: FiniteDifferencePlanDto,
    run_metadata: FiniteDifferenceRunMetadataDto,
    xtb_run_metadata: Option<XtbFiniteDifferenceRunMetadataDto>,
    numerical_settings: BTreeMap<String, String>,
    numerical_settings_complete: bool,
    pyscf_metadata_assessment: Option<PyscfFiniteDifferenceMetadataDto>,
    xtb_metadata_assessment: Option<XtbFiniteDifferenceMetadataDto>,
    evaluation_rows: Vec<FiniteDifferenceEvaluationRowDto>,
    screening: Option<FiniteDifferenceScreeningDto>,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
}

#[derive(Serialize)]
struct FiniteDifferenceCaseSummaryDto {
    case_id: &'static str,
    validation_status: &'static str,
    execution_completion: &'static str,
    planned_evaluations: usize,
    attempted_evaluations: usize,
    successful_evaluations: usize,
    screening_status: Option<&'static str>,
}

#[derive(Serialize)]
struct FiniteDifferenceSectionDto {
    status: &'static str,
    displaced_points_planned: usize,
    displaced_points_executed: usize,
    displaced_points_successful: usize,
    cases_with_finite_difference_evidence: usize,
    cases_with_complete_execution: usize,
    cases_with_numeric_screening: usize,
    case_outcomes: Vec<FiniteDifferenceCaseSummaryDto>,
    reasons: Vec<String>,
    limitations: Vec<String>,
    scope: &'static str,
    pyscf_metadata_assessment: Option<PyscfFiniteDifferenceMetadataDto>,
    xtb_metadata_assessment: Option<XtbFiniteDifferenceMetadataDto>,
}

#[derive(Serialize)]
struct HarnessReportDto {
    schema_version: u32,
    tool: ToolDto,
    scope: Vec<&'static str>,
    limitations: Vec<String>,
    gate: GateDto,
    backend: BackendSectionDto,
    cases_not_run_reason: Option<String>,
    cases: Vec<CaseReportDto>,
    energy_regression: EnergyRegressionSectionDto,
    finite_difference: FiniteDifferenceSectionDto,
}

// ---------------------------------------------------------------------------
// Pure conversion helpers
// ---------------------------------------------------------------------------

const fn status_str(status: ValidationStatus) -> &'static str {
    status.as_str()
}

fn backend_error_classification(error: &BackendError) -> &'static str {
    match error {
        BackendError::Unavailable(_) => "unavailable",
        BackendError::UnsupportedScene(_) => "unsupported-scene",
        BackendError::Process(_) => "process",
        BackendError::Timeout(_) => "timeout",
        BackendError::Cancelled => "cancelled",
        BackendError::NonConverged(_) => "non-converged",
        BackendError::InvalidOutput(_) => "invalid-output",
        BackendError::BackendFailed(_) => "backend-failed",
        BackendError::Adapter(_) => "adapter",
    }
}

fn backend_error_dto(error: &BackendError) -> BackendErrorDto {
    BackendErrorDto {
        classification: backend_error_classification(error),
        message: error.to_string(),
    }
}

const fn geometry_kind_compatibility_str(compatibility: GeometryKindCompatibility) -> &'static str {
    match compatibility {
        GeometryKindCompatibility::Compatible => "compatible",
        GeometryKindCompatibility::Qualified => "qualified",
        GeometryKindCompatibility::Incompatible => "incompatible",
        GeometryKindCompatibility::NotApplicableNoInternalGeometry => {
            "not-applicable-no-internal-geometry"
        }
    }
}

const fn observable_kind_str(kind: ObservableKind) -> &'static str {
    match kind {
        ObservableKind::BondLength => "bond-length",
        ObservableKind::BondAngle => "bond-angle",
    }
}

fn provenance_value_dto(value: &ProvenanceFieldValue) -> ProvenanceValueDto {
    match value {
        ProvenanceFieldValue::Unknown => ProvenanceValueDto {
            state: "unknown",
            value: None,
        },
        ProvenanceFieldValue::NotApplicable => ProvenanceValueDto {
            state: "not-applicable",
            value: None,
        },
        ProvenanceFieldValue::Value(text) => ProvenanceValueDto {
            state: "value",
            value: Some(text.clone()),
        },
    }
}

fn fd_requirement_str(requirement: FiniteDifferenceMetadataRequirement) -> &'static str {
    match requirement {
        FiniteDifferenceMetadataRequirement::Scheme => "scheme",
        FiniteDifferenceMetadataRequirement::Displacement => "displacement",
        FiniteDifferenceMetadataRequirement::ScfTolerance => "scf-tolerance",
        FiniteDifferenceMetadataRequirement::DftGridLevel => "dft-grid-level",
        FiniteDifferenceMetadataRequirement::DftGridPruning => "dft-grid-pruning",
    }
}

fn xtb_fd_requirement_str(requirement: XtbFiniteDifferenceMetadataRequirement) -> &'static str {
    match requirement {
        XtbFiniteDifferenceMetadataRequirement::Scheme => "scheme",
        XtbFiniteDifferenceMetadataRequirement::Displacement => "displacement",
        XtbFiniteDifferenceMetadataRequirement::SccAccuracy => "scc-accuracy",
        XtbFiniteDifferenceMetadataRequirement::SccAccuracyExplicit => "scc-accuracy-explicit",
        XtbFiniteDifferenceMetadataRequirement::BackendKind => "backend-kind",
        XtbFiniteDifferenceMetadataRequirement::BackendVersion => "backend-version",
        XtbFiniteDifferenceMetadataRequirement::MethodName => "method-name",
    }
}

fn geometry_reference_kind_str(kind: GeometryReferenceKind) -> &'static str {
    kind.as_str()
}

fn reference_value_status_str(status: ReferenceValueStatus) -> &'static str {
    status.as_str()
}

// ---------------------------------------------------------------------------
// Static report sections
// ---------------------------------------------------------------------------

fn tool_dto() -> ToolDto {
    ToolDto {
        name: "validation_harness",
        crate_version: env!("CARGO_PKG_VERSION"),
        purpose: "Environment-gated execution of real-backend single-point calculations for the owner-approved reference cases, reported through the structured validation/screening APIs; execution evidence and screening outcomes only, not scientific validation.",
    }
}

fn top_level_scope() -> Vec<&'static str> {
    vec![
        VALIDATION_SCOPE_NOTE,
        ENERGY_REGRESSION_SCOPE_NOTE,
        GRADIENT_SCREENING_SCOPE_NOTE,
    ]
}

fn top_level_limitations(backend: BackendKind) -> Vec<String> {
    vec![
        "A successful backend discovery, probe or single-point calculation is execution evidence only; it is not scientific validation of the backend, the method or any numerical result.".to_owned(),
        "A `pass` status in any screening section is a provisional screening outcome for the specified reference cases only, not a scientific accuracy certification and not a claim of transferability.".to_owned(),
        "Geometry screening here compares the reference-case input construction with itself; it validates input fidelity only and can never be evidence of correct backend geometry prediction.".to_owned(),
        "The owner-approved reference cases are explicit gas-phase inputs, and central and displaced harness requests preserve that exact environment; implicit-solvent inputs are a different scientific model and are non-comparable. No solvated validation cases are implemented.".to_owned(),
        "Energy regression was not performed: no vetted same-code same-method same-version same-settings references were supplied.".to_owned(),
        "Finite-difference execution rows are evidence that displaced calculations were attempted or explicitly not attempted; they are not force accuracy validation, and missing/nonconverged/malformed evidence prevents numerical comparison.".to_owned(),
        match backend {
            BackendKind::Pyscf => "PySCF finite-difference execution uses grid level 5, conv_tol 1e-9 hartree, grid_response=true and no DFT grid pruning through the adapter's validated finite-difference configuration; the structured settings map is exact for the adapter-exposed execution controls but remains incomplete because other PySCF, math-library and operating-system numerical details are not fully controlled or reported.".to_owned(),
            BackendKind::Xtb => "xTB finite-difference execution uses the owner-approved explicit --acc 0.01 protocol setting for central and displaced points, plus explicit --parallel 1 and --etemp 300 execution provenance. xtb documents --acc as controlling integral screening thresholds and SCC convergence criteria, with lower values tighter. A direct pinned native xtb 6.8.0 GFN2-xTB setup printout for this exact accuracy reports integral cutoff 25.0, integral neglect 0.0, SCF convergence 1.0e-8 Eh, and wavefunction convergence 2.0e-7 e; these are execution-provenance implications, not validated accuracy. The settings map remains incomplete because internal xTB, math-library and operating-system details are not fully controlled or reported.".to_owned(),
            BackendKind::Tblite => unreachable!("tblite is rejected by validation-harness CLI parsing"),
        },
    ]
}

fn gate_dto(observation: GateObservation) -> GateDto {
    let effect = if observation.enabled() {
        format!(
            "Gate enabled: {GATE_ENV_VAR} is exactly `1`, so real backend discovery, probe and calculation subprocess work was permitted for this run."
        )
    } else {
        format!(
            "Gate disabled: {GATE_ENV_VAR} is not exactly `1`, so no backend discovery, probe or calculation subprocess work was performed; this report explains the gate state only."
        )
    };
    GateDto {
        environment_variable: GATE_ENV_VAR,
        required_value: "1",
        enabled: observation.enabled(),
        observed_state: observation.as_str(),
        effect,
    }
}

fn energy_regression_section() -> EnergyRegressionSectionDto {
    EnergyRegressionSectionDto {
        status: "not-performed",
        vetted_references_supplied: 0,
        reasons: vec![
            "No vetted same-code, same-method, same-version, same-settings energy-regression references were supplied to this harness; an empty energy-reference slice is passed to validate_single_point_against_compatible_cases for every case.".to_owned(),
            "The static reference cases deliberately ship no raw total-energy accuracy references, and this harness does not invent, download or derive any.".to_owned(),
        ],
        limitations: vec![
            ENERGY_ACCURACY_LIMITATION.to_owned(),
            "Because no regression was performed, nothing in this report is evidence about total-energy correctness in either direction.".to_owned(),
        ],
        scope: ENERGY_REGRESSION_SCOPE_NOTE,
    }
}

fn pyscf_fd_metadata_dto(
    report: &FiniteDifferenceMetadataReport,
) -> PyscfFiniteDifferenceMetadataDto {
    PyscfFiniteDifferenceMetadataDto {
        status: status_str(report.status()),
        checks: report
            .checks()
            .iter()
            .map(|check| FiniteDifferenceCheckDto {
                requirement: fd_requirement_str(check.requirement()),
                expected: check.expected().to_owned(),
                actual: check.actual().map(str::to_owned),
                status: status_str(check.status()),
                reason: check.reason().to_owned(),
            })
            .collect(),
        reasons: report.reasons().to_vec(),
        limitations: report.limitations().to_vec(),
        scope: report.scope(),
        note: "Assessment of the exact finite-difference run metadata supplied with this report against the owner-approved PySCF protocol requirements; metadata compliance is necessary for comparability but is not scientific validation.".to_owned(),
    }
}

fn xtb_fd_metadata_dto(
    report: &XtbFiniteDifferenceMetadataReport,
) -> XtbFiniteDifferenceMetadataDto {
    XtbFiniteDifferenceMetadataDto {
        status: status_str(report.status()),
        checks: report
            .checks()
            .iter()
            .map(|check| FiniteDifferenceCheckDto {
                requirement: xtb_fd_requirement_str(check.requirement()),
                expected: check.expected().to_owned(),
                actual: check.actual().map(str::to_owned),
                status: status_str(check.status()),
                reason: check.reason().to_owned(),
            })
            .collect(),
        reasons: report.reasons().to_vec(),
        limitations: report.limitations().to_vec(),
        scope: report.scope(),
        note: "Assessment of the exact finite-difference run metadata supplied with this report against the owner-approved xTB protocol requirements (central scheme, exact displacement, pinned native xtb 6.8.0, GFN2-xTB, and explicit --acc exactly 0.01); metadata compliance is necessary for comparability but is not scientific validation.".to_owned(),
    }
}

/// Backend-specific exact finite-difference metadata captured by this harness.
///
/// PySCF and xTB have different owner-approved protocol surfaces. Keeping them
/// distinct prevents PySCF SCF/grid fields from being reinterpreted as xTB
/// evidence and prevents xTB SCC/backend identity fields from being invented
/// for PySCF.
#[derive(Clone, Debug)]
enum ValidationFiniteDifferenceMetadata {
    Pyscf(FiniteDifferenceRunMetadata),
    Xtb(XtbFiniteDifferenceRunMetadata),
}

impl ValidationFiniteDifferenceMetadata {
    fn pyscf(&self) -> Option<&FiniteDifferenceRunMetadata> {
        match self {
            Self::Pyscf(metadata) => Some(metadata),
            Self::Xtb(_) => None,
        }
    }

    fn xtb(&self) -> Option<&XtbFiniteDifferenceRunMetadata> {
        match self {
            Self::Pyscf(_) => None,
            Self::Xtb(metadata) => Some(metadata),
        }
    }

    /// Fills backend identity only after a real successful probe supplied it.
    ///
    /// Discovery/configuration alone is not installation evidence. In
    /// particular, an xTB executable path candidate must not be recorded as
    /// pinned native xtb 6.8.0 until the probe has reported that exact version.
    fn with_probe_identity(&self, descriptor: &BackendDescriptor) -> Self {
        match self {
            Self::Pyscf(metadata) => Self::Pyscf(*metadata),
            Self::Xtb(metadata) => Self::Xtb(XtbFiniteDifferenceRunMetadata::new(
                metadata.scheme(),
                metadata.displacement_bohr(),
                metadata.scc_accuracy(),
                metadata.scc_accuracy_explicit(),
                Some(descriptor.kind()),
                descriptor.backend_version().map(str::to_owned),
                Some(descriptor.method_name().to_owned()),
            )),
        }
    }
}

fn finite_difference_section(
    backend: BackendKind,
    cases: &[CaseReportDto],
    execution_permitted: bool,
    run_metadata: Option<&ValidationFiniteDifferenceMetadata>,
) -> FiniteDifferenceSectionDto {
    let finite_difference_cases: Vec<&CaseFiniteDifferenceDto> = cases
        .iter()
        .filter_map(|case| case.finite_difference.as_ref())
        .collect();
    let missing_case_count = cases.len().saturating_sub(finite_difference_cases.len());
    let displaced_points_planned = finite_difference_cases
        .iter()
        .map(|case| case.planned_evaluation_count)
        .sum();
    let displaced_points_executed = finite_difference_cases
        .iter()
        .map(|case| case.attempted_evaluation_count)
        .sum();
    let displaced_points_successful = finite_difference_cases
        .iter()
        .map(|case| case.successful_evaluation_count)
        .sum();
    let cases_with_complete_execution = finite_difference_cases
        .iter()
        .filter(|case| {
            case.execution_completion == FiniteDifferenceExecutionCompletion::Complete.as_str()
        })
        .count();
    let cases_with_numeric_screening = finite_difference_cases
        .iter()
        .filter(|case| case.screening.is_some())
        .count();
    let case_outcomes = cases
        .iter()
        .filter_map(|case| {
            case.finite_difference.as_ref().map(|finite_difference| {
                FiniteDifferenceCaseSummaryDto {
                    case_id: case.case_id,
                    validation_status: finite_difference.validation_status,
                    execution_completion: finite_difference.execution_completion,
                    planned_evaluations: finite_difference.planned_evaluation_count,
                    attempted_evaluations: finite_difference.attempted_evaluation_count,
                    successful_evaluations: finite_difference.successful_evaluation_count,
                    screening_status: finite_difference
                        .screening
                        .as_ref()
                        .map(|screening| screening.status),
                }
            })
        })
        .collect();

    let mut aggregate = ValidationStatus::Pass;
    let mut any_case_status = false;
    for case in &finite_difference_cases {
        any_case_status = true;
        let status = match case.validation_status {
            "pass" => ValidationStatus::Pass,
            "fail" => ValidationStatus::Fail,
            "warning" => ValidationStatus::Warning,
            _ => ValidationStatus::NotComparable,
        };
        aggregate = aggregate.combine(status);
    }
    if !any_case_status || missing_case_count > 0 {
        aggregate = aggregate.combine(ValidationStatus::NotComparable);
    }

    let mut reasons = Vec::new();
    if !execution_permitted {
        reasons.push(format!(
            "The real-backend execution gate is disabled ({GATE_ENV_VAR} is not exactly `1`), so no displaced single-point calculations were executed."
        ));
    } else if cases.is_empty() {
        reasons.push(
            "No reference cases were executed because backend discovery or probing did not produce a usable backend; consequently no displaced points were attempted.".to_owned(),
        );
    } else {
        let protocol_displacement_bohr = match backend {
            BackendKind::Pyscf => PYSCF_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
            BackendKind::Xtb => XTB_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
            BackendKind::Tblite => {
                unreachable!("tblite is rejected by validation-harness CLI parsing")
            }
        };
        reasons.push(format!(
            "Finite-difference execution used the exact central-difference displacement {:.17e} bohr with deterministic atom/component ordering and fail-fast missing-evidence handling; {displaced_points_executed} of {displaced_points_planned} planned displaced calculations were attempted and {displaced_points_successful} produced usable output.",
            protocol_displacement_bohr
        ));
        if missing_case_count > 0 {
            reasons.push(format!(
                "{missing_case_count} case report(s) have no finite-difference section because request construction or central-case evidence was unavailable; those cases are not comparable."
            ));
        }
    }
    match backend {
        BackendKind::Pyscf => {
            reasons.push(
                "PySCF numerical comparison is attempted only when the complete displaced energy vector exists; even then exact protocol metadata must pass before any numeric pass/fail is asserted.".to_owned(),
            );
        }
        BackendKind::Xtb => {
            reasons.push(
                "xTB numerical comparison is attempted only when the complete displaced energy vector exists; even then exact owner-approved protocol metadata (central differences, displacement exactly 0.001 bohr, pinned native xtb 6.8.0, GFN2-xTB, and explicit --acc exactly 0.01) must pass before any numeric pass/fail is asserted.".to_owned(),
            );
        }
        BackendKind::Tblite => unreachable!("tblite is rejected by validation-harness CLI parsing"),
    }

    let pyscf_metadata_assessment = (backend == BackendKind::Pyscf).then(|| {
        let metadata = run_metadata
            .and_then(ValidationFiniteDifferenceMetadata::pyscf)
            .copied()
            .unwrap_or_else(FiniteDifferenceRunMetadata::unknown);
        let report = assess_finite_difference_metadata(&metadata, PYSCF_FINITE_DIFFERENCE_PROTOCOL);
        pyscf_fd_metadata_dto(&report)
    });
    let xtb_metadata_assessment = (backend == BackendKind::Xtb).then(|| {
        let metadata = run_metadata
            .and_then(ValidationFiniteDifferenceMetadata::xtb)
            .cloned()
            .unwrap_or_else(XtbFiniteDifferenceRunMetadata::unknown);
        let report =
            assess_xtb_finite_difference_metadata(&metadata, XTB_FINITE_DIFFERENCE_PROTOCOL);
        xtb_fd_metadata_dto(&report)
    });

    FiniteDifferenceSectionDto {
        status: status_str(aggregate),
        displaced_points_planned,
        displaced_points_executed,
        displaced_points_successful,
        cases_with_finite_difference_evidence: finite_difference_cases.len(),
        cases_with_complete_execution,
        cases_with_numeric_screening,
        case_outcomes,
        reasons,
        limitations: vec![
            GRADIENT_ACCURACY_LIMITATION.to_owned(),
            "Displaced-point execution evidence is not evidence about gradient or force correctness by itself; only an explicitly comparable complete protocol-compliant numerical screen can produce a screening pass/fail.".to_owned(),
            "The harness does not execute later planned displaced points after the first missing or unusable evidence row, so unexecuted rows are explicit evidence gaps rather than omitted data.".to_owned(),
        ],
        scope: GRADIENT_SCREENING_SCOPE_NOTE,
        pyscf_metadata_assessment,
        xtb_metadata_assessment,
    }
}

// ---------------------------------------------------------------------------
// Request construction (pure static-data transformation, no backend work)
// ---------------------------------------------------------------------------

/// Builds the backend single-point request for one static reference case.
///
/// Atomic numbers come from the static periodic-table reference data through
/// [`element_by_symbol`]. Atom IDs are the stable nonzero values 1..=n in
/// request order. Positions are angstroms exactly as tabulated in the case.
/// The owner-approved cases are isolated gas-phase species; this constructor
/// deliberately supplies [`SolvationEnvironment::GasPhase`] through the
/// solvation-aware request constructor and accepts no solvent input or
/// fallback.
fn build_request(case: &ReferenceCase) -> Result<SinglePointRequest, String> {
    let mut atoms = Vec::with_capacity(case.atom_count());
    for (index, reference_atom) in case.atoms().iter().enumerate() {
        let symbol = reference_atom.element_symbol();
        let element = element_by_symbol(symbol).ok_or_else(|| {
            format!(
                "reference case {} uses element symbol `{symbol}`, which is absent from the static periodic-table reference data; no substitute was invented",
                case.formula()
            )
        })?;
        let atom_id = AtomId::new(index as u64 + 1).map_err(|error| {
            format!(
                "internal harness error constructing nonzero atom id {}: {error}",
                index + 1
            )
        })?;
        let [x, y, z] = reference_atom.position_angstrom();
        let position = Position::new(x, y, z).map_err(|error| {
            format!(
                "reference case {} atom {} position is not finite: {error}",
                case.formula(),
                index + 1
            )
        })?;
        atoms.push(BackendGeometryAtom::new(
            atom_id,
            u16::from(element.atomic_number),
            symbol,
            position,
        ));
    }
    let electronic_state = case.electronic_state();
    Ok(SinglePointRequest::new_with_solvation(
        atoms,
        electronic_state.charge(),
        electronic_state.multiplicity(),
        SolvationEnvironment::GasPhase,
    ))
}

fn request_dto(request: &SinglePointRequest) -> RequestDto {
    RequestDto {
        atom_count: request.atoms().len(),
        atom_ids_in_order: request
            .atoms()
            .iter()
            .map(|atom| atom.atom_id().get())
            .collect(),
        elements_in_order: request
            .atoms()
            .iter()
            .map(|atom| atom.element_symbol().to_owned())
            .collect(),
        positions_angstrom_in_order: request
            .atoms()
            .iter()
            .map(BackendGeometryAtom::position_array_angstrom)
            .collect(),
        total_charge_e: request.total_charge_e(),
        multiplicity: request.multiplicity(),
        solvation_environment: request.solvation_environment(),
        construction_note: "positions are angstroms exactly as tabulated in the static reference case; atom ids are the stable nonzero values 1..=n in reference input order; charge/multiplicity are the case's electronic-state input metadata; solvation_environment is copied exactly from the authoritative request rather than inferred from absent solvent data",
    }
}

// ---------------------------------------------------------------------------
// Provenance construction
// ---------------------------------------------------------------------------

/// Exact adapter-exposed PySCF numerical execution settings in structured form.
///
/// The map is never complete: even with the finite-difference grid/SCF controls
/// pinned, other numerically relevant PySCF, math-library and operating-system
/// details remain unpinned or unreported.
fn pyscf_numerical_settings_map(settings: PyscfNumericalSettings) -> BTreeMap<String, String> {
    BTreeMap::from([
        (
            "pyscf.dft_grid.level".to_owned(),
            settings.dft_grid_level().to_string(),
        ),
        (
            "pyscf.dft_grid.prune".to_owned(),
            settings.dft_grid_pruning().pyscf_name().to_owned(),
        ),
        (
            "pyscf.dft_grid.grid_response".to_owned(),
            settings.dft_grid_response().to_string(),
        ),
        (
            "pyscf.scf.conv_tol".to_owned(),
            format!("{:e}", settings.scf_conv_tol_hartree()),
        ),
        (
            "pyscf.scf.max_cycle".to_owned(),
            settings.scf_max_cycle().to_string(),
        ),
        (
            "pyscf.max_memory_mb".to_owned(),
            settings.max_memory_mb().to_string(),
        ),
        (
            "pyscf.omp_threads".to_owned(),
            settings.omp_threads().to_string(),
        ),
    ])
}

/// Exact adapter-exposed xTB numerical execution settings in structured form.
///
/// The string values for explicit command-line controls are the same numeric
/// spellings passed to the pinned executable. The map is exact for this exposed
/// subset but not a complete inventory of internal xTB/library numerics.
fn xtb_numerical_settings_map(settings: XtbNumericalSettings) -> BTreeMap<String, String> {
    let mut map = BTreeMap::from([
        (
            "xtb.scc_accuracy".to_owned(),
            settings.accuracy().to_string(),
        ),
        (
            "xtb.scc_accuracy_explicit".to_owned(),
            settings.accuracy_is_explicit().to_string(),
        ),
        (
            "xtb.electronic_temperature_kelvin".to_owned(),
            settings.electronic_temperature_kelvin().to_string(),
        ),
        (
            "xtb.electronic_temperature_explicit".to_owned(),
            settings.electronic_temperature_is_explicit().to_string(),
        ),
    ]);
    match settings.parallel_threads() {
        Some(threads) => {
            map.insert("xtb.parallel_threads".to_owned(), threads.to_string());
            map.insert(
                "xtb.parallel_threads_explicit".to_owned(),
                "true".to_owned(),
            );
        }
        None => {
            map.insert(
                "xtb.parallel_threads".to_owned(),
                "unpinned xtb/OpenMP runtime default".to_owned(),
            );
            map.insert(
                "xtb.parallel_threads_explicit".to_owned(),
                "false".to_owned(),
            );
        }
    }
    map
}

fn pyscf_fd_run_metadata(settings: PyscfNumericalSettings) -> FiniteDifferenceRunMetadata {
    let pruning_policy = match settings.dft_grid_pruning() {
        PyscfDftGridPruning::None => PyscfDftGridPruningPolicy::NoPruning,
        PyscfDftGridPruning::NwchemPrune => PyscfDftGridPruningPolicy::NwchemPrune,
    };
    FiniteDifferenceRunMetadata::new(
        Some(FiniteDifferenceScheme::Central),
        Some(PYSCF_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr()),
        Some(settings.scf_conv_tol_hartree()),
        Some(settings.dft_grid_level()),
        Some(pruning_policy),
    )
}

/// Exact xTB finite-difference metadata known from immutable adapter
/// configuration plus whatever installation identity has actually been probed.
///
/// Backend version and method identity are `None` before probe evidence exists;
/// they are never prefilled from the protocol requirement as if configuration
/// intent were observed installation provenance.
fn xtb_fd_run_metadata(
    settings: XtbNumericalSettings,
    backend_version: Option<String>,
    method_name: Option<String>,
) -> XtbFiniteDifferenceRunMetadata {
    XtbFiniteDifferenceRunMetadata::new(
        Some(XTB_FINITE_DIFFERENCE_PROTOCOL.scheme()),
        Some(XTB_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr()),
        Some(settings.accuracy()),
        Some(settings.accuracy_is_explicit()),
        Some(BackendKind::Xtb),
        backend_version,
        method_name,
    )
}

/// A backend constructed specifically for validation execution plus the exact
/// adapter-exposed numerical configuration captured before type erasure.
struct ConfiguredValidationBackend {
    backend: Box<dyn QuantumBackend>,
    numerical_settings: BTreeMap<String, String>,
    finite_difference_metadata: ValidationFiniteDifferenceMetadata,
    configuration_note: String,
}

const XTB_VALIDATION_PARALLEL_THREADS: u32 = 1;

/// Applies the exact owner-approved xTB finite-difference SCC accuracy plus
/// deterministic harness execution provenance controls.
///
/// `--acc 0.01` is the exact protocol value, not a tighter substitute. The
/// single thread and explicit 300 K electronic temperature are additional
/// harness execution-provenance controls; they are not reinterpreted as part of
/// the owner-approved comparability protocol.
fn apply_xtb_validation_numerics(config: XtbConfig) -> Result<XtbConfig, BackendError> {
    let config = config.with_accuracy(XTB_FINITE_DIFFERENCE_SCC_ACCURACY)?;
    let config = config.with_parallel_threads(XTB_VALIDATION_PARALLEL_THREADS)?;
    config.with_electronic_temperature_kelvin(XTB_DEFAULT_ELECTRONIC_TEMPERATURE_KELVIN)
}

/// Discovers the exact requested backend family and applies validation-specific
/// numerical configuration without fallback.
///
/// PySCF uses the adapter's validated finite-difference configuration at the
/// owner-approved minimum grid level and maximum SCF tolerance. xTB uses the
/// exact owner-approved `--acc 0.01` finite-difference protocol value, one
/// explicit parallel thread and an explicit 300 K electronic temperature.
fn discover_validation_backend(
    kind: BackendKind,
) -> Result<ConfiguredValidationBackend, BackendError> {
    match kind {
        BackendKind::Pyscf => {
            let backend = PyscfBackend::discover_with(|config| {
                config.with_finite_difference_screening_numerics(
                    PYSCF_FD_DFT_GRID_LEVEL_MINIMUM,
                    FINITE_DIFFERENCE_SCF_CONV_TOL_UPPER_BOUND,
                )
            })?;
            let settings = backend.numerical_settings();
            Ok(ConfiguredValidationBackend {
                numerical_settings: pyscf_numerical_settings_map(settings),
                finite_difference_metadata: ValidationFiniteDifferenceMetadata::Pyscf(
                    pyscf_fd_run_metadata(settings),
                ),
                configuration_note: format!(
                    "PySCF validation execution configuration: finite-difference screening numerics grid level {} (minimum {}), conv_tol {:e} hartree (upper bound {:e}), no DFT grid pruning, grid_response=true; worker protocol pyscf-worker-json/2 requires exact complete input echo plus exact method/grid/SCF/resource echo before output acceptance; other adapter settings remain the validated immutable discovery configuration.",
                    settings.dft_grid_level(),
                    PYSCF_FD_DFT_GRID_LEVEL_MINIMUM,
                    settings.scf_conv_tol_hartree(),
                    FINITE_DIFFERENCE_SCF_CONV_TOL_UPPER_BOUND
                ),
                backend: Box::new(backend),
            })
        }
        BackendKind::Xtb => {
            let backend = XtbBackend::discover_with(apply_xtb_validation_numerics)?;
            let settings = backend.numerical_settings();
            Ok(ConfiguredValidationBackend {
                numerical_settings: xtb_numerical_settings_map(settings),
                finite_difference_metadata: ValidationFiniteDifferenceMetadata::Xtb(
                    xtb_fd_run_metadata(settings, None, None),
                ),
                configuration_note: format!(
                    "xTB validation execution configuration: explicit --acc {} (the exact owner-approved finite-difference protocol value; not the tighter non-protocol value 0.0001), --parallel {}, --etemp {} using pinned native GFN2-xTB. xtb documents --acc as controlling integral screening thresholds and SCC convergence criteria, with lower values tighter; a direct pinned native xtb 6.8.0 GFN2-xTB setup printout at --acc 0.01 reports integral cutoff 25.0, integral neglect 0.0, SCF convergence 1.0e-8 Eh, and wavefunction convergence 2.0e-7 e. This execution/provenance configuration is not scientific validation.",
                    settings.accuracy(),
                    XTB_VALIDATION_PARALLEL_THREADS,
                    settings.electronic_temperature_kelvin()
                ),
                backend: Box::new(backend),
            })
        }
        BackendKind::Tblite => unreachable!("tblite is rejected by validation-harness CLI parsing"),
    }
}

/// Builds observed run provenance for one successful output.
///
/// The base is [`BackendRunProvenance::from_output`]. Enrichment is limited to
/// truthful backend-specific facts and the exact adapter-exposed settings used
/// by this harness; numerical settings are ALWAYS marked incomplete because
/// neither adapter pins/reports its complete numerically relevant parameter surface.
fn build_provenance(
    kind: BackendKind,
    output: &SinglePointOutput,
    numerical_settings: &BTreeMap<String, String>,
) -> BackendRunProvenance {
    let provenance = BackendRunProvenance::from_output(kind, output);
    match kind {
        BackendKind::Pyscf => provenance
            // The pinned worker protocol always uses basis def2-SVP; this is
            // documented adapter behavior, not an inference from the output.
            .with_basis_name("def2-SVP")
            .with_numerical_settings(numerical_settings.clone(), false),
        BackendKind::Xtb => provenance
            // GFN2-xTB's basis/parameter set is an inseparable part of the
            // method parameterization as implemented in the pinned xtb build;
            // no separate basis/parameter-set input exists at this interface.
            .with_basis_not_applicable()
            .with_numerical_settings(numerical_settings.clone(), false),
        BackendKind::Tblite => unreachable!("tblite is rejected by validation-harness CLI parsing"),
    }
}

fn constructed_provenance_note(kind: BackendKind) -> String {
    match kind {
        BackendKind::Pyscf => "Constructed with BackendRunProvenance::from_output plus the documented adapter-fixed basis def2-SVP and the exact finite-difference execution numerical settings captured from the configured PySCF adapter; numerical settings are explicitly NOT complete because the adapter does not pin or report every numerically relevant PySCF/library/OS setting.".to_owned(),
        BackendKind::Xtb => "Constructed with BackendRunProvenance::from_output plus an explicit assertion that no separate basis/parameter-set identity exists beyond the GFN2-xTB method parameterization in the pinned xtb build, together with the exact adapter-exposed xTB execution settings; numerical settings are explicitly NOT complete because internal xTB/library/OS numerical details are not fully pinned or reported.".to_owned(),
        BackendKind::Tblite => unreachable!("tblite is rejected by validation-harness CLI parsing"),
    }
}

fn constructed_provenance_dto(
    kind: BackendKind,
    provenance: &BackendRunProvenance,
) -> ConstructedProvenanceDto {
    ConstructedProvenanceDto {
        backend_kind: provenance.backend_kind().map(BackendKind::as_str),
        backend_version: provenance_value_dto(provenance.backend_version()),
        method_name: provenance_value_dto(provenance.method_name()),
        basis_name: provenance_value_dto(provenance.basis_name()),
        method_version: provenance_value_dto(provenance.method_version()),
        numerical_settings: provenance.numerical_settings().clone(),
        numerical_settings_complete: provenance.numerical_settings_complete(),
        construction_note: constructed_provenance_note(kind),
    }
}

// ---------------------------------------------------------------------------
// Case execution
// ---------------------------------------------------------------------------

fn selected_cases(selection: CaseSelection) -> Vec<&'static ReferenceCase> {
    match selection {
        CaseSelection::All => reference_cases().iter().collect(),
        CaseSelection::One(id) => vec![reference_case(id)],
    }
}

fn output_dto(output: &SinglePointOutput) -> CalculationOutputDto {
    CalculationOutputDto {
        energy_hartree: output.energy_hartree(),
        gradient_rows_hartree_per_bohr: output.gradient_hartree_per_bohr().len(),
        gradient_hartree_per_bohr: output.gradient_hartree_per_bohr().to_vec(),
        converged: output.converged(),
        backend_version: output.backend_version().map(str::to_owned),
        method_name: output.method_name().to_owned(),
        method_version: output.method_version().map(str::to_owned),
        diagnostics: output.diagnostics().to_vec(),
    }
}

fn usability_dto(report: &BackendOutputValidationReport) -> UsabilityDto {
    UsabilityDto {
        status: status_str(report.status()),
        converged: report.converged(),
        shape_and_finite_values_valid: report.shape_and_finite_values_valid(),
        reasons: report.reasons().to_vec(),
        limitations: report.limitations().to_vec(),
        scope: report.scope(),
    }
}

fn fd_usability_dto(
    report: &BackendOutputValidationReport,
) -> FiniteDifferenceEvaluationUsabilityDto {
    FiniteDifferenceEvaluationUsabilityDto {
        status: status_str(report.status()),
        converged: report.converged(),
        shape_and_finite_values_valid: report.shape_and_finite_values_valid(),
        reasons: report.reasons().to_vec(),
    }
}

fn fd_output_dto(output: &SinglePointOutput) -> FiniteDifferenceEvaluationOutputDto {
    FiniteDifferenceEvaluationOutputDto {
        energy_hartree: output.energy_hartree(),
        gradient_hartree_per_bohr: output.gradient_hartree_per_bohr().to_vec(),
        converged: output.converged(),
        backend_version: output.backend_version().map(str::to_owned),
        method_name: output.method_name().to_owned(),
        method_version: output.method_version().map(str::to_owned),
    }
}

const fn fd_component_label(component_index: usize) -> &'static str {
    match component_index {
        0 => "x",
        1 => "y",
        2 => "z",
        _ => "out-of-range",
    }
}

const fn fd_direction_sign(direction: FiniteDifferenceDirection) -> f64 {
    match direction {
        FiniteDifferenceDirection::Positive => 1.0,
        FiniteDifferenceDirection::Negative => -1.0,
    }
}

fn fd_run_metadata_dto(
    metadata: &ValidationFiniteDifferenceMetadata,
) -> FiniteDifferenceRunMetadataDto {
    match metadata {
        ValidationFiniteDifferenceMetadata::Pyscf(metadata) => FiniteDifferenceRunMetadataDto {
            scheme: metadata.scheme().map(FiniteDifferenceScheme::as_str),
            displacement_bohr: metadata.displacement_bohr(),
            scf_conv_tol_hartree: metadata.scf_conv_tol_hartree(),
            dft_grid_level: metadata.dft_grid_level(),
            dft_grid_pruning_policy: metadata
                .dft_grid_pruning_policy()
                .map(PyscfDftGridPruningPolicy::as_str),
        },
        ValidationFiniteDifferenceMetadata::Xtb(metadata) => FiniteDifferenceRunMetadataDto {
            scheme: metadata.scheme().map(FiniteDifferenceScheme::as_str),
            displacement_bohr: metadata.displacement_bohr(),
            // SCF convergence and DFT-grid fields are PySCF-specific and are
            // deliberately null for xTB rather than reinterpreted.
            scf_conv_tol_hartree: None,
            dft_grid_level: None,
            dft_grid_pruning_policy: None,
        },
    }
}

fn xtb_fd_run_metadata_dto(
    metadata: &XtbFiniteDifferenceRunMetadata,
) -> XtbFiniteDifferenceRunMetadataDto {
    XtbFiniteDifferenceRunMetadataDto {
        scheme: metadata.scheme().map(FiniteDifferenceScheme::as_str),
        displacement_bohr: metadata.displacement_bohr(),
        scc_accuracy: metadata.scc_accuracy(),
        scc_accuracy_explicit: metadata.scc_accuracy_explicit(),
        backend_kind: metadata.backend_kind().map(BackendKind::as_str),
        backend_version: metadata.backend_version().map(str::to_owned),
        method_name: metadata.method_name().map(str::to_owned),
    }
}

fn fd_protocol_dto(kind: BackendKind, displacement_angstrom: f64) -> FiniteDifferenceProtocolDto {
    let (backend_specific_protocol, backend_specific_protocol_note, displacement_bohr) = match kind
    {
        BackendKind::Pyscf => (
            "owner-approved-pyscf-protocol-metadata",
            format!(
                "PySCF comparability requires central differences, displacement exactly {:.17e} bohr, finite positive SCF conv_tol <= {:e} hartree, DFT grid level >= {}, and no grid pruning. Metadata compliance is necessary but is not scientific validation.",
                PYSCF_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
                PYSCF_FINITE_DIFFERENCE_PROTOCOL.scf_conv_tol_upper_bound(),
                PYSCF_FINITE_DIFFERENCE_PROTOCOL.dft_grid_level_minimum()
            ),
            PYSCF_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
        ),
        BackendKind::Xtb => (
            "owner-approved-xtb-protocol-metadata",
            format!(
                "xTB comparability requires central differences, displacement exactly {:.17e} bohr, pinned native xtb {}, {}, and explicit --acc exactly {:.17e} for central and displaced points. The explicit single-thread and electronic-temperature settings are additional execution provenance, not substitutes for these protocol requirements. Metadata compliance is necessary but is not scientific validation.",
                XTB_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
                XTB_FINITE_DIFFERENCE_PROTOCOL.backend_version(),
                XTB_FINITE_DIFFERENCE_PROTOCOL.method_name(),
                XTB_FINITE_DIFFERENCE_PROTOCOL.scc_accuracy()
            ),
            XTB_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
        ),
        BackendKind::Tblite => unreachable!("tblite is rejected by validation-harness CLI parsing"),
    };
    FiniteDifferenceProtocolDto {
        scheme: FiniteDifferenceScheme::Central.as_str(),
        displacement_bohr,
        displacement_angstrom,
        input_coordinate_unit: "angstrom",
        energy_unit: "hartree",
        derivative_unit: "hartree/bohr",
        evaluation_ordering: "atom index ascending; Cartesian x,y,z; positive displacement immediately followed by negative displacement; sequential fail-fast execution",
        backend_specific_protocol,
        backend_specific_protocol_note,
    }
}

fn fd_evaluation_row_identity(
    plan: &CentralDifferencePlan,
    evaluation_index: usize,
) -> Option<(FiniteDifferenceEvaluationPoint, Vec<[f64; 3]>)> {
    let point = *plan.evaluations().get(evaluation_index)?;
    let positions = plan.evaluation_positions_angstrom(evaluation_index)?;
    Some((point, positions))
}

fn planned_fd_evaluation_rows(
    request: &SinglePointRequest,
    plan: &CentralDifferencePlan,
    reason: &str,
) -> Vec<FiniteDifferenceEvaluationRowDto> {
    (0..plan.evaluation_count())
        .map(|evaluation_index| {
            let (point, positions) = fd_evaluation_row_identity(plan, evaluation_index)
                .expect("every index below the plan evaluation count must materialize exactly one evaluation");
            let atom = request.atoms().get(point.atom_index());
            FiniteDifferenceEvaluationRowDto {
                evaluation_index,
                atom_index: point.atom_index(),
                atom_id: atom.map_or(0, |atom| atom.atom_id().get()),
                element_symbol: atom
                    .map(|atom| atom.element_symbol().to_owned())
                    .unwrap_or_else(|| "<missing-atom>".to_owned()),
                component_index: point.component_index(),
                component: fd_component_label(point.component_index()),
                direction: point.direction().as_str(),
                signed_displacement_bohr: fd_direction_sign(point.direction())
                    * plan.displacement_bohr(),
                signed_displacement_angstrom: fd_direction_sign(point.direction())
                    * plan.displacement_angstrom(),
                positions_angstrom_in_order: positions,
                execution_state: FiniteDifferenceEvaluationStatus::NotExecuted.as_str(),
                wall_time_ms: None,
                energy_hartree: None,
                output: None,
                output_usability: None,
                backend_error: None,
                included_in_complete_energy_vector: false,
                reasons: vec![reason.to_owned()],
            }
        })
        .collect()
}

fn executed_fd_evaluation_row(
    request: &SinglePointRequest,
    plan: &CentralDifferencePlan,
    outcome: &FiniteDifferenceEvaluationOutcome,
    included_in_complete_energy_vector: bool,
) -> FiniteDifferenceEvaluationRowDto {
    let point = outcome.point();
    let atom = request.atoms().get(point.atom_index());
    FiniteDifferenceEvaluationRowDto {
        evaluation_index: outcome.evaluation_index(),
        atom_index: point.atom_index(),
        atom_id: atom.map_or(0, |atom| atom.atom_id().get()),
        element_symbol: atom
            .map(|atom| atom.element_symbol().to_owned())
            .unwrap_or_else(|| "<missing-atom>".to_owned()),
        component_index: point.component_index(),
        component: fd_component_label(point.component_index()),
        direction: point.direction().as_str(),
        signed_displacement_bohr: fd_direction_sign(point.direction()) * plan.displacement_bohr(),
        signed_displacement_angstrom: fd_direction_sign(point.direction())
            * plan.displacement_angstrom(),
        positions_angstrom_in_order: outcome.positions_angstrom().to_vec(),
        execution_state: outcome.status().as_str(),
        wall_time_ms: outcome.wall_time().map(|duration| duration.as_millis()),
        energy_hartree: outcome.output().map(SinglePointOutput::energy_hartree),
        output: outcome.output().map(fd_output_dto),
        output_usability: outcome.output_validation().map(fd_usability_dto),
        backend_error: outcome.error().map(backend_error_dto),
        included_in_complete_energy_vector,
        reasons: outcome.reasons().to_vec(),
    }
}

fn fd_screening_dto(
    report: &FiniteDifferenceGradientScreeningReport,
) -> FiniteDifferenceScreeningDto {
    FiniteDifferenceScreeningDto {
        status: status_str(report.status()),
        screening_limit_hartree_per_bohr: report.screening_limit_hartree_per_bohr(),
        max_abs_difference_hartree_per_bohr: report.max_abs_difference_hartree_per_bohr(),
        component_comparisons: report
            .component_comparisons()
            .iter()
            .map(|comparison| FiniteDifferenceComponentComparisonDto {
                atom_index: comparison.atom_index(),
                component_index: comparison.component_index(),
                analytic_hartree_per_bohr: comparison.analytic_hartree_per_bohr(),
                finite_difference_hartree_per_bohr: comparison.finite_difference_hartree_per_bohr(),
                signed_difference_hartree_per_bohr: comparison.signed_difference_hartree_per_bohr(),
                abs_difference_hartree_per_bohr: comparison.abs_difference_hartree_per_bohr(),
                within_screening_limit: comparison.within_screening_limit(),
            })
            .collect(),
        reasons: report.reasons().to_vec(),
        limitations: report.limitations().to_vec(),
        scope: report.scope(),
    }
}

fn xtb_fd_screening_dto(
    report: &XtbFiniteDifferenceGradientScreeningReport,
) -> FiniteDifferenceScreeningDto {
    FiniteDifferenceScreeningDto {
        status: status_str(report.status()),
        screening_limit_hartree_per_bohr: report.screening_limit_hartree_per_bohr(),
        max_abs_difference_hartree_per_bohr: report.max_abs_difference_hartree_per_bohr(),
        component_comparisons: report
            .component_comparisons()
            .iter()
            .map(|comparison| FiniteDifferenceComponentComparisonDto {
                atom_index: comparison.atom_index(),
                component_index: comparison.component_index(),
                analytic_hartree_per_bohr: comparison.analytic_hartree_per_bohr(),
                finite_difference_hartree_per_bohr: comparison.finite_difference_hartree_per_bohr(),
                signed_difference_hartree_per_bohr: comparison.signed_difference_hartree_per_bohr(),
                abs_difference_hartree_per_bohr: comparison.abs_difference_hartree_per_bohr(),
                within_screening_limit: comparison.within_screening_limit(),
            })
            .collect(),
        reasons: report.reasons().to_vec(),
        limitations: report.limitations().to_vec(),
        scope: report.scope(),
    }
}

/// Executes or explicitly refuses finite-difference evidence generation for one
/// successfully constructed reference-case request.
///
/// No displaced backend work occurs unless the undisplaced output exists and is
/// converged/finite/correctly shaped. When execution is refused, every planned
/// row remains present as `not-executed` with the exact reason. When execution
/// starts, the shared validation execution engine is fail-fast and preserves
/// backend errors or unusable output exactly.
fn assess_case_finite_difference(
    backend: &dyn QuantumBackend,
    request: &SinglePointRequest,
    central_evidence: Option<(&SinglePointOutput, &BackendOutputValidationReport)>,
    kind: BackendKind,
    numerical_settings: &BTreeMap<String, String>,
    run_metadata: &ValidationFiniteDifferenceMetadata,
) -> CaseFiniteDifferenceDto {
    let pyscf_run_metadata = if kind == BackendKind::Pyscf {
        run_metadata.pyscf().copied()
    } else {
        None
    };
    let xtb_run_metadata = if kind == BackendKind::Xtb {
        run_metadata.xtb().cloned()
    } else {
        None
    };
    let pyscf_metadata_assessment = (kind == BackendKind::Pyscf).then(|| {
        let metadata = pyscf_run_metadata.unwrap_or_else(FiniteDifferenceRunMetadata::unknown);
        let report = assess_finite_difference_metadata(&metadata, PYSCF_FINITE_DIFFERENCE_PROTOCOL);
        pyscf_fd_metadata_dto(&report)
    });
    let xtb_metadata_assessment = (kind == BackendKind::Xtb).then(|| {
        let metadata = xtb_run_metadata
            .clone()
            .unwrap_or_else(XtbFiniteDifferenceRunMetadata::unknown);
        let report =
            assess_xtb_finite_difference_metadata(&metadata, XTB_FINITE_DIFFERENCE_PROTOCOL);
        xtb_fd_metadata_dto(&report)
    });

    let protocol_displacement_bohr = match kind {
        BackendKind::Pyscf => PYSCF_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
        BackendKind::Xtb => XTB_FINITE_DIFFERENCE_PROTOCOL.displacement_bohr(),
        BackendKind::Tblite => unreachable!("tblite is rejected by validation-harness CLI parsing"),
    };
    let plan = match central_difference_plan_for_request(request, protocol_displacement_bohr) {
        Ok(plan) => plan,
        Err(error) => {
            let mut reasons = vec![format!(
                "could not construct the central-difference evaluation plan, so no displaced calculation was attempted: {error}"
            )];
            if central_evidence.is_none() {
                reasons.push(
                    "the undisplaced backend calculation also produced no usable output evidence"
                        .to_owned(),
                );
            }
            return CaseFiniteDifferenceDto {
                validation_status: status_str(ValidationStatus::NotComparable),
                execution_completion: FiniteDifferenceExecutionCompletion::NotStarted.as_str(),
                plan_matches_request: false,
                termination_reason: Some(error.to_string()),
                planned_evaluation_count: 0,
                attempted_evaluation_count: 0,
                successful_evaluation_count: 0,
                backend_error_evaluation_count: 0,
                cancelled_evaluation_count: 0,
                unusable_output_evaluation_count: 0,
                input_construction_error_evaluation_count: 0,
                not_executed_evaluation_count: 0,
                protocol: fd_protocol_dto(kind, protocol_displacement_bohr * BOHR_ANGSTROMS),
                plan: FiniteDifferencePlanDto {
                    atom_count: request.atoms().len(),
                    evaluation_count: 0,
                    execution_policy: "plan-construction-error-no-backend-displacements-attempted",
                },
                run_metadata: fd_run_metadata_dto(run_metadata),
                xtb_run_metadata: xtb_run_metadata
                    .as_ref()
                    .map(xtb_fd_run_metadata_dto),
                numerical_settings: numerical_settings.clone(),
                numerical_settings_complete: false,
                pyscf_metadata_assessment,
                xtb_metadata_assessment,
                evaluation_rows: Vec::new(),
                screening: None,
                reasons,
                limitations: vec![
                    GRADIENT_ACCURACY_LIMITATION.to_owned(),
                    "Plan-construction failure is an evidence absence; no finite-difference pass/fail or scientific validation is asserted.".to_owned(),
                ],
                scope: GRADIENT_SCREENING_SCOPE_NOTE,
            };
        }
    };

    let mut execution_report: Option<CentralDifferenceExecutionReport> = None;
    let mut execution_completion = FiniteDifferenceExecutionCompletion::NotStarted;
    let termination_reason: Option<String>;
    let evaluation_rows;
    let mut reasons = Vec::new();

    match central_evidence {
        Some((_, central_usability)) if central_usability.status() == ValidationStatus::Pass => {
            let cancel = AtomicBool::new(false);
            let report = execute_central_difference_plan(backend, request, &plan, &cancel);
            execution_completion = report.completion();
            termination_reason = report.termination_reason().map(str::to_owned);
            let complete = execution_completion == FiniteDifferenceExecutionCompletion::Complete;
            evaluation_rows = report
                .outcomes()
                .iter()
                .map(|outcome| {
                    executed_fd_evaluation_row(
                        request,
                        &plan,
                        outcome,
                        complete && outcome.status() == FiniteDifferenceEvaluationStatus::Success,
                    )
                })
                .collect();
            execution_report = Some(report);
        }
        Some((_, central_usability)) => {
            termination_reason = Some(
                "the undisplaced backend output is not converged/finite/correctly shaped, so displaced calculations would not supply comparable analytic-gradient evidence and were not attempted".to_owned(),
            );
            reasons.push(
                termination_reason
                    .as_deref()
                    .expect("termination reason was just assigned")
                    .to_owned(),
            );
            reasons.extend(central_usability.reasons().iter().cloned());
            evaluation_rows = planned_fd_evaluation_rows(
                request,
                &plan,
                "not executed because the undisplaced backend output was not usable finite-difference reference evidence",
            );
        }
        None => {
            termination_reason = Some(
                "the undisplaced backend calculation did not produce output, so no analytic central gradient exists and displaced calculations were not attempted".to_owned(),
            );
            reasons.push(
                termination_reason
                    .as_deref()
                    .expect("termination reason was just assigned")
                    .to_owned(),
            );
            evaluation_rows = planned_fd_evaluation_rows(
                request,
                &plan,
                "not executed because the undisplaced backend calculation produced no output",
            );
        }
    }

    let (
        planned_evaluation_count,
        attempted_evaluation_count,
        successful_evaluation_count,
        backend_error_evaluation_count,
        cancelled_evaluation_count,
        unusable_output_evaluation_count,
        input_construction_error_evaluation_count,
        not_executed_evaluation_count,
        plan_matches_request,
        energy_vector,
    ) = if let Some(report) = &execution_report {
        (
            report.planned_evaluation_count(),
            report.attempted_evaluation_count(),
            report.successful_evaluation_count(),
            report.backend_error_evaluation_count(),
            report.cancelled_evaluation_count(),
            report.unusable_output_evaluation_count(),
            report.input_construction_error_evaluation_count(),
            report.not_executed_evaluation_count(),
            report.plan_matches_request(),
            report.energy_vector_hartree(),
        )
    } else {
        (
            plan.evaluation_count(),
            0,
            0,
            0,
            0,
            0,
            0,
            plan.evaluation_count(),
            true,
            None,
        )
    };

    if execution_completion != FiniteDifferenceExecutionCompletion::Complete {
        if let Some(reason) = &termination_reason
            && !reasons.iter().any(|existing| existing == reason)
        {
            reasons.push(reason.clone());
        }
        reasons.push(
            "the finite-difference energy vector is incomplete or absent, so no analytic/finite-difference numeric comparison is comparable".to_owned(),
        );
    }

    let screening = match (central_evidence, energy_vector.as_deref()) {
        (Some((central_output, _)), Some(energies))
            if execution_completion == FiniteDifferenceExecutionCompletion::Complete =>
        {
            match kind {
                BackendKind::Pyscf => pyscf_run_metadata.as_ref().map(|metadata| {
                    let report = compare_analytic_gradient_with_central_difference(
                        central_output.gradient_hartree_per_bohr(),
                        &plan,
                        energies,
                        metadata,
                        PYSCF_FINITE_DIFFERENCE_PROTOCOL,
                    );
                    fd_screening_dto(&report)
                }),
                BackendKind::Xtb => xtb_run_metadata.as_ref().map(|metadata| {
                    let report = compare_xtb_analytic_gradient_with_central_difference(
                        central_output.gradient_hartree_per_bohr(),
                        &plan,
                        energies,
                        metadata,
                        XTB_FINITE_DIFFERENCE_PROTOCOL,
                    );
                    xtb_fd_screening_dto(&report)
                }),
                BackendKind::Tblite => {
                    unreachable!("tblite is rejected by validation-harness CLI parsing")
                }
            }
        }
        _ => None,
    };

    if kind == BackendKind::Xtb {
        reasons.push(
            "xTB displaced execution is retained as evidence; numeric comparison is protocol-gated on exact pinned native xtb 6.8.0/GFN2-xTB metadata and explicit --acc exactly 0.01 for central and displaced points".to_owned(),
        );
    }
    if execution_completion == FiniteDifferenceExecutionCompletion::Complete && screening.is_none()
    {
        let backend_label = match kind {
            BackendKind::Pyscf => "PySCF",
            BackendKind::Xtb => "xTB",
            BackendKind::Tblite => {
                unreachable!("tblite is rejected by validation-harness CLI parsing")
            }
        };
        reasons.push(format!(
            "{backend_label} numeric screening was not produced despite complete execution; this internal evidence-shape or metadata-variant absence is treated as not-comparable"
        ));
    }

    let validation_status = screening
        .as_ref()
        .map(|screening| screening.status)
        .unwrap_or_else(|| status_str(ValidationStatus::NotComparable));

    let mut limitations = vec![
        GRADIENT_ACCURACY_LIMITATION.to_owned(),
        "The exact adapter-exposed numerical settings are recorded, but the settings map is not a complete inventory of backend, math-library or operating-system numerical details.".to_owned(),
        "All central and displaced calculations for one case use the same immutable backend configuration; this consistency does not turn execution evidence into scientific validation.".to_owned(),
    ];
    if let Some(report) = &execution_report {
        limitations.extend(report.limitations().iter().cloned());
    } else {
        limitations.push(
            "No displaced backend calculations were attempted for this case because the required undisplaced evidence or plan precondition was absent; planned rows are explicit evidence gaps.".to_owned(),
        );
    }

    CaseFiniteDifferenceDto {
        validation_status,
        execution_completion: execution_completion.as_str(),
        plan_matches_request,
        termination_reason,
        planned_evaluation_count,
        attempted_evaluation_count,
        successful_evaluation_count,
        backend_error_evaluation_count,
        cancelled_evaluation_count,
        unusable_output_evaluation_count,
        input_construction_error_evaluation_count,
        not_executed_evaluation_count,
        protocol: fd_protocol_dto(kind, plan.displacement_angstrom()),
        plan: FiniteDifferencePlanDto {
            atom_count: plan.atom_count(),
            evaluation_count: plan.evaluation_count(),
            execution_policy: "sequential-fail-fast-all-planned-rows-preserved",
        },
        run_metadata: fd_run_metadata_dto(run_metadata),
        xtb_run_metadata: xtb_run_metadata.as_ref().map(xtb_fd_run_metadata_dto),
        numerical_settings: numerical_settings.clone(),
        numerical_settings_complete: false,
        pyscf_metadata_assessment,
        xtb_metadata_assessment,
        evaluation_rows,
        screening,
        reasons,
        limitations,
        scope: GRADIENT_SCREENING_SCOPE_NOTE,
    }
}

/// Executes and reports one reference case against an already probed backend.
///
/// On calculation failure the exact [`BackendError`] classification is
/// reported and no validation sections are produced; an unavailable or failed
/// calculation is never coerced into a validation pass/fail.
fn run_case(
    backend: &dyn QuantumBackend,
    kind: BackendKind,
    case: &ReferenceCase,
    numerical_settings: &BTreeMap<String, String>,
    finite_difference_metadata: &ValidationFiniteDifferenceMetadata,
) -> CaseReportDto {
    let base = |request, calculation| CaseReportDto {
        case_id: case.formula(),
        case_name: case.name(),
        case_phase: case.phase().as_str(),
        request,
        calculation,
        usability: None,
        geometry: None,
        provenance: None,
        observed_provenance_validation: None,
        aggregate: None,
        finite_difference: None,
    };

    let request = match build_request(case) {
        Ok(request) => request,
        Err(error) => {
            return base(
                None,
                CalculationDto {
                    status: "request-construction-error",
                    wall_time_ms: None,
                    error: None,
                    request_construction_error: Some(error),
                    output: None,
                },
            );
        }
    };

    let cancel = AtomicBool::new(false);
    let started = Instant::now();
    let result = backend.calculate_single_point(&request, &cancel);
    let wall_time_ms = Some(started.elapsed().as_millis());

    let output = match result {
        Ok(output) => output,
        Err(error) => {
            let finite_difference = assess_case_finite_difference(
                backend,
                &request,
                None,
                kind,
                numerical_settings,
                finite_difference_metadata,
            );
            let mut report = base(
                Some(request_dto(&request)),
                CalculationDto {
                    status: "error",
                    wall_time_ms,
                    error: Some(backend_error_dto(&error)),
                    request_construction_error: None,
                    output: None,
                },
            );
            report.finite_difference = Some(finite_difference);
            return report;
        }
    };

    // Required validation invocations, exactly as documented in the harness
    // design: output usability, request-geometry screening against the case
    // the input was constructed from, and aggregate validation against every
    // chemically compatible reference case with an empty energy-reference
    // slice. Passing screening checks are not scientific validation.
    let usability = validate_backend_output_usability(&request, &output);
    let finite_difference = assess_case_finite_difference(
        backend,
        &request,
        Some((&output, &usability)),
        kind,
        numerical_settings,
        finite_difference_metadata,
    );
    let geometry = validate_request_geometry_against_reference(
        &request,
        case,
        ObservedGeometryKind::ReferenceInputConstruction,
    );
    let provenance = build_provenance(kind, &output, numerical_settings);
    let aggregates = validate_single_point_against_compatible_cases(
        &request,
        &output,
        &provenance,
        ObservedGeometryKind::ReferenceInputConstruction,
        &[],
    );

    let usability_dto = usability_dto(&usability);

    let geometry_dto = GeometryDto {
        status: status_str(geometry.status()),
        case_id: geometry.case_id().formula(),
        reference_kind: geometry_reference_kind_str(geometry.reference_kind()),
        reference_note: geometry.reference_note(),
        reference_source_labels: geometry.reference_source_labels().to_vec(),
        observed_geometry_kind: geometry.observed_geometry_kind().as_str(),
        kind_compatibility: geometry_kind_compatibility_str(geometry.kind_compatibility()),
        groups: geometry
            .group_results()
            .iter()
            .map(|group| GeometryGroupDto {
                label: group.label(),
                kind: observable_kind_str(group.kind()),
                unit: group.kind().unit(),
                reference_value: group.reference_value(),
                reference_value_status: reference_value_status_str(group.reference_value_status()),
                screening_limit: group.screening_limit(),
                values: group.values().map(<[f64]>::to_vec),
                max_abs_deviation: group.max_abs_deviation(),
                max_pairwise_spread: group.max_pairwise_spread(),
                within_screening_limit: group.within_screening_limit(),
                status: status_str(group.status()),
                extraction_error: group.extraction_error().map(str::to_owned),
                reasons: group.reasons().to_vec(),
                limitations: group.limitations().to_vec(),
                scope: group.scope(),
            })
            .collect(),
        reasons: geometry.reasons().to_vec(),
        limitations: geometry.limitations().to_vec(),
        scope: geometry.scope(),
    };

    let provenance_dto = constructed_provenance_dto(kind, &provenance);

    // Exactly one report is expected: the request is constructed verbatim from
    // one chemically distinct reference case, so exactly that case is input
    // compatible. There is deliberately no fallback to a different case's
    // report: if the expected aggregate is absent (which would itself be a
    // construction defect), the aggregate section is honestly absent rather
    // than being misattributed to an unrelated reference case.
    let compatible_count = aggregates.len();
    let matching = aggregates
        .iter()
        .find(|report| report.case_id() == case.id());

    let mut report = base(
        Some(request_dto(&request)),
        CalculationDto {
            status: "success",
            wall_time_ms,
            error: None,
            request_construction_error: None,
            output: Some(output_dto(&output)),
        },
    );
    report.usability = Some(usability_dto);
    report.geometry = Some(geometry_dto);
    report.provenance = Some(provenance_dto);
    report.finite_difference = Some(finite_difference);

    if let Some(aggregate) = matching {
        let input = aggregate.input_compatibility();
        report.observed_provenance_validation = Some(ObservedProvenanceValidationDto {
            status: status_str(aggregate.observed_provenance().status()),
            reasons: aggregate.observed_provenance().reasons().to_vec(),
            limitations: aggregate.observed_provenance().limitations().to_vec(),
            scope: aggregate.observed_provenance().scope(),
        });
        report.aggregate = Some(AggregateDto {
            status: status_str(aggregate.status()),
            case_id: aggregate.case_id().formula(),
            compatible_case_report_count: compatible_count,
            input_compatibility: InputCompatibilityDto {
                status: status_str(input.status()),
                case_id: input.case_id().formula(),
                atom_count_match: input.atom_count_match(),
                element_sequence_match: input.element_sequence_match(),
                atomic_number_sequence_match: input.atomic_number_sequence_match(),
                charge_match: input.charge_match(),
                multiplicity_match: input.multiplicity_match(),
                finite_positions: input.finite_positions(),
                reasons: input.reasons().to_vec(),
                limitations: input.limitations().to_vec(),
                scope: input.scope(),
            },
            output_validation_status: status_str(aggregate.output_validation().status()),
            observed_provenance_status: status_str(aggregate.observed_provenance().status()),
            geometry_validation_status: status_str(aggregate.geometry_validation().status()),
            energy_regression: if aggregate.energy_regression().is_some() {
                "unexpectedly-present"
            } else {
                "not-performed-no-vetted-reference-supplied"
            },
            limitations: aggregate.limitations().to_vec(),
            scope: aggregate.scope(),
        });
    }

    report
}

// ---------------------------------------------------------------------------
// Report assembly
// ---------------------------------------------------------------------------

const BACKEND_SECTION_NOTE: &str = "Probe success is installation/execution evidence only; it is not scientific validation of the backend or of any calculation result.";

fn backend_not_attempted_section(kind: BackendKind) -> BackendSectionDto {
    BackendSectionDto {
        requested: kind.as_str(),
        status: "not-attempted",
        note: BACKEND_SECTION_NOTE,
        descriptor: None,
        error: None,
        validation_numerical_settings: None,
        validation_configuration_note: None,
    }
}

fn backend_error_section(
    kind: BackendKind,
    status: &'static str,
    error: &BackendError,
    configured: Option<&ConfiguredValidationBackend>,
) -> BackendSectionDto {
    BackendSectionDto {
        requested: kind.as_str(),
        status,
        note: BACKEND_SECTION_NOTE,
        descriptor: None,
        error: Some(backend_error_dto(error)),
        validation_numerical_settings: configured.map(|backend| backend.numerical_settings.clone()),
        validation_configuration_note: configured.map(|backend| backend.configuration_note.clone()),
    }
}

fn backend_probed_section(
    kind: BackendKind,
    descriptor: &interactive_qc::backend::BackendDescriptor,
    configured: &ConfiguredValidationBackend,
) -> BackendSectionDto {
    BackendSectionDto {
        requested: kind.as_str(),
        status: "probe-success",
        note: BACKEND_SECTION_NOTE,
        descriptor: Some(BackendDescriptorDto {
            kind: descriptor.kind().as_str(),
            backend_version: descriptor.backend_version().map(str::to_owned),
            method_name: descriptor.method_name().to_owned(),
            method_version: descriptor.method_version().map(str::to_owned),
            executable: descriptor
                .executable()
                .map(|path| path.display().to_string()),
        }),
        error: None,
        validation_numerical_settings: Some(configured.numerical_settings.clone()),
        validation_configuration_note: Some(configured.configuration_note.clone()),
    }
}

/// Assembles the gate-disabled report. This function performs no backend work
/// of any kind and is pure beyond the gate observation input.
fn gate_disabled_report(cli: &Cli, observation: GateObservation) -> HarnessReportDto {
    HarnessReportDto {
        schema_version: HARNESS_SCHEMA_VERSION,
        tool: tool_dto(),
        scope: top_level_scope(),
        limitations: top_level_limitations(cli.backend),
        gate: gate_dto(observation),
        backend: backend_not_attempted_section(cli.backend),
        cases_not_run_reason: Some(format!(
            "the real-backend gate is disabled ({GATE_ENV_VAR} is not exactly `1`), so no backend was discovered or probed and no reference cases were executed"
        )),
        cases: Vec::new(),
        energy_regression: energy_regression_section(),
        finite_difference: finite_difference_section(cli.backend, &[], false, None),
    }
}

/// Runs the gated validation flow: discovery, probe, then per-case
/// single-point calculations and screening. This is the only function in the
/// harness that performs backend discovery/probe/subprocess work, and callers
/// must only invoke it when the gate is enabled.
fn run_gated_validation(cli: &Cli, observation: GateObservation) -> HarnessReportDto {
    let mut cases = Vec::new();
    let mut cases_not_run_reason = None;
    let mut finite_difference_metadata = None;

    // Exactly the requested backend family is discovered and configured; there
    // is never a fallback to the other backend. Validation-specific numerics are
    // captured before type erasure so provenance is not reconstructed from
    // production defaults.
    let backend_section = match discover_validation_backend(cli.backend) {
        Err(error) => {
            cases_not_run_reason = Some(
                "backend discovery or validation numerical configuration failed; no probe was attempted and no reference cases were executed"
                    .to_owned(),
            );
            backend_error_section(cli.backend, "discovery-error", &error, None)
        }
        Ok(configured) => match configured.backend.probe() {
            Err(error) => {
                finite_difference_metadata = Some(configured.finite_difference_metadata.clone());
                cases_not_run_reason = Some(
                        "backend probe failed; the installation is unavailable or broken for this interface and no reference cases were executed"
                            .to_owned(),
                    );
                backend_error_section(cli.backend, "probe-error", &error, Some(&configured))
            }
            Ok(descriptor) => {
                let probed_finite_difference_metadata = configured
                    .finite_difference_metadata
                    .with_probe_identity(&descriptor);
                finite_difference_metadata = Some(probed_finite_difference_metadata.clone());
                let section = backend_probed_section(cli.backend, &descriptor, &configured);
                for case in selected_cases(cli.case) {
                    cases.push(run_case(
                        configured.backend.as_ref(),
                        cli.backend,
                        case,
                        &configured.numerical_settings,
                        &probed_finite_difference_metadata,
                    ));
                }
                section
            }
        },
    };

    HarnessReportDto {
        schema_version: HARNESS_SCHEMA_VERSION,
        tool: tool_dto(),
        scope: top_level_scope(),
        limitations: top_level_limitations(cli.backend),
        gate: gate_dto(observation),
        backend: backend_section,
        cases_not_run_reason,
        energy_regression: energy_regression_section(),
        finite_difference: finite_difference_section(
            cli.backend,
            &cases,
            true,
            finite_difference_metadata.as_ref(),
        ),
        cases,
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn build_report(cli: &Cli, observation: GateObservation) -> HarnessReportDto {
    if observation.enabled() {
        run_gated_validation(cli, observation)
    } else {
        gate_disabled_report(cli, observation)
    }
}

fn main() -> ExitCode {
    // `env::args` panics on non-Unicode input; a validation CLI must report
    // misuse honestly instead of panicking.
    let mut args = Vec::new();
    for (position, argument) in env::args_os().skip(1).enumerate() {
        match argument.into_string() {
            Ok(argument) => args.push(argument),
            Err(_) => {
                let message = tr_args(
                    "validation-harness-error-nonunicode-argument",
                    &interactive_qc::i18n_args!("position" => (position + 1).to_string()),
                );
                let error = tr_args(
                    "validation-harness-error-prefix",
                    &interactive_qc::i18n_args!("message" => message),
                );
                eprintln!("{error}\n\n{}", usage_text());
                return ExitCode::from(EXIT_USAGE);
            }
        }
    }
    let cli = match parse_cli(&args) {
        ParseResult::Help => {
            println!("{}", usage_text());
            return ExitCode::from(EXIT_REPORT_OK);
        }
        ParseResult::Error(message) => {
            let error = tr_args(
                "validation-harness-error-prefix",
                &interactive_qc::i18n_args!("message" => message),
            );
            eprintln!("{error}\n\n{}", usage_text());
            return ExitCode::from(EXIT_USAGE);
        }
        ParseResult::Run(cli) => cli,
    };

    // The gate is evaluated before any backend discovery/probe/subprocess work.
    let observation = observe_gate();
    let report = build_report(&cli, observation);

    let json = match serde_json::to_string_pretty(&report) {
        Ok(json) => json,
        Err(error) => {
            eprintln!(
                "{}",
                tr_args(
                    "validation-harness-error-serialize-report",
                    &interactive_qc::i18n_args!(
                        "json-format" => "JSON",
                        "error" => error.to_string(),
                    ),
                )
            );
            return ExitCode::from(EXIT_INFRASTRUCTURE_FAILURE);
        }
    };

    match &cli.output {
        Some(path) => {
            if let Err(error) = write_text_atomic(path, &format!("{json}\n")) {
                eprintln!(
                    "{}",
                    tr_args(
                        "validation-harness-error-write-report-path",
                        &interactive_qc::i18n_args!(
                            "path" => path.display().to_string(),
                            "error" => error.to_string(),
                        ),
                    )
                );
                return ExitCode::from(EXIT_INFRASTRUCTURE_FAILURE);
            }
        }
        None => {
            let stdout = std::io::stdout();
            let mut handle = stdout.lock();
            if writeln!(handle, "{json}")
                .and_then(|()| handle.flush())
                .is_err()
            {
                eprintln!("{}", tr("validation-harness-error-write-report-stdout"));
                return ExitCode::from(EXIT_INFRASTRUCTURE_FAILURE);
            }
        }
    }

    ExitCode::from(EXIT_REPORT_OK)
}

// ---------------------------------------------------------------------------
// Tests: pure CLI parsing, gate-disabled reporting and request construction
// only. No test ever performs backend discovery, probing or calculation.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use interactive_qc::backend::pyscf::PyscfConfig;
    use interactive_qc::backend::validation::assess_reference_input_compatibility;

    fn parse(tokens: &[&str]) -> ParseResult {
        let args: Vec<String> = tokens.iter().map(|token| (*token).to_owned()).collect();
        parse_cli(&args)
    }

    #[test]
    fn localized_usage_preserves_exact_default_english_operator_text() {
        assert_eq!(
            usage_text(),
            "usage: validation_harness --backend pyscf|xtb [--case all|H2|H2O|CH4|NH3|CO2|H|C|N|O] [--output PATH]\n\nRuns real quantum-backend single-point calculations for the static reference\ncases and writes a structured JSON screening report to stdout or --output PATH.\n\nRequired:\n  --backend pyscf|xtb   backend family to use; exact lowercase; no fallback\n\nOptional:\n  --case all|FORMULA    one reference case formula (exact ASCII, for example\n                        H2, H2O, CH4, NH3, CO2, H, C, N, O) or all (default)\n  --output PATH         write the report to PATH instead of stdout\n  -h, --help            print this help and exit\n\nReal-backend execution is gated: no discovery, probe, or calculation is ever\nperformed unless the environment variable INTERACTIVE_QC_RUN_REAL_BACKEND_VALIDATION\nis exactly `1`. Without the gate a structured gate-disabled report is emitted\nand the exit status is still 0.\n\nInterpretation: probe success, single-point success, finite-difference execution,\nand any screening pass are NOT scientific validation. Energy regression is never\nperformed (no vetted references are supplied). Finite-difference displaced points\nare executed only after the exact environment gate is enabled and then only when\nthe undisplaced point supplies usable analytic-gradient evidence; numerical\nscreening additionally requires complete usable evidence and compliant protocol\nmetadata. xTB uses the owner-approved explicit --acc 0.01 finite-difference\nprotocol metadata; even a protocol-compliant xTB screening pass remains\nprovisional internal-consistency evidence, not scientific validation."
        );
    }

    #[test]
    fn parses_minimal_cli_with_defaults() {
        let result = parse(&["--backend", "pyscf"]);
        assert_eq!(
            result,
            ParseResult::Run(Cli {
                backend: BackendKind::Pyscf,
                case: CaseSelection::All,
                output: None,
            })
        );
    }

    #[test]
    fn parses_equals_forms_case_and_output() {
        let result = parse(&["--backend=xtb", "--case=H2O", "--output", "report.json"]);
        assert_eq!(
            result,
            ParseResult::Run(Cli {
                backend: BackendKind::Xtb,
                case: CaseSelection::One(ReferenceCaseId::H2O),
                output: Some(PathBuf::from("report.json")),
            })
        );
    }

    #[test]
    fn parses_every_case_formula_exactly() {
        for id in ReferenceCaseId::ALL {
            let result = parse(&["--backend", "pyscf", "--case", id.formula()]);
            assert_eq!(
                result,
                ParseResult::Run(Cli {
                    backend: BackendKind::Pyscf,
                    case: CaseSelection::One(id),
                    output: None,
                }),
                "formula {} must parse",
                id.formula()
            );
        }
    }

    #[test]
    fn rejects_missing_backend() {
        match parse(&["--case", "H2"]) {
            ParseResult::Error(message) => assert!(message.contains("--backend is required")),
            other => panic!("expected usage error, got {other:?}"),
        }
    }

    #[test]
    fn rejects_non_exact_backend_spelling() {
        for bad in ["PySCF", "PYSCF", "xtb6", "", "psi4"] {
            match parse(&["--backend", bad]) {
                ParseResult::Error(message) => {
                    assert!(message.contains("invalid backend"), "{message}")
                }
                other => panic!("expected usage error for `{bad}`, got {other:?}"),
            }
        }
    }

    #[test]
    fn rejects_tblite_backend_because_no_tblite_validation_protocol_exists() {
        // `tblite` is an exact canonical backend identifier, so this rejection
        // is not spelling validation: the harness implements owner-approved
        // validation protocols only for exact `pyscf` and `xtb`, and a
        // parseable tblite request must be rejected as invalid rather than
        // silently mapped onto either of those protocols.
        assert_eq!(BackendKind::parse("tblite"), Some(BackendKind::Tblite));
        match parse(&["--backend", "tblite"]) {
            ParseResult::Error(message) => {
                assert!(message.contains("invalid backend"), "{message}");
                assert!(message.contains("tblite"), "{message}");
            }
            other => panic!("expected usage error for `--backend tblite`, got {other:?}"),
        }
        match parse(&["--backend=tblite"]) {
            ParseResult::Error(message) => {
                assert!(message.contains("invalid backend"), "{message}");
                assert!(message.contains("tblite"), "{message}");
            }
            other => panic!("expected usage error for `--backend=tblite`, got {other:?}"),
        }
    }

    #[test]
    fn exact_pyscf_and_xtb_backend_identifiers_remain_accepted() {
        for (identifier, kind) in [("pyscf", BackendKind::Pyscf), ("xtb", BackendKind::Xtb)] {
            assert_eq!(
                parse(&["--backend", identifier]),
                ParseResult::Run(Cli {
                    backend: kind,
                    case: CaseSelection::All,
                    output: None,
                }),
                "exact `{identifier}` must remain an accepted validation backend"
            );
            let equals_form = format!("--backend={identifier}");
            assert_eq!(
                parse(&[equals_form.as_str()]),
                ParseResult::Run(Cli {
                    backend: kind,
                    case: CaseSelection::All,
                    output: None,
                }),
                "exact `{identifier}` must remain accepted in --backend=value form"
            );
        }
    }

    #[test]
    fn rejects_invalid_case_values() {
        for bad in ["h2o", "water", "H2O2", "", "ALL"] {
            match parse(&["--backend", "xtb", "--case", bad]) {
                ParseResult::Error(message) => {
                    assert!(message.contains("invalid case"), "{message}")
                }
                other => panic!("expected usage error for case `{bad}`, got {other:?}"),
            }
        }
    }

    #[test]
    fn rejects_unknown_options_and_positionals() {
        match parse(&["--backend", "pyscf", "--verbose"]) {
            ParseResult::Error(message) => assert!(message.contains("unknown option")),
            other => panic!("expected usage error, got {other:?}"),
        }
        match parse(&["--backend", "pyscf", "H2O"]) {
            ParseResult::Error(message) => assert!(message.contains("positional")),
            other => panic!("expected usage error, got {other:?}"),
        }
    }

    #[test]
    fn rejects_missing_flag_values_and_duplicates() {
        match parse(&["--backend"]) {
            ParseResult::Error(message) => assert!(message.contains("requires a value")),
            other => panic!("expected usage error, got {other:?}"),
        }
        match parse(&["--backend", "pyscf", "--backend", "xtb"]) {
            ParseResult::Error(message) => assert!(message.contains("more than once")),
            other => panic!("expected usage error, got {other:?}"),
        }
        match parse(&["--backend", "pyscf", "--case", "H2", "--case", "H2O"]) {
            ParseResult::Error(message) => assert!(message.contains("more than once")),
            other => panic!("expected usage error, got {other:?}"),
        }
    }

    #[test]
    fn help_is_a_distinct_outcome() {
        assert_eq!(parse(&["--help"]), ParseResult::Help);
        assert_eq!(parse(&["-h"]), ParseResult::Help);
    }

    #[test]
    fn gate_observation_enabled_only_for_exact_one() {
        assert!(GateObservation::ExactlyOne.enabled());
        assert!(!GateObservation::Absent.enabled());
        assert!(!GateObservation::PresentButNotExactlyOne.enabled());
    }

    fn test_cli() -> Cli {
        Cli {
            backend: BackendKind::Pyscf,
            case: CaseSelection::All,
            output: None,
        }
    }

    fn default_pyscf_config() -> PyscfConfig {
        // The paths are configuration identities only. Constructing PyscfConfig
        // is pure and neither discovers nor executes a Python interpreter.
        PyscfConfig::new("python", "pyscf_worker.py")
    }

    fn default_pyscf_numerical_settings() -> PyscfNumericalSettings {
        default_pyscf_config().numerical_settings()
    }

    fn compliant_pyscf_numerical_settings() -> PyscfNumericalSettings {
        default_pyscf_config()
            .with_finite_difference_screening_numerics(
                PYSCF_FD_DFT_GRID_LEVEL_MINIMUM,
                FINITE_DIFFERENCE_SCF_CONV_TOL_UPPER_BOUND,
            )
            .expect(
                "the owner-approved minimum PySCF grid level and maximum SCF tolerance are valid",
            )
            .numerical_settings()
    }

    fn compliant_pyscf_run_context()
    -> (BTreeMap<String, String>, ValidationFiniteDifferenceMetadata) {
        let settings = compliant_pyscf_numerical_settings();
        (
            pyscf_numerical_settings_map(settings),
            ValidationFiniteDifferenceMetadata::Pyscf(pyscf_fd_run_metadata(settings)),
        )
    }

    fn validation_xtb_numerical_settings() -> XtbNumericalSettings {
        // XtbConfig construction is pure; this test never probes or executes xtb.
        apply_xtb_validation_numerics(XtbConfig::new("xtb"))
            .expect("the owner-approved xTB validation numerical settings are representable")
            .numerical_settings()
    }

    fn compliant_xtb_run_context() -> (BTreeMap<String, String>, ValidationFiniteDifferenceMetadata)
    {
        let settings = validation_xtb_numerical_settings();
        (
            xtb_numerical_settings_map(settings),
            ValidationFiniteDifferenceMetadata::Xtb(xtb_fd_run_metadata(
                settings,
                Some(XTB_FINITE_DIFFERENCE_PROTOCOL.backend_version().to_owned()),
                Some(XTB_FINITE_DIFFERENCE_PROTOCOL.method_name().to_owned()),
            )),
        )
    }

    #[test]
    fn gate_disabled_report_explains_gate_and_runs_nothing() {
        for observation in [
            GateObservation::Absent,
            GateObservation::PresentButNotExactlyOne,
        ] {
            let report = gate_disabled_report(&test_cli(), observation);
            assert!(!report.gate.enabled);
            assert_eq!(report.gate.environment_variable, GATE_ENV_VAR);
            assert_eq!(report.backend.status, "not-attempted");
            assert!(report.backend.descriptor.is_none());
            assert!(report.backend.error.is_none());
            assert!(report.cases.is_empty());
            assert!(report.cases_not_run_reason.is_some());
            assert_eq!(report.energy_regression.status, "not-performed");
            assert_eq!(report.finite_difference.status, "not-comparable");
            assert_eq!(report.finite_difference.displaced_points_executed, 0);
        }
    }

    #[test]
    fn gate_disabled_report_serializes_to_json() {
        let report = gate_disabled_report(&test_cli(), GateObservation::Absent);
        let json = serde_json::to_string_pretty(&report).expect("report must serialize");
        assert!(json.contains("INTERACTIVE_QC_RUN_REAL_BACKEND_VALIDATION"));
        assert!(json.contains("\"schema_version\": 3"));
        assert!(json.contains("not-attempted"));
    }

    #[test]
    fn xtb_finite_difference_section_has_xtb_not_pyscf_assessment() {
        let section = finite_difference_section(BackendKind::Xtb, &[], false, None);
        assert_eq!(section.status, "not-comparable");
        assert!(section.pyscf_metadata_assessment.is_none());
        let assessment = section
            .xtb_metadata_assessment
            .expect("xTB metadata assessment must be present");
        assert_eq!(assessment.status, "not-comparable");
        assert!(
            assessment
                .checks
                .iter()
                .all(|check| check.status == "not-comparable"),
            "unknown metadata can never satisfy the xTB finite-difference protocol"
        );
    }

    #[test]
    fn pyscf_finite_difference_metadata_is_not_comparable_with_unknown_metadata() {
        let section = finite_difference_section(BackendKind::Pyscf, &[], false, None);
        assert_eq!(section.status, "not-comparable");
        let assessment = section
            .pyscf_metadata_assessment
            .expect("PySCF metadata assessment must be present");
        assert_eq!(assessment.status, "not-comparable");
        assert!(!assessment.checks.is_empty());
        assert!(
            assessment
                .checks
                .iter()
                .all(|check| check.status == "not-comparable"),
            "unknown metadata can never satisfy the finite-difference protocol"
        );
    }

    #[test]
    fn builds_requests_for_all_nine_cases() {
        assert_eq!(reference_cases().len(), 9);
        for case in reference_cases() {
            let request = build_request(case)
                .unwrap_or_else(|error| panic!("case {} must construct: {error}", case.formula()));
            assert_eq!(request.atoms().len(), case.atom_count());
            assert_eq!(
                request.total_charge_e(),
                case.electronic_state().charge(),
                "charge for {}",
                case.formula()
            );
            assert_eq!(
                request.multiplicity(),
                case.electronic_state().multiplicity(),
                "multiplicity for {}",
                case.formula()
            );
            assert_eq!(
                request.solvation_environment(),
                SolvationEnvironment::GasPhase,
                "reference-case harness requests must remain explicitly gas-phase for {}",
                case.formula()
            );
            for (index, atom) in request.atoms().iter().enumerate() {
                assert_eq!(
                    atom.atom_id().get(),
                    index as u64 + 1,
                    "atom ids must be stable nonzero values in request order"
                );
                assert_eq!(atom.element_symbol(), case.atoms()[index].element_symbol());
                assert_eq!(
                    atom.position_array_angstrom(),
                    case.atoms()[index].position_angstrom()
                );
                let element = element_by_symbol(atom.element_symbol())
                    .expect("reference element symbols exist in the static data");
                assert_eq!(atom.atomic_number(), u16::from(element.atomic_number));
            }
        }
    }

    #[test]
    fn request_dto_serializes_explicit_gas_phase_environment_in_exact_shape() {
        let case = reference_case(ReferenceCaseId::H2);
        let request = build_request(case).expect("H2 request construction succeeds");
        let serialized = serde_json::to_value(request_dto(&request))
            .expect("request DTO serialization must not fail");

        assert_eq!(
            serialized,
            serde_json::json!({
                "atom_count": 2,
                "atom_ids_in_order": [1, 2],
                "elements_in_order": ["H", "H"],
                "positions_angstrom_in_order": [
                    [0.0, 0.0, -0.3705],
                    [0.0, 0.0, 0.3705]
                ],
                "total_charge_e": 0,
                "multiplicity": 1,
                "solvation_environment": "gas_phase",
                "construction_note": "positions are angstroms exactly as tabulated in the static reference case; atom ids are the stable nonzero values 1..=n in reference input order; charge/multiplicity are the case's electronic-state input metadata; solvation_environment is copied exactly from the authoritative request rather than inferred from absent solvent data"
            }),
            "the request artifact must expose the exact closed solvation discriminator rather than relying on absent solvent context"
        );
    }

    #[test]
    fn constructed_requests_are_input_compatible_with_their_case() {
        for case in reference_cases() {
            let request = build_request(case).expect("construction succeeds");
            let compatibility = assess_reference_input_compatibility(&request, case);
            assert_eq!(
                compatibility.status(),
                ValidationStatus::Pass,
                "case {} must be input compatible with itself: {:?}",
                case.formula(),
                compatibility.reasons()
            );
        }
    }

    #[test]
    fn pyscf_provenance_settings_map_copies_default_config_exactly() {
        let config = default_pyscf_config();
        let settings = pyscf_numerical_settings_map(default_pyscf_numerical_settings());
        assert_eq!(
            settings.get("pyscf.dft_grid.level"),
            Some(&config.dft_grid_level().to_string())
        );
        assert_eq!(
            settings.get("pyscf.dft_grid.prune"),
            Some(&config.dft_grid_pruning().pyscf_name().to_owned())
        );
        assert_eq!(
            settings.get("pyscf.dft_grid.grid_response"),
            Some(&config.numerical_settings().dft_grid_response().to_string())
        );
        assert_eq!(
            settings.get("pyscf.scf.max_cycle"),
            Some(&config.scf_max_cycle().to_string())
        );
        assert_eq!(settings.len(), 7);
    }

    #[test]
    fn pyscf_validation_settings_use_compliant_finite_difference_config() {
        let settings = compliant_pyscf_numerical_settings();
        assert_eq!(settings.dft_grid_level(), PYSCF_FD_DFT_GRID_LEVEL_MINIMUM);
        assert_eq!(
            settings.scf_conv_tol_hartree(),
            FINITE_DIFFERENCE_SCF_CONV_TOL_UPPER_BOUND
        );
        assert_eq!(settings.dft_grid_pruning(), PyscfDftGridPruning::None);
        assert!(settings.dft_grid_response());

        let metadata = pyscf_fd_run_metadata(settings);
        let assessment =
            assess_finite_difference_metadata(&metadata, PYSCF_FINITE_DIFFERENCE_PROTOCOL);
        assert_eq!(assessment.status(), ValidationStatus::Pass);
    }

    #[test]
    fn xtb_validation_settings_use_exact_owner_approved_acc() {
        let settings = validation_xtb_numerical_settings();
        assert_eq!(settings.accuracy(), XTB_FINITE_DIFFERENCE_SCC_ACCURACY);
        assert_eq!(settings.accuracy(), 0.01);
        assert_eq!(settings.accuracy().to_string(), "0.01");
        assert!(settings.accuracy_is_explicit());
        assert_eq!(
            settings.parallel_threads(),
            Some(XTB_VALIDATION_PARALLEL_THREADS)
        );
        assert!(settings.electronic_temperature_is_explicit());
    }

    #[test]
    fn energy_regression_section_is_always_not_performed() {
        let section = energy_regression_section();
        assert_eq!(section.status, "not-performed");
        assert_eq!(section.vetted_references_supplied, 0);
        assert!(!section.reasons.is_empty());
    }

    // -------------------------------------------------------------------
    // Command-line parsing: exact acceptance/rejection matrix
    // -------------------------------------------------------------------

    #[test]
    fn parses_case_all_exactly_in_separate_and_inline_forms() {
        let separate = parse(&["--backend", "pyscf", "--case", "all"]);
        assert_eq!(
            separate,
            ParseResult::Run(Cli {
                backend: BackendKind::Pyscf,
                case: CaseSelection::All,
                output: None,
            })
        );
        let inline = parse(&["--backend=xtb", "--case=all"]);
        assert_eq!(
            inline,
            ParseResult::Run(Cli {
                backend: BackendKind::Xtb,
                case: CaseSelection::All,
                output: None,
            })
        );
    }

    #[test]
    fn parse_case_value_is_exact_and_covers_every_formula() {
        assert_eq!(parse_case_value("all"), Some(CaseSelection::All));
        for id in ReferenceCaseId::ALL {
            assert_eq!(parse_case_value(id.formula()), Some(CaseSelection::One(id)));
        }
        // No normalization of any kind: whitespace, case and chemical near-misses
        // are all rejected rather than silently reinterpreted.
        for bad in [" all", "all ", "All", "h", "c", "H2O2", "OH", "N2", ""] {
            assert_eq!(
                parse_case_value(bad),
                None,
                "case value `{bad}` must reject"
            );
        }
    }

    #[test]
    fn rejects_missing_values_for_case_and_output() {
        match parse(&["--backend", "pyscf", "--case"]) {
            ParseResult::Error(message) => {
                assert!(message.contains("--case requires a value"), "{message}")
            }
            other => panic!("expected usage error, got {other:?}"),
        }
        match parse(&["--backend", "pyscf", "--output"]) {
            ParseResult::Error(message) => {
                assert!(message.contains("--output requires a value"), "{message}")
            }
            other => panic!("expected usage error, got {other:?}"),
        }
    }

    #[test]
    fn rejects_duplicate_output() {
        match parse(&[
            "--backend",
            "pyscf",
            "--output",
            "a.json",
            "--output",
            "b.json",
        ]) {
            ParseResult::Error(message) => assert!(message.contains("more than once"), "{message}"),
            other => panic!("expected usage error, got {other:?}"),
        }
        match parse(&["--backend", "pyscf", "--output=a.json", "--output=b.json"]) {
            ParseResult::Error(message) => assert!(message.contains("more than once"), "{message}"),
            other => panic!("expected usage error, got {other:?}"),
        }
    }

    #[test]
    fn rejects_empty_output_path_in_both_forms() {
        match parse(&["--backend", "pyscf", "--output="]) {
            ParseResult::Error(message) => {
                assert!(message.contains("must not be empty"), "{message}")
            }
            other => panic!("expected usage error, got {other:?}"),
        }
        match parse(&["--backend", "pyscf", "--output", ""]) {
            ParseResult::Error(message) => {
                assert!(message.contains("must not be empty"), "{message}")
            }
            other => panic!("expected usage error, got {other:?}"),
        }
    }

    #[test]
    fn rejects_empty_inline_backend_and_case_values() {
        match parse(&["--backend="]) {
            ParseResult::Error(message) => {
                assert!(message.contains("invalid backend"), "{message}")
            }
            other => panic!("expected usage error, got {other:?}"),
        }
        match parse(&["--backend", "xtb", "--case="]) {
            ParseResult::Error(message) => assert!(message.contains("invalid case"), "{message}"),
            other => panic!("expected usage error, got {other:?}"),
        }
    }

    #[test]
    fn rejects_positional_arguments_in_any_position() {
        for tokens in [
            vec!["extra", "--backend", "pyscf"],
            vec!["--backend", "pyscf", "extra"],
            vec!["--case", "H2", "extra", "--backend", "pyscf"],
            vec!["--backend", "pyscf", "--case", "H2", "H2O"],
        ] {
            match parse(&tokens) {
                ParseResult::Error(message) => {
                    assert!(message.contains("positional"), "{message} for {tokens:?}")
                }
                other => panic!("expected usage error for {tokens:?}, got {other:?}"),
            }
        }
    }

    #[test]
    fn single_dash_tokens_are_unknown_options_not_positionals() {
        // `-h` is the only accepted single-dash token; every other dash-prefixed
        // token is an unknown option and must not be misreported as a positional
        // argument. Both classifications remain usage errors with exit code 2.
        match parse(&["--backend", "pyscf", "-x"]) {
            ParseResult::Error(message) => {
                assert!(message.contains("unknown option"), "{message}");
                assert!(!message.contains("positional"), "{message}");
            }
            other => panic!("expected usage error, got {other:?}"),
        }
        match parse(&["--backend", "pyscf", "-help"]) {
            ParseResult::Error(message) => assert!(message.contains("unknown option"), "{message}"),
            other => panic!("expected usage error, got {other:?}"),
        }
        // The bare `-` token is not an option and is reported as positional.
        match parse(&["--backend", "pyscf", "-"]) {
            ParseResult::Error(message) => assert!(message.contains("positional"), "{message}"),
            other => panic!("expected usage error, got {other:?}"),
        }
    }

    #[test]
    fn rejects_backend_values_with_whitespace_or_case_variations() {
        for bad in ["pyscf ", " pyscf", "Pyscf", "XTB", "xtb ", "pyscf,xtb"] {
            match parse(&["--backend", bad]) {
                ParseResult::Error(message) => {
                    assert!(message.contains("invalid backend"), "{message}")
                }
                other => panic!("expected usage error for `{bad}`, got {other:?}"),
            }
        }
    }

    // -------------------------------------------------------------------
    // Case selection and backend-error classification
    // -------------------------------------------------------------------

    #[test]
    fn selected_cases_follow_canonical_order_or_single_case() {
        let all = selected_cases(CaseSelection::All);
        assert_eq!(all.len(), 9);
        for (case, id) in all.iter().zip(ReferenceCaseId::ALL) {
            assert_eq!(
                case.id(),
                id,
                "canonical reference-case order must match ALL"
            );
        }
        for id in ReferenceCaseId::ALL {
            let one = selected_cases(CaseSelection::One(id));
            assert_eq!(one.len(), 1);
            assert_eq!(one[0].id(), id);
        }
    }

    // -------------------------------------------------------------------
    // Case execution against a controllable stub backend. The stub never
    // performs discovery, probing or subprocess work; it only exercises the
    // report assembly logic of run_case itself.
    // -------------------------------------------------------------------

    fn stub_output(atom_count: usize, converged: bool) -> SinglePointOutput {
        // Synthetic test-only metadata strings; no real backend installation is
        // represented or claimed anywhere in these tests.
        SinglePointOutput::new(
            -1.0,
            vec![[0.0; 3]; atom_count],
            None,
            converged,
            Some("stub-backend-1.0".to_owned()),
            "stub-method",
            Some("stub-method-v1".to_owned()),
            Vec::new(),
        )
    }

    fn stub_xtb_protocol_output(atom_count: usize, converged: bool) -> SinglePointOutput {
        // Synthetic numeric evidence, but with identity metadata coherent with
        // the synthetic xTB protocol run metadata supplied by the test. This is
        // still not real xTB execution evidence.
        SinglePointOutput::new(
            -1.0,
            vec![[0.0; 3]; atom_count],
            None,
            converged,
            Some(XTB_FINITE_DIFFERENCE_PROTOCOL.backend_version().to_owned()),
            XTB_FINITE_DIFFERENCE_PROTOCOL.method_name(),
            None,
            Vec::new(),
        )
    }

    struct StubBackend {
        kind: BackendKind,
        result: Result<SinglePointOutput, BackendError>,
    }

    impl QuantumBackend for StubBackend {
        fn kind(&self) -> BackendKind {
            self.kind
        }

        fn probe(&self) -> Result<interactive_qc::backend::BackendDescriptor, BackendError> {
            panic!("run_case never probes the backend")
        }

        fn calculate_single_point(
            &self,
            _request: &SinglePointRequest,
            _cancel: &AtomicBool,
        ) -> Result<SinglePointOutput, BackendError> {
            self.result.clone()
        }
    }

    #[test]
    fn backend_error_classification_covers_every_variant_exactly() {
        let expected: [(BackendError, &str); 9] = [
            (BackendError::Unavailable("x".to_owned()), "unavailable"),
            (
                BackendError::UnsupportedScene("x".to_owned()),
                "unsupported-scene",
            ),
            (BackendError::Process("x".to_owned()), "process"),
            (BackendError::Timeout("x".to_owned()), "timeout"),
            (BackendError::Cancelled, "cancelled"),
            (BackendError::NonConverged("x".to_owned()), "non-converged"),
            (
                BackendError::InvalidOutput("x".to_owned()),
                "invalid-output",
            ),
            (
                BackendError::BackendFailed("x".to_owned()),
                "backend-failed",
            ),
            (BackendError::Adapter("x".to_owned()), "adapter"),
        ];
        let mut classifications = std::collections::BTreeSet::new();
        for (error, classification) in &expected {
            assert_eq!(backend_error_classification(error), *classification);
            assert!(
                classifications.insert(*classification),
                "classification labels must be distinct"
            );
        }
    }

    #[test]
    fn run_case_success_produces_full_honest_report_sections() {
        let case = reference_case(ReferenceCaseId::H2);
        let backend = StubBackend {
            kind: BackendKind::Pyscf,
            result: Ok(stub_output(case.atom_count(), true)),
        };
        let (numerical_settings, finite_difference_metadata) = compliant_pyscf_run_context();
        let report = run_case(
            &backend,
            BackendKind::Pyscf,
            case,
            &numerical_settings,
            &finite_difference_metadata,
        );

        assert_eq!(report.case_id, "H2");
        assert_eq!(report.calculation.status, "success");
        assert!(report.calculation.error.is_none());
        assert!(report.calculation.wall_time_ms.is_some());

        let request = report
            .request
            .expect("request DTO must be present on success");
        assert_eq!(request.atom_count, 2);
        assert_eq!(
            request.elements_in_order,
            vec!["H".to_owned(), "H".to_owned()]
        );
        assert_eq!(request.atom_ids_in_order, vec![1, 2]);
        assert_eq!(request.total_charge_e, 0);
        assert_eq!(request.multiplicity, 1);
        assert_eq!(
            request.solvation_environment,
            SolvationEnvironment::GasPhase
        );

        let usability = report.usability.expect("usability section must be present");
        assert_eq!(usability.status, "pass");
        assert!(usability.converged);
        assert!(usability.shape_and_finite_values_valid);

        let geometry = report.geometry.expect("geometry section must be present");
        assert_eq!(geometry.case_id, "H2");
        assert_eq!(geometry.kind_compatibility, "compatible");
        assert_eq!(
            geometry.observed_geometry_kind,
            "reference input construction"
        );

        let aggregate = report.aggregate.expect("aggregate section must be present");
        assert_eq!(aggregate.case_id, "H2");
        assert_eq!(
            aggregate.compatible_case_report_count, 1,
            "the verbatim construction is compatible with exactly its own case"
        );
        assert_eq!(aggregate.input_compatibility.status, "pass");
        assert!(aggregate.input_compatibility.atom_count_match);
        assert!(aggregate.input_compatibility.element_sequence_match);
        assert!(aggregate.input_compatibility.atomic_number_sequence_match);
        assert!(aggregate.input_compatibility.charge_match);
        assert!(aggregate.input_compatibility.multiplicity_match);
        assert!(aggregate.input_compatibility.finite_positions);
        assert!(
            aggregate
                .input_compatibility
                .limitations
                .iter()
                .any(
                    |limitation| limitation.contains("neutral gas-phase species")
                        && limitation
                            .contains("implicit-solvent requests are therefore not comparable")
                ),
            "case-level input compatibility must retain the explicit gas-phase comparability boundary: {:?}",
            aggregate.input_compatibility.limitations
        );
        assert_eq!(
            aggregate.energy_regression, "not-performed-no-vetted-reference-supplied",
            "energy regression must always be explicitly not performed"
        );
        // The harness never asserts complete numerical settings, so observed
        // provenance is at best a warning and the aggregate can never be an
        // unqualified pass even for a perfect calculation.
        let observed = report
            .observed_provenance_validation
            .expect("observed provenance validation must be present");
        assert_eq!(observed.status, "warning");
        assert_eq!(aggregate.status, "warning");

        let finite_difference = report
            .finite_difference
            .expect("finite-difference evidence section must be present");
        assert_eq!(finite_difference.execution_completion, "complete");
        assert_eq!(finite_difference.planned_evaluation_count, 12);
        assert_eq!(finite_difference.attempted_evaluation_count, 12);
        assert_eq!(finite_difference.successful_evaluation_count, 12);
        assert_eq!(finite_difference.cancelled_evaluation_count, 0);
        assert_eq!(finite_difference.evaluation_rows.len(), 12);
        assert!(
            finite_difference
                .evaluation_rows
                .iter()
                .all(|row| row.execution_state == "success")
        );
        let screening = finite_difference
            .screening
            .expect("compliant PySCF metadata and complete zero-gradient stub evidence must produce a screening row");
        assert_eq!(screening.status, "pass");
        let assessment = finite_difference
            .pyscf_metadata_assessment
            .expect("PySCF metadata assessment must be present");
        assert_eq!(assessment.status, "pass");
    }

    #[test]
    fn run_case_backend_error_reports_exact_classification_without_central_validation_sections() {
        let case = reference_case(ReferenceCaseId::H);
        let (numerical_settings, finite_difference_metadata) = compliant_xtb_run_context();
        for (error, classification) in [
            (
                BackendError::Unavailable("synthetic".to_owned()),
                "unavailable",
            ),
            (BackendError::Timeout("synthetic".to_owned()), "timeout"),
            (
                BackendError::NonConverged("synthetic".to_owned()),
                "non-converged",
            ),
            (
                BackendError::BackendFailed("synthetic".to_owned()),
                "backend-failed",
            ),
        ] {
            let backend = StubBackend {
                kind: BackendKind::Xtb,
                result: Err(error),
            };
            let report = run_case(
                &backend,
                BackendKind::Xtb,
                case,
                &numerical_settings,
                &finite_difference_metadata,
            );
            assert_eq!(report.calculation.status, "error");
            let error_dto = report.calculation.error.expect("error DTO must be present");
            assert_eq!(error_dto.classification, classification);
            assert!(!error_dto.message.is_empty());
            // A failed central calculation is never coerced into a validation
            // outcome, but the finite-difference evidence section remains
            // present with every planned row explicitly not executed.
            assert!(report.calculation.output.is_none());
            assert!(report.usability.is_none());
            assert!(report.geometry.is_none());
            assert!(report.provenance.is_none());
            assert!(report.observed_provenance_validation.is_none());
            assert!(report.aggregate.is_none());
            let finite_difference = report
                .finite_difference
                .expect("finite-difference evidence gaps must be explicit");
            assert_eq!(finite_difference.execution_completion, "not-started");
            assert_eq!(finite_difference.planned_evaluation_count, 6);
            assert_eq!(finite_difference.attempted_evaluation_count, 0);
            assert_eq!(finite_difference.evaluation_rows.len(), 6);
            assert!(
                finite_difference
                    .evaluation_rows
                    .iter()
                    .all(|row| row.execution_state == "not-executed")
            );
            // The request itself is still reported honestly for diagnosis.
            assert!(report.request.is_some());
        }
    }

    #[test]
    fn run_case_nonconverged_output_fails_usability_without_hiding_output() {
        let case = reference_case(ReferenceCaseId::H2O);
        let backend = StubBackend {
            kind: BackendKind::Pyscf,
            result: Ok(stub_output(case.atom_count(), false)),
        };
        let (numerical_settings, finite_difference_metadata) = compliant_pyscf_run_context();
        let report = run_case(
            &backend,
            BackendKind::Pyscf,
            case,
            &numerical_settings,
            &finite_difference_metadata,
        );
        assert_eq!(report.calculation.status, "success");
        let usability = report.usability.expect("usability section must be present");
        assert_eq!(usability.status, "fail");
        assert!(!usability.converged);
        assert!(usability.shape_and_finite_values_valid);
        assert!(
            usability
                .reasons
                .iter()
                .any(|reason| reason.contains("not converged"))
        );
    }

    #[test]
    fn run_case_pyscf_provenance_reports_documented_basis_and_incomplete_settings() {
        let case = reference_case(ReferenceCaseId::H);
        let backend = StubBackend {
            kind: BackendKind::Pyscf,
            result: Ok(stub_output(case.atom_count(), true)),
        };
        let (numerical_settings, finite_difference_metadata) = compliant_pyscf_run_context();
        let report = run_case(
            &backend,
            BackendKind::Pyscf,
            case,
            &numerical_settings,
            &finite_difference_metadata,
        );
        let provenance = report
            .provenance
            .expect("provenance section must be present");
        assert_eq!(provenance.backend_kind, Some("pyscf"));
        assert_eq!(provenance.basis_name.state, "value");
        assert_eq!(provenance.basis_name.value.as_deref(), Some("def2-SVP"));
        assert!(!provenance.numerical_settings_complete);
        assert!(
            provenance
                .numerical_settings
                .contains_key("pyscf.dft_grid.level")
        );
        assert!(
            provenance
                .numerical_settings
                .contains_key("pyscf.dft_grid.prune")
        );
        assert!(provenance.construction_note.contains("NOT complete"));
    }

    #[test]
    fn run_case_xtb_provenance_asserts_no_separate_basis_and_exact_incomplete_settings() {
        let case = reference_case(ReferenceCaseId::H);
        let backend = StubBackend {
            kind: BackendKind::Xtb,
            result: Ok(stub_xtb_protocol_output(case.atom_count(), true)),
        };
        let (numerical_settings, finite_difference_metadata) = compliant_xtb_run_context();
        let report = run_case(
            &backend,
            BackendKind::Xtb,
            case,
            &numerical_settings,
            &finite_difference_metadata,
        );
        let provenance = report
            .provenance
            .expect("provenance section must be present");
        assert_eq!(provenance.backend_kind, Some("xtb"));
        assert_eq!(provenance.basis_name.state, "not-applicable");
        assert_eq!(
            provenance
                .numerical_settings
                .get("xtb.scc_accuracy")
                .map(String::as_str),
            Some("0.01")
        );
        assert_eq!(
            provenance
                .numerical_settings
                .get("xtb.scc_accuracy_explicit")
                .map(String::as_str),
            Some("true")
        );
        assert!(!provenance.numerical_settings_complete);

        let finite_difference = report
            .finite_difference
            .expect("finite-difference evidence section must be present");
        let xtb_metadata = finite_difference
            .xtb_run_metadata
            .expect("xTB-specific run metadata must be present");
        assert_eq!(xtb_metadata.scc_accuracy, Some(0.01));
        assert_eq!(xtb_metadata.scc_accuracy_explicit, Some(true));
        assert_eq!(
            xtb_metadata.backend_version.as_deref(),
            Some(XTB_FINITE_DIFFERENCE_PROTOCOL.backend_version())
        );
        assert_eq!(
            xtb_metadata.method_name.as_deref(),
            Some(XTB_FINITE_DIFFERENCE_PROTOCOL.method_name())
        );
        let assessment = finite_difference
            .xtb_metadata_assessment
            .expect("xTB metadata assessment must be present");
        assert_eq!(assessment.status, "pass");
        let screening = finite_difference
            .screening
            .expect("complete zero-gradient stub evidence with compliant xTB metadata must produce a screening row");
        assert_eq!(screening.status, "pass");
    }

    // -------------------------------------------------------------------
    // Report assembly honesty
    // -------------------------------------------------------------------

    #[test]
    fn gate_disabled_report_states_exact_observation_and_effect() {
        let report = gate_disabled_report(&test_cli(), GateObservation::Absent);
        assert_eq!(report.gate.observed_state, "absent");
        assert!(!report.gate.enabled);
        assert!(
            report.gate.effect.contains(
                "no backend discovery, probe or calculation subprocess work was performed"
            ),
            "the disabled effect must state that no backend work happened: {}",
            report.gate.effect
        );
        let report = gate_disabled_report(&test_cli(), GateObservation::PresentButNotExactlyOne);
        assert_eq!(report.gate.observed_state, "present-but-not-exactly-1");
        assert!(!report.gate.enabled);
    }

    #[test]
    fn gate_disabled_backend_section_requests_exact_backend_only() {
        for (kind, label) in [(BackendKind::Pyscf, "pyscf"), (BackendKind::Xtb, "xtb")] {
            let cli = Cli {
                backend: kind,
                case: CaseSelection::All,
                output: None,
            };
            let report = gate_disabled_report(&cli, GateObservation::Absent);
            assert_eq!(report.backend.requested, label);
            assert_eq!(report.backend.status, "not-attempted");
        }
    }

    #[test]
    fn build_report_with_disabled_gate_runs_no_cases_or_backend_work() {
        for observation in [
            GateObservation::Absent,
            GateObservation::PresentButNotExactlyOne,
        ] {
            let report = build_report(&test_cli(), observation);
            assert!(!report.gate.enabled);
            assert_eq!(report.backend.status, "not-attempted");
            assert!(report.cases.is_empty());
            assert!(report.cases_not_run_reason.is_some());
        }
    }

    #[test]
    fn serialized_report_explicitly_disclaims_scientific_validation_and_unperformed_checks() {
        let report = gate_disabled_report(&test_cli(), GateObservation::Absent);
        let json = serde_json::to_string_pretty(&report).expect("report must serialize");
        assert!(
            json.contains("not scientific validation"),
            "the execution-evidence disclaimer must be explicit in the JSON"
        );
        assert!(
            json.contains("\"not-performed\""),
            "energy regression must be explicitly not-performed in the JSON"
        );
        assert!(
            json.contains("\"not-comparable\""),
            "finite difference must be explicitly not-comparable in the JSON"
        );
        assert!(
            json.contains("explicit gas-phase inputs")
                && json.contains("No solvated validation cases are implemented"),
            "the report must state the gas-phase-only comparability boundary explicitly"
        );
        assert!(json.contains("\"displaced_points_executed\": 0"));
        assert!(json.contains("\"vetted_references_supplied\": 0"));
        assert!(json.contains("\"required_value\": \"1\""));
    }

    #[test]
    fn xtb_finite_difference_section_states_owner_approved_protocol_gate() {
        let (_numerical_settings, finite_difference_metadata) = compliant_xtb_run_context();
        let section = finite_difference_section(
            BackendKind::Xtb,
            &[],
            false,
            Some(&finite_difference_metadata),
        );
        assert!(
            section.reasons.iter().any(|reason| reason
                .contains("exact owner-approved protocol metadata")
                && reason.contains("--acc exactly 0.01")),
            "the xTB finite-difference section must state the exact protocol gate honestly: {:?}",
            section.reasons
        );
        assert!(
            !section.reasons.iter().any(|reason| reason
                .contains("no owner-approved xTB-specific finite-difference protocol")),
            "the stale no-protocol wording must not reappear: {:?}",
            section.reasons
        );
        let assessment = section
            .xtb_metadata_assessment
            .expect("xTB metadata assessment must be present");
        assert_eq!(assessment.status, "pass");
        assert!(
            section
                .limitations
                .iter()
                .any(|limitation| limitation.contains("does not certify force accuracy")),
            "the xTB finite-difference limitations must disclaim force-accuracy certification"
        );
    }

    #[test]
    fn pyscf_finite_difference_section_reports_compliant_metadata_without_numeric_claim() {
        let (_numerical_settings, finite_difference_metadata) = compliant_pyscf_run_context();
        let section = finite_difference_section(
            BackendKind::Pyscf,
            &[],
            false,
            Some(&finite_difference_metadata),
        );
        assert_eq!(
            section.status, "not-comparable",
            "metadata compliance without executed cases is not a numeric screening pass"
        );
        let assessment = section
            .pyscf_metadata_assessment
            .expect("PySCF metadata assessment must be present");
        assert_eq!(assessment.status, "pass");
        assert!(
            assessment.checks.iter().all(|check| check.status == "pass"),
            "the harness must use compliant finite-difference PySCF numerics rather than default grid-level-3 production numerics; check statuses: {:?}",
            assessment
                .checks
                .iter()
                .map(|check| (check.requirement, check.status))
                .collect::<Vec<_>>()
        );
        assert!(
            !section
                .reasons
                .iter()
                .any(|reason| reason.contains("grid level 3") && reason.contains("grid level >= 5")),
            "the stale production-default protocol-gap wording must not reappear: {:?}",
            section.reasons
        );
    }
}
