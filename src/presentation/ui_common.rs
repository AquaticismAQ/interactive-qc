//! Shared, deliberately explicit formatting helpers for presentation panels.
//!
//! The helpers and owned report models in this module centralize wording that
//! must not become less precise as panels are integrated. They perform no
//! scientific inference:
//! unavailable backend support remains unavailable, approximate bond analysis
//! remains approximate, and connectivity-cache freshness is always part of the
//! text shown to a user.

use crate::data::BackendSupport;
use crate::domain::{
    AnalysisConfidence, AnalysisProvenance, BondAnalysisMode, BondAnalysisThresholds, BondOrder,
    CalculationGeneration, ConnectivityStatus, DomainError, UnitlessRatio,
};
use crate::i18n::{tr, tr_args};

/// One-line backend support wording suitable for compact panels.
pub fn backend_support_summary(support: BackendSupport) -> String {
    match support {
        BackendSupport::NotEvaluated { .. } => tr("backend-support-summary-not-evaluated"),
        BackendSupport::Supported { backend } => tr_args(
            "backend-support-summary-supported",
            &crate::i18n_args!("backend" => backend),
        ),
        BackendSupport::Unsupported { backend, .. } => tr_args(
            "backend-support-summary-unsupported",
            &crate::i18n_args!("backend" => backend),
        ),
    }
}

/// Detailed backend support wording, including the recorded reason whenever
/// the data model carries one.
pub fn backend_support_detail(support: BackendSupport) -> String {
    match support {
        BackendSupport::NotEvaluated { reason } => tr_args(
            "backend-support-detail-not-evaluated",
            &crate::i18n_args!("reason" => reason),
        ),
        BackendSupport::Supported { backend } => tr_args(
            "backend-support-detail-supported",
            &crate::i18n_args!("backend" => backend),
        ),
        BackendSupport::Unsupported { backend, reason } => tr_args(
            "backend-support-detail-unsupported",
            &crate::i18n_args!("backend" => backend, "reason" => reason),
        ),
    }
}

/// Short non-color name of a derived-connectivity analysis mode.
pub fn bond_analysis_mode_name(mode: BondAnalysisMode) -> String {
    match mode {
        BondAnalysisMode::Quantum => tr("bond-analysis-mode-quantum-name"),
        BondAnalysisMode::DistanceFallback => tr("bond-analysis-mode-distance-fallback-name"),
    }
}

/// Honest explanatory text for a connectivity-analysis mode.
pub fn bond_analysis_mode_explanation(mode: BondAnalysisMode) -> String {
    match mode {
        BondAnalysisMode::Quantum => tr("bond-analysis-mode-quantum-explanation"),
        BondAnalysisMode::DistanceFallback => {
            tr("bond-analysis-mode-distance-fallback-explanation")
        }
    }
}

/// Human-readable provenance of a bond-analysis result.
pub fn analysis_provenance_text(provenance: &AnalysisProvenance) -> String {
    match provenance {
        AnalysisProvenance::QuantumBackend {
            backend,
            version,
            method,
        } => tr_args(
            "analysis-provenance-quantum-backend",
            &crate::i18n_args!(
                "backend" => backend,
                "version" => version,
                "method" => method,
            ),
        ),
        AnalysisProvenance::DistanceThresholds { radii_source } => tr_args(
            "analysis-provenance-distance-thresholds",
            &crate::i18n_args!("radii-source" => radii_source.as_str()),
        ),
    }
}

/// Human-readable confidence without implying a numeric score where none was
/// supplied.
pub fn analysis_confidence_text(confidence: AnalysisConfidence) -> String {
    match confidence {
        AnalysisConfidence::High => tr("analysis-confidence-high"),
        AnalysisConfidence::Medium => tr("analysis-confidence-medium"),
        AnalysisConfidence::Low => tr("analysis-confidence-low"),
        AnalysisConfidence::Unknown => tr("analysis-confidence-unknown"),
    }
}

/// Explain whether the connectivity cache is current, stale, or absent.
pub fn connectivity_status_text(status: ConnectivityStatus) -> String {
    match status {
        ConnectivityStatus::NeverAnalyzed => tr("connectivity-status-never-analyzed"),
        ConnectivityStatus::Current { generation, mode } => tr_args(
            "connectivity-status-current",
            &crate::i18n_args!(
                "generation" => generation.0.to_string(),
                "mode" => bond_analysis_mode_name(mode),
            ),
        ),
        ConnectivityStatus::Stale {
            generation,
            mode,
            analyzed_revision,
            current_revision,
        } => tr_args(
            "connectivity-status-stale",
            &crate::i18n_args!(
                "generation" => generation.0.to_string(),
                "mode" => bond_analysis_mode_name(mode),
                "analyzed-revision" => analyzed_revision.to_string(),
                "current-revision" => current_revision.to_string(),
            ),
        ),
    }
}

/// Whether connectivity output must not be presented as current analysis.
pub const fn connectivity_is_not_current(status: ConnectivityStatus) -> bool {
    !matches!(status, ConnectivityStatus::Current { .. })
}

/// Constructs validated connectivity hysteresis thresholds from scalar control
/// values.
///
/// This helper deliberately accepts independent scalar copies rather than a
/// shell/widget type. Scalar validation is performed in parameter order before
/// the hysteresis-ordering invariants are checked by [`BondAnalysisThresholds`].
/// The returned values parameterize approximate derived-connectivity analysis;
/// they are not authoritative chemical bond-type criteria.
pub fn bond_analysis_thresholds_from_scalars(
    quantum_formation_order: f64,
    quantum_removal_order: f64,
    distance_formation_ratio: f64,
    distance_removal_ratio: f64,
) -> Result<BondAnalysisThresholds, DomainError> {
    let quantum_formation_order = BondOrder::new(quantum_formation_order)?;
    let quantum_removal_order = BondOrder::new(quantum_removal_order)?;
    let distance_formation_ratio = UnitlessRatio::new(distance_formation_ratio)?;
    let distance_removal_ratio = UnitlessRatio::new(distance_removal_ratio)?;
    BondAnalysisThresholds::new(
        quantum_formation_order,
        quantum_removal_order,
        distance_formation_ratio,
        distance_removal_ratio,
    )
}

/// Owned input facts for a complete derived-connectivity currentness judgment.
///
/// Every field is a scalar or `Copy` domain value. In particular, this type
/// does not borrow or name application-shell, session, scene, widget, or
/// display-cache types; integration code copies the facts into this struct at
/// the boundary. `connectivity_status` supplies the structural-revision state
/// and the cached generation/mode. `cached_thresholds` should be copied from
/// the analyzed connectivity cache metadata, while `active_thresholds`,
/// `active_mode`, and `current_generation` describe the presently active
/// analysis inputs.
///
/// `ConnectivityStatus::NeverAnalyzed` means there is no analyzed cache whose
/// generation, mode, or thresholds can meaningfully be compared, so evaluation
/// reports only [`ConnectivityNonCurrentCause::NeverAnalyzed`] for that status.
/// For `Current` or `Stale`, missing cached thresholds are conservative
/// evidence of a threshold mismatch because exact equality cannot be
/// established.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ConnectivityCurrentnessInput {
    /// Domain connectivity-cache status copied from the scene.
    pub connectivity_status: ConnectivityStatus,
    /// Current calculation generation owned by the calculation coordinator.
    pub current_generation: CalculationGeneration,
    /// Currently active approximate bond-analysis mode.
    pub active_mode: BondAnalysisMode,
    /// Exact hysteresis thresholds recorded by the analyzed cache, if present.
    pub cached_thresholds: Option<BondAnalysisThresholds>,
    /// Exact hysteresis thresholds currently configured for analysis.
    pub active_thresholds: BondAnalysisThresholds,
}

impl ConnectivityCurrentnessInput {
    /// Constructs an owned currentness input from explicit value copies.
    pub const fn new(
        connectivity_status: ConnectivityStatus,
        current_generation: CalculationGeneration,
        active_mode: BondAnalysisMode,
        cached_thresholds: Option<BondAnalysisThresholds>,
        active_thresholds: BondAnalysisThresholds,
    ) -> Self {
        Self {
            connectivity_status,
            current_generation,
            active_mode,
            cached_thresholds,
            active_thresholds,
        }
    }
}

/// One machine-readable reason derived connectivity is not current.
///
/// Variants carry the exact compared values rather than a lossy boolean or a
/// preformatted string. [`ConnectivityCurrentnessReport`] emits causes in the
/// canonical order in which the variants are declared here:
/// never-analyzed, structural revision, generation, mode, then thresholds.
/// `NeverAnalyzed` is the only cache-absence cause and is not combined with
/// cache-metadata comparisons; the remaining causes can occur simultaneously.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ConnectivityNonCurrentCause {
    /// No connectivity analysis has ever been committed.
    NeverAnalyzed,
    /// The cache describes a different authoritative structure revision.
    StructuralRevisionMismatch {
        /// Structure revision described by the cache.
        analyzed_revision: u64,
        /// Current authoritative structure revision.
        current_revision: u64,
    },
    /// The cache generation differs from the current calculation generation.
    GenerationMismatch {
        /// Generation recorded in the cache.
        cached_generation: CalculationGeneration,
        /// Current calculation generation.
        current_generation: CalculationGeneration,
    },
    /// The cache was computed in a different approximate analysis mode.
    ModeMismatch {
        /// Mode recorded in the cache.
        cached_mode: BondAnalysisMode,
        /// Currently active analysis mode.
        active_mode: BondAnalysisMode,
    },
    /// The cache thresholds are missing or differ from the active thresholds.
    ThresholdMismatch {
        /// Exact thresholds recorded in the cache, or `None` when absent.
        cached_thresholds: Option<BondAnalysisThresholds>,
        /// Exact currently active thresholds.
        active_thresholds: BondAnalysisThresholds,
    },
}

impl ConnectivityNonCurrentCause {
    /// Canonical zero-based ordering index used in structured reports.
    pub const fn canonical_order(self) -> u8 {
        match self {
            Self::NeverAnalyzed => 0,
            Self::StructuralRevisionMismatch { .. } => 1,
            Self::GenerationMismatch { .. } => 2,
            Self::ModeMismatch { .. } => 3,
            Self::ThresholdMismatch { .. } => 4,
        }
    }
}

fn connectivity_thresholds_text(thresholds: BondAnalysisThresholds) -> String {
    tr_args(
        "connectivity-thresholds-text",
        &crate::i18n_args!(
            "quantum-formation-order" => thresholds.quantum_formation_order().value().to_string(),
            "quantum-removal-order" => thresholds.quantum_removal_order().value().to_string(),
            "distance-formation-ratio" => thresholds.distance_formation_ratio().value().to_string(),
            "distance-removal-ratio" => thresholds.distance_removal_ratio().value().to_string(),
        ),
    )
}

/// Exact user-visible wording for one non-currentness cause.
///
/// The wording is deliberately lower-case and punctuation-free so it can be
/// joined into [`ConnectivityCurrentnessReport::summary`]. It describes cache
/// metadata only and does not infer the presence or absence of chemical bonds.
pub fn connectivity_non_current_cause_text(cause: ConnectivityNonCurrentCause) -> String {
    match cause {
        ConnectivityNonCurrentCause::NeverAnalyzed => tr("connectivity-cause-never-analyzed"),
        ConnectivityNonCurrentCause::StructuralRevisionMismatch {
            analyzed_revision,
            current_revision,
        } => tr_args(
            "connectivity-cause-structural-revision-mismatch",
            &crate::i18n_args!(
                "analyzed-revision" => analyzed_revision.to_string(),
                "current-revision" => current_revision.to_string(),
            ),
        ),
        ConnectivityNonCurrentCause::GenerationMismatch {
            cached_generation,
            current_generation,
        } => tr_args(
            "connectivity-cause-generation-mismatch",
            &crate::i18n_args!(
                "cached-generation" => cached_generation.0.to_string(),
                "current-generation" => current_generation.0.to_string(),
            ),
        ),
        ConnectivityNonCurrentCause::ModeMismatch {
            cached_mode,
            active_mode,
        } => tr_args(
            "connectivity-cause-mode-mismatch",
            &crate::i18n_args!(
                "cached-mode" => bond_analysis_mode_name(cached_mode),
                "active-mode" => bond_analysis_mode_name(active_mode),
            ),
        ),
        ConnectivityNonCurrentCause::ThresholdMismatch {
            cached_thresholds: Some(cached_thresholds),
            active_thresholds,
        } => tr_args(
            "connectivity-cause-threshold-mismatch",
            &crate::i18n_args!(
                "cached-thresholds" => connectivity_thresholds_text(cached_thresholds),
                "active-thresholds" => connectivity_thresholds_text(active_thresholds),
            ),
        ),
        ConnectivityNonCurrentCause::ThresholdMismatch {
            cached_thresholds: None,
            active_thresholds,
        } => tr_args(
            "connectivity-cause-thresholds-missing",
            &crate::i18n_args!(
                "active-thresholds" => connectivity_thresholds_text(active_thresholds),
            ),
        ),
    }
}

fn push_generation_and_mode_causes(
    causes: &mut Vec<ConnectivityNonCurrentCause>,
    cached_generation: CalculationGeneration,
    current_generation: CalculationGeneration,
    cached_mode: BondAnalysisMode,
    active_mode: BondAnalysisMode,
) {
    if cached_generation != current_generation {
        causes.push(ConnectivityNonCurrentCause::GenerationMismatch {
            cached_generation,
            current_generation,
        });
    }
    if cached_mode != active_mode {
        causes.push(ConnectivityNonCurrentCause::ModeMismatch {
            cached_mode,
            active_mode,
        });
    }
}

/// Complete structured currentness judgment for a derived-connectivity cache.
///
/// The report preserves the owned input facts and the full simultaneous cause
/// list. `causes()` is empty exactly when the cache may be presented as current
/// approximate analysis. It is never a certification of authoritative chemistry:
/// even a current cache remains approximate derived analysis with the limits of
/// its mode, provenance, confidence, and source data.
#[derive(Clone, Debug, PartialEq)]
pub struct ConnectivityCurrentnessReport {
    input: ConnectivityCurrentnessInput,
    causes: Vec<ConnectivityNonCurrentCause>,
}

impl ConnectivityCurrentnessReport {
    /// Evaluates all applicable currentness causes in deterministic order.
    ///
    /// Structural status, generation, mode, and thresholds are all evaluated;
    /// evaluation intentionally does not stop at the first mismatch. For a
    /// stale cache this can therefore report a structural-revision mismatch at
    /// the same time as generation, mode, and threshold mismatches. Missing
    /// cached thresholds in an analyzed cache are treated as a threshold
    /// mismatch because exact equality cannot be established.
    pub fn evaluate(input: ConnectivityCurrentnessInput) -> Self {
        let mut causes = Vec::new();
        match input.connectivity_status {
            ConnectivityStatus::NeverAnalyzed => {
                causes.push(ConnectivityNonCurrentCause::NeverAnalyzed);
            }
            ConnectivityStatus::Current { generation, mode } => {
                push_generation_and_mode_causes(
                    &mut causes,
                    generation,
                    input.current_generation,
                    mode,
                    input.active_mode,
                );
            }
            ConnectivityStatus::Stale {
                generation,
                mode,
                analyzed_revision,
                current_revision,
            } => {
                // The `Stale` variant itself certifies a structural mismatch;
                // pushing it even for malformed equal numbers keeps the report
                // conservative while preserving the exact supplied values.
                causes.push(ConnectivityNonCurrentCause::StructuralRevisionMismatch {
                    analyzed_revision,
                    current_revision,
                });
                push_generation_and_mode_causes(
                    &mut causes,
                    generation,
                    input.current_generation,
                    mode,
                    input.active_mode,
                );
            }
        }
        if !matches!(input.connectivity_status, ConnectivityStatus::NeverAnalyzed)
            && input.cached_thresholds != Some(input.active_thresholds)
        {
            causes.push(ConnectivityNonCurrentCause::ThresholdMismatch {
                cached_thresholds: input.cached_thresholds,
                active_thresholds: input.active_thresholds,
            });
        }
        Self { input, causes }
    }

    /// Owned input facts from which this report was evaluated.
    pub const fn input(&self) -> ConnectivityCurrentnessInput {
        self.input
    }

    /// Whether every currentness aspect matched simultaneously.
    pub fn is_current(&self) -> bool {
        self.causes.is_empty()
    }

    /// Exact simultaneous causes in deterministic canonical order.
    pub fn causes(&self) -> &[ConnectivityNonCurrentCause] {
        &self.causes
    }

    /// Stable user-visible summary of the complete currentness judgment.
    ///
    /// The summary never upgrades approximate derived connectivity into
    /// authoritative chemistry. Non-current summaries include every applicable
    /// cause in canonical order rather than only the first cause encountered.
    pub fn summary(&self) -> String {
        if self.is_current() {
            return tr_args(
                "connectivity-currentness-summary-current",
                &crate::i18n_args!(
                    "generation" => self.input.current_generation.0.to_string(),
                    "mode" => bond_analysis_mode_name(self.input.active_mode),
                ),
            );
        }
        let reasons = self
            .causes
            .iter()
            .copied()
            .map(connectivity_non_current_cause_text)
            .collect::<Vec<_>>()
            .join("; ");
        tr_args(
            "connectivity-currentness-summary-not-current",
            &crate::i18n_args!("reasons" => reasons),
        )
    }
}

/// Convenience function for evaluating connectivity currentness.
pub fn evaluate_connectivity_currentness(
    input: ConnectivityCurrentnessInput,
) -> ConnectivityCurrentnessReport {
    ConnectivityCurrentnessReport::evaluate(input)
}

/// Format integer input charge in units of elementary charge with an explicit
/// positive sign. This is bookkeeping formatting only; it does not turn the
/// number into a calculated partial charge.
pub fn format_input_charge_e(charge: i128) -> String {
    let charge_text = if charge > 0 {
        format!("+{charge}")
    } else {
        charge.to_string()
    };
    tr_args(
        "input-charge-in-elementary-charges",
        &crate::i18n_args!("charge" => charge_text, "unit" => "e"),
    )
}

/// Format a count with a singular/plural noun in plain language.
pub fn format_count(count: usize, singular: impl AsRef<str>, plural: impl AsRef<str>) -> String {
    let noun = if count == 1 {
        singular.as_ref()
    } else {
        plural.as_ref()
    };
    tr_args(
        "count-with-noun",
        &crate::i18n_args!("count" => count.to_string(), "noun" => noun),
    )
}

/// Compact finite-number formatting for editable scientific controls. Rust's
/// `Display` representation is used so the round-tripped value is not padded
/// with misleading significant zeros.
pub fn format_finite_compact(value: f64) -> String {
    debug_assert!(value.is_finite());
    value.to_string()
}

/// Exact fixed six-decimal formatting of a quantum bond-order value.
///
/// This is the single formatting policy for exact order readouts: the bond
/// inspector's order row and the viewport bond-order labels both use it, so
/// the same approximate backend-reported value is textually identical in
/// every panel. Fixed decimals are deliberate — a compact representation
/// would silently change precision with magnitude, and the trailing zeros are
/// honest about the readout's exactness rather than misleading. The value
/// remains approximate backend analysis output; the formatting never upgrades
/// it to authoritative bonding or an integer bond classification.
pub fn format_bond_order_value(order: BondOrder) -> String {
    format!("{:.6}", order.value())
}

/// Aggregates per-object rendering skip diagnostics into one honest
/// user-visible notice, or returns `None` when nothing was skipped.
///
/// Every skipped object must already have been recorded in `diagnostics` with
/// its exact reason by the renderer. The notice never implies that missing
/// geometry is evidence of absent atoms or absent bonding: a skip is an
/// invariant violation or a representability limit, never a chemical finding.
/// At most two exact reasons are inlined so compact panels stay readable; the
/// remainder is referenced to the log, where every skip is emitted
/// individually.
pub fn render_skip_notice(diagnostics: &[String]) -> Option<String> {
    if diagnostics.is_empty() {
        return None;
    }
    let count = diagnostics.len();
    let objects = if count == 1 {
        tr("render-skip-object-singular")
    } else {
        tr("render-skip-object-plural")
    };
    let detail = diagnostics
        .iter()
        .take(2)
        .cloned()
        .collect::<Vec<_>>()
        .join("; ");
    let remaining = count.saturating_sub(2);
    let suffix = if remaining > 0 {
        tr_args(
            "render-skip-further-skips-suffix",
            &crate::i18n_args!("remaining" => remaining.to_string()),
        )
    } else {
        String::new()
    };
    Some(tr_args(
        "render-skip-notice",
        &crate::i18n_args!(
            "count" => count.to_string(),
            "objects" => objects,
            "detail" => detail,
            "suffix" => suffix,
        ),
    ))
}

/// Whether an undo/redo control may be enabled for the current session state.
///
/// The session rejects structural-history application once committed simulation
/// time is nonzero: undo/redo never rewinds the monotonic simulation clock, and
/// applying an older structural state at the current time coordinate would mix
/// incompatible time coordinates. Enabling the control in that state would
/// produce a guaranteed rejection, so honest controls are disabled in advance
/// with [`undo_redo_disabled_explanation`] instead.
pub fn undo_redo_control_enabled(history_available: bool, simulation_time_fs: f64) -> bool {
    history_available && simulation_time_fs == 0.0
}

/// Hover explanation attached to a disabled undo/redo control.
///
/// The no-history wording takes precedence because the session reports the
/// empty-history domain error before its time gate is even consulted. When
/// history exists but the committed clock is nonzero, the explanation states
/// the exact time coordinate and why the operation is structurally unavailable
/// rather than pretending the button would have worked.
pub fn undo_redo_disabled_explanation(
    history_available: bool,
    simulation_time_fs: f64,
    redo: bool,
) -> String {
    if !history_available {
        return if redo {
            tr("undo-redo-no-redo-history")
        } else {
            tr("undo-redo-no-undo-history")
        };
    }
    let operation = if redo {
        tr("operation-redo")
    } else {
        tr("operation-undo")
    };
    tr_args(
        "undo-redo-unavailable-nonzero-time",
        &crate::i18n_args!(
            "operation" => operation,
            "simulation-time" => simulation_time_fs.to_string(),
            "unit" => "fs",
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::NO_BACKEND_EVALUATED_REASON;

    #[test]
    fn not_evaluated_backend_reason_is_preserved() {
        let detail = backend_support_detail(BackendSupport::NotEvaluated {
            reason: NO_BACKEND_EVALUATED_REASON,
        });
        assert!(detail.contains("not evaluated"));
        assert!(detail.contains(NO_BACKEND_EVALUATED_REASON));
    }

    #[test]
    fn bond_order_value_formatting_is_fixed_six_decimal_and_exact() {
        assert_eq!(
            format_bond_order_value(BondOrder::new(1.5).expect("valid test bond order")),
            "1.500000"
        );
        assert_eq!(
            format_bond_order_value(BondOrder::new(0.75).expect("valid test bond order")),
            "0.750000"
        );
        assert_eq!(
            format_bond_order_value(BondOrder::new(0.3000004).expect("valid test bond order")),
            "0.300000",
            "six-decimal rounding is stable and never widens or narrows with magnitude"
        );
        assert_eq!(
            format_bond_order_value(BondOrder::new(12.3456789).expect("valid test bond order")),
            "12.345679",
            "orders above one format with the same fixed precision"
        );
    }

    #[test]
    fn connectivity_staleness_is_explicit() {
        let stale = ConnectivityStatus::Stale {
            generation: CalculationGeneration(7),
            mode: BondAnalysisMode::DistanceFallback,
            analyzed_revision: 2,
            current_revision: 5,
        };
        let text = connectivity_status_text(stale);
        assert!(text.contains("stale"));
        assert!(text.contains("distance-threshold fallback"));
        assert!(connectivity_is_not_current(stale));
    }

    fn changed_thresholds() -> BondAnalysisThresholds {
        bond_analysis_thresholds_from_scalars(0.35, 0.2, 1.1, 1.4)
            .expect("changed test thresholds should satisfy hysteresis ordering")
    }

    fn currentness_input(
        status: ConnectivityStatus,
        cached_thresholds: Option<BondAnalysisThresholds>,
    ) -> ConnectivityCurrentnessInput {
        ConnectivityCurrentnessInput::new(
            status,
            CalculationGeneration(9),
            BondAnalysisMode::Quantum,
            cached_thresholds,
            BondAnalysisThresholds::default(),
        )
    }

    #[test]
    fn currentness_current_case_has_no_causes_and_exact_summary() {
        let input = currentness_input(
            ConnectivityStatus::Current {
                generation: CalculationGeneration(9),
                mode: BondAnalysisMode::Quantum,
            },
            Some(BondAnalysisThresholds::default()),
        );
        let report = ConnectivityCurrentnessReport::evaluate(input);
        assert!(report.is_current());
        assert!(report.causes().is_empty());
        assert_eq!(report.input(), input);
        assert_eq!(
            report.summary(),
            "Derived connectivity cache is current for calculation generation 9 in quantum bond-order mode with matching structure revision and hysteresis thresholds. It remains approximate analysis output, not authoritative chemistry."
        );
        assert_eq!(evaluate_connectivity_currentness(input), report);
    }

    #[test]
    fn currentness_reports_never_analyzed_as_its_only_cause() {
        let report = ConnectivityCurrentnessReport::evaluate(currentness_input(
            ConnectivityStatus::NeverAnalyzed,
            None,
        ));
        assert!(!report.is_current());
        assert_eq!(
            report.causes(),
            [ConnectivityNonCurrentCause::NeverAnalyzed].as_slice()
        );
        assert_eq!(
            report.causes()[0].canonical_order(),
            0,
            "never-analyzed is the first canonical cause kind"
        );
        assert_eq!(
            report.summary(),
            "Derived connectivity cache must not be presented as current approximate analysis because connectivity has never been analyzed. Derived connectivity is approximate analysis output, not authoritative chemistry; hidden or omitted derived connectivity is not evidence of absent bonding."
        );
    }

    #[test]
    fn currentness_reports_individual_structural_revision_mismatch_with_data() {
        let report = ConnectivityCurrentnessReport::evaluate(currentness_input(
            ConnectivityStatus::Stale {
                generation: CalculationGeneration(9),
                mode: BondAnalysisMode::Quantum,
                analyzed_revision: 4,
                current_revision: 7,
            },
            Some(BondAnalysisThresholds::default()),
        ));
        assert!(!report.is_current());
        assert_eq!(
            report.causes(),
            [ConnectivityNonCurrentCause::StructuralRevisionMismatch {
                analyzed_revision: 4,
                current_revision: 7,
            }]
            .as_slice()
        );
        assert_eq!(
            report.summary(),
            "Derived connectivity cache must not be presented as current approximate analysis because the cached connectivity describes structure revision 4 but the authoritative structure revision is 7. Derived connectivity is approximate analysis output, not authoritative chemistry; hidden or omitted derived connectivity is not evidence of absent bonding."
        );
    }

    #[test]
    fn currentness_reports_individual_generation_mismatch_with_data() {
        let report = ConnectivityCurrentnessReport::evaluate(currentness_input(
            ConnectivityStatus::Current {
                generation: CalculationGeneration(8),
                mode: BondAnalysisMode::Quantum,
            },
            Some(BondAnalysisThresholds::default()),
        ));
        assert_eq!(
            report.causes(),
            [ConnectivityNonCurrentCause::GenerationMismatch {
                cached_generation: CalculationGeneration(8),
                current_generation: CalculationGeneration(9),
            }]
            .as_slice()
        );
        assert_eq!(
            report.summary(),
            "Derived connectivity cache must not be presented as current approximate analysis because the cached calculation generation is 8 but the current calculation generation is 9. Derived connectivity is approximate analysis output, not authoritative chemistry; hidden or omitted derived connectivity is not evidence of absent bonding."
        );
    }

    #[test]
    fn currentness_reports_individual_mode_mismatch_with_data() {
        let report = ConnectivityCurrentnessReport::evaluate(currentness_input(
            ConnectivityStatus::Current {
                generation: CalculationGeneration(9),
                mode: BondAnalysisMode::DistanceFallback,
            },
            Some(BondAnalysisThresholds::default()),
        ));
        assert_eq!(
            report.causes(),
            [ConnectivityNonCurrentCause::ModeMismatch {
                cached_mode: BondAnalysisMode::DistanceFallback,
                active_mode: BondAnalysisMode::Quantum,
            }]
            .as_slice()
        );
        assert_eq!(
            report.summary(),
            "Derived connectivity cache must not be presented as current approximate analysis because the cached analysis mode is distance-threshold fallback rather than the active analysis mode quantum bond-order mode, so the cache configuration is not the active analysis configuration. Derived connectivity is approximate analysis output, not authoritative chemistry; hidden or omitted derived connectivity is not evidence of absent bonding."
        );
    }

    #[test]
    fn currentness_reports_individual_threshold_mismatch_with_exact_values() {
        let report = ConnectivityCurrentnessReport::evaluate(currentness_input(
            ConnectivityStatus::Current {
                generation: CalculationGeneration(9),
                mode: BondAnalysisMode::Quantum,
            },
            Some(changed_thresholds()),
        ));
        assert_eq!(
            report.causes(),
            [ConnectivityNonCurrentCause::ThresholdMismatch {
                cached_thresholds: Some(changed_thresholds()),
                active_thresholds: BondAnalysisThresholds::default(),
            }]
            .as_slice()
        );
        assert_eq!(
            report.summary(),
            "Derived connectivity cache must not be presented as current approximate analysis because the cached hysteresis thresholds (quantum formation order 0.35, quantum removal order 0.2, distance formation ratio 1.1, distance removal ratio 1.4) are superseded bond-analysis thresholds that do not match the active hysteresis thresholds (quantum formation order 0.3, quantum removal order 0.25, distance formation ratio 1.2, distance removal ratio 1.3). Derived connectivity is approximate analysis output, not authoritative chemistry; hidden or omitted derived connectivity is not evidence of absent bonding."
        );
    }

    #[test]
    fn currentness_reports_missing_cached_thresholds_as_threshold_mismatch() {
        let report = ConnectivityCurrentnessReport::evaluate(currentness_input(
            ConnectivityStatus::Current {
                generation: CalculationGeneration(9),
                mode: BondAnalysisMode::Quantum,
            },
            None,
        ));
        assert_eq!(
            report.causes(),
            [ConnectivityNonCurrentCause::ThresholdMismatch {
                cached_thresholds: None,
                active_thresholds: BondAnalysisThresholds::default(),
            }]
            .as_slice()
        );
        assert_eq!(
            report.summary(),
            "Derived connectivity cache must not be presented as current approximate analysis because the cached hysteresis thresholds are missing, so exact equality with the active hysteresis thresholds (quantum formation order 0.3, quantum removal order 0.25, distance formation ratio 1.2, distance removal ratio 1.3) cannot be established. Derived connectivity is approximate analysis output, not authoritative chemistry; hidden or omitted derived connectivity is not evidence of absent bonding."
        );
    }

    #[test]
    fn currentness_reports_simultaneous_causes_in_canonical_order() {
        let report = ConnectivityCurrentnessReport::evaluate(currentness_input(
            ConnectivityStatus::Stale {
                generation: CalculationGeneration(5),
                mode: BondAnalysisMode::DistanceFallback,
                analyzed_revision: 2,
                current_revision: 8,
            },
            Some(changed_thresholds()),
        ));
        assert!(!report.is_current());
        assert_eq!(
            report.causes(),
            [
                ConnectivityNonCurrentCause::StructuralRevisionMismatch {
                    analyzed_revision: 2,
                    current_revision: 8,
                },
                ConnectivityNonCurrentCause::GenerationMismatch {
                    cached_generation: CalculationGeneration(5),
                    current_generation: CalculationGeneration(9),
                },
                ConnectivityNonCurrentCause::ModeMismatch {
                    cached_mode: BondAnalysisMode::DistanceFallback,
                    active_mode: BondAnalysisMode::Quantum,
                },
                ConnectivityNonCurrentCause::ThresholdMismatch {
                    cached_thresholds: Some(changed_thresholds()),
                    active_thresholds: BondAnalysisThresholds::default(),
                },
            ]
            .as_slice()
        );
        let ordering = report
            .causes()
            .iter()
            .copied()
            .map(ConnectivityNonCurrentCause::canonical_order)
            .collect::<Vec<_>>();
        assert_eq!(ordering, vec![1, 2, 3, 4]);
        assert_eq!(
            report.summary(),
            "Derived connectivity cache must not be presented as current approximate analysis because the cached connectivity describes structure revision 2 but the authoritative structure revision is 8; the cached calculation generation is 5 but the current calculation generation is 9; the cached analysis mode is distance-threshold fallback rather than the active analysis mode quantum bond-order mode, so the cache configuration is not the active analysis configuration; the cached hysteresis thresholds (quantum formation order 0.35, quantum removal order 0.2, distance formation ratio 1.1, distance removal ratio 1.4) are superseded bond-analysis thresholds that do not match the active hysteresis thresholds (quantum formation order 0.3, quantum removal order 0.25, distance formation ratio 1.2, distance removal ratio 1.3). Derived connectivity is approximate analysis output, not authoritative chemistry; hidden or omitted derived connectivity is not evidence of absent bonding."
        );
    }

    #[test]
    fn current_structural_status_can_still_have_simultaneous_configuration_causes() {
        let report = ConnectivityCurrentnessReport::evaluate(currentness_input(
            ConnectivityStatus::Current {
                generation: CalculationGeneration(5),
                mode: BondAnalysisMode::DistanceFallback,
            },
            Some(changed_thresholds()),
        ));
        assert_eq!(
            report.causes(),
            [
                ConnectivityNonCurrentCause::GenerationMismatch {
                    cached_generation: CalculationGeneration(5),
                    current_generation: CalculationGeneration(9),
                },
                ConnectivityNonCurrentCause::ModeMismatch {
                    cached_mode: BondAnalysisMode::DistanceFallback,
                    active_mode: BondAnalysisMode::Quantum,
                },
                ConnectivityNonCurrentCause::ThresholdMismatch {
                    cached_thresholds: Some(changed_thresholds()),
                    active_thresholds: BondAnalysisThresholds::default(),
                },
            ]
            .as_slice(),
            "structural freshness must not hide simultaneous generation, mode, and threshold mismatches"
        );
        let ordering = report
            .causes()
            .iter()
            .copied()
            .map(ConnectivityNonCurrentCause::canonical_order)
            .collect::<Vec<_>>();
        assert_eq!(ordering, vec![2, 3, 4]);
    }

    #[test]
    fn currentness_threshold_comparison_detects_each_single_field_difference() {
        let single_field_changes = [
            bond_analysis_thresholds_from_scalars(0.31, 0.25, 1.2, 1.3)
                .expect("valid quantum formation change"),
            bond_analysis_thresholds_from_scalars(0.3, 0.24, 1.2, 1.3)
                .expect("valid quantum removal change"),
            bond_analysis_thresholds_from_scalars(0.3, 0.25, 1.19, 1.3)
                .expect("valid distance formation change"),
            bond_analysis_thresholds_from_scalars(0.3, 0.25, 1.2, 1.31)
                .expect("valid distance removal change"),
        ];
        for cached in single_field_changes {
            let report = ConnectivityCurrentnessReport::evaluate(currentness_input(
                ConnectivityStatus::Current {
                    generation: CalculationGeneration(9),
                    mode: BondAnalysisMode::Quantum,
                },
                Some(cached),
            ));
            assert_eq!(
                report.causes(),
                [ConnectivityNonCurrentCause::ThresholdMismatch {
                    cached_thresholds: Some(cached),
                    active_thresholds: BondAnalysisThresholds::default(),
                }]
                .as_slice(),
                "one differing threshold field must be enough to defeat exact currentness"
            );
        }
    }

    #[test]
    fn currentness_cause_text_is_exact_for_every_cause_kind() {
        assert_eq!(
            connectivity_non_current_cause_text(ConnectivityNonCurrentCause::NeverAnalyzed),
            "connectivity has never been analyzed"
        );
        assert_eq!(
            connectivity_non_current_cause_text(
                ConnectivityNonCurrentCause::StructuralRevisionMismatch {
                    analyzed_revision: 1,
                    current_revision: 3,
                }
            ),
            "the cached connectivity describes structure revision 1 but the authoritative structure revision is 3"
        );
        assert_eq!(
            connectivity_non_current_cause_text(ConnectivityNonCurrentCause::GenerationMismatch {
                cached_generation: CalculationGeneration(4),
                current_generation: CalculationGeneration(6),
            }),
            "the cached calculation generation is 4 but the current calculation generation is 6"
        );
        assert_eq!(
            connectivity_non_current_cause_text(ConnectivityNonCurrentCause::ModeMismatch {
                cached_mode: BondAnalysisMode::Quantum,
                active_mode: BondAnalysisMode::DistanceFallback,
            }),
            "the cached analysis mode is quantum bond-order mode rather than the active analysis mode distance-threshold fallback, so the cache configuration is not the active analysis configuration"
        );
        assert_eq!(
            connectivity_non_current_cause_text(ConnectivityNonCurrentCause::ThresholdMismatch {
                cached_thresholds: Some(BondAnalysisThresholds::default()),
                active_thresholds: changed_thresholds(),
            }),
            "the cached hysteresis thresholds (quantum formation order 0.3, quantum removal order 0.25, distance formation ratio 1.2, distance removal ratio 1.3) are superseded bond-analysis thresholds that do not match the active hysteresis thresholds (quantum formation order 0.35, quantum removal order 0.2, distance formation ratio 1.1, distance removal ratio 1.4)"
        );
    }

    #[test]
    fn scalar_threshold_validation_accepts_defaults_and_strict_lower_boundaries() {
        let defaults = bond_analysis_thresholds_from_scalars(0.3, 0.25, 1.2, 1.3)
            .expect("binding default scalar values should validate");
        assert_eq!(defaults, BondAnalysisThresholds::default());

        let boundary = bond_analysis_thresholds_from_scalars(
            f64::MIN_POSITIVE,
            0.0,
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE * 2.0,
        )
        .expect("strictly ordered finite lower-boundary values should validate");
        assert_eq!(
            boundary.quantum_formation_order().value(),
            f64::MIN_POSITIVE
        );
        assert_eq!(boundary.quantum_removal_order().value(), 0.0);
        assert_eq!(
            boundary.distance_formation_ratio().value(),
            f64::MIN_POSITIVE
        );
        assert_eq!(
            boundary.distance_removal_ratio().value(),
            f64::MIN_POSITIVE * 2.0
        );
    }

    #[test]
    fn scalar_threshold_validation_rejects_non_finite_or_out_of_range_values() {
        assert!(matches!(
            bond_analysis_thresholds_from_scalars(f64::NAN, 0.25, 1.2, 1.3),
            Err(DomainError::NonFinite {
                field: "bond order"
            })
        ));
        assert!(matches!(
            bond_analysis_thresholds_from_scalars(f64::INFINITY, 0.25, 1.2, 1.3),
            Err(DomainError::NonFinite {
                field: "bond order"
            })
        ));
        assert!(matches!(
            bond_analysis_thresholds_from_scalars(0.3, -0.1, 1.2, 1.3),
            Err(DomainError::Negative {
                field: "bond order"
            })
        ));
        assert!(matches!(
            bond_analysis_thresholds_from_scalars(0.3, 0.25, 0.0, 1.3),
            Err(DomainError::NonPositive {
                field: "dimensionless ratio"
            })
        ));
        assert!(matches!(
            bond_analysis_thresholds_from_scalars(0.3, 0.25, 1.2, -1.3),
            Err(DomainError::NonPositive {
                field: "dimensionless ratio"
            })
        ));
        assert!(matches!(
            bond_analysis_thresholds_from_scalars(0.3, 0.25, f64::NAN, 1.3),
            Err(DomainError::NonFinite {
                field: "dimensionless ratio"
            })
        ));
    }

    #[test]
    fn scalar_threshold_validation_rejects_equal_or_inverted_hysteresis_edges() {
        for (formation, removal) in [(0.3, 0.3), (0.25, 0.3)] {
            assert!(
                matches!(
                    bond_analysis_thresholds_from_scalars(formation, removal, 1.2, 1.3),
                    Err(DomainError::InvalidQuantumThresholds)
                ),
                "quantum removal {removal} must be strictly below formation {formation}"
            );
        }
        for (formation, removal) in [(1.2, 1.2), (1.3, 1.2)] {
            assert!(
                matches!(
                    bond_analysis_thresholds_from_scalars(0.3, 0.25, formation, removal),
                    Err(DomainError::InvalidDistanceThresholds)
                ),
                "distance removal {removal} must be strictly above formation {formation}"
            );
        }
    }

    #[test]
    fn scalar_threshold_validation_validates_scalars_before_hysteresis_ordering() {
        assert!(
            matches!(
                bond_analysis_thresholds_from_scalars(0.25, 0.3, f64::NAN, 1.3),
                Err(DomainError::NonFinite {
                    field: "dimensionless ratio"
                })
            ),
            "scalar validation is deterministic and precedes ordering validation"
        );
    }

    #[test]
    fn input_charge_format_has_explicit_sign_and_units() {
        assert_eq!(format_input_charge_e(2), "+2 e");
        assert_eq!(format_input_charge_e(0), "0 e");
        assert_eq!(format_input_charge_e(-1), "-1 e");
    }

    #[test]
    fn undo_redo_gate_requires_history_and_exactly_zero_time() {
        assert!(!undo_redo_control_enabled(false, 0.0));
        assert!(undo_redo_control_enabled(true, 0.0));
        assert!(!undo_redo_control_enabled(true, 0.5));
        // `-0.0` compares equal to `0.0` in IEEE arithmetic, matching the
        // session's own zero-time gate exactly.
        assert!(undo_redo_control_enabled(true, -0.0));
        assert!(!undo_redo_control_enabled(true, f64::MIN_POSITIVE));
    }

    #[test]
    fn undo_redo_disabled_explanation_prefers_missing_history_then_exact_time() {
        let no_undo = undo_redo_disabled_explanation(false, 12.5, false);
        assert!(no_undo.contains("no authoritative edit to undo"));
        assert!(!no_undo.contains("12.5"));
        let no_redo = undo_redo_disabled_explanation(false, 0.0, true);
        assert!(no_redo.contains("no undone authoritative edit to redo"));

        let undo_at_time = undo_redo_disabled_explanation(true, 12.5, false);
        assert!(undo_at_time.contains("Undo is unavailable"));
        assert!(undo_at_time.contains("12.5 fs"));
        assert!(undo_at_time.contains("never rewinds"));
        assert!(undo_at_time.contains("retained, not discarded"));
        let redo_at_time = undo_redo_disabled_explanation(true, 3.0, true);
        assert!(redo_at_time.contains("Redo is unavailable"));
    }

    #[test]
    fn render_skip_notice_is_absent_when_nothing_was_skipped() {
        assert_eq!(render_skip_notice(&[]), None);
    }

    #[test]
    fn render_skip_notice_single_skip_uses_singular_and_exact_reason() {
        let notice = render_skip_notice(&[
            "derived bond 4 was not rendered: endpoint atom 9 is absent from the authoritative scene"
                .to_owned(),
        ])
        .expect("one skip must produce a notice");
        assert!(notice.contains("1 object"), "{notice}");
        assert!(!notice.contains("objects"), "{notice}");
        assert!(notice.contains("endpoint atom 9 is absent"), "{notice}");
        assert!(notice.contains("not evidence of absent"), "{notice}");
        assert!(!notice.contains("further skip"), "{notice}");
    }

    #[test]
    fn render_skip_notice_truncates_after_two_reasons() {
        let diagnostics = vec![
            "first exact reason".to_owned(),
            "second exact reason".to_owned(),
            "third exact reason".to_owned(),
        ];
        let notice = render_skip_notice(&diagnostics).expect("skips must produce a notice");
        assert!(notice.contains("3 objects"), "{notice}");
        assert!(notice.contains("first exact reason"), "{notice}");
        assert!(notice.contains("second exact reason"), "{notice}");
        assert!(!notice.contains("third exact reason"), "{notice}");
        assert!(notice.contains("1 further skip"), "{notice}");
    }
}
