//! Conversion from validated backend bond-order output to domain connectivity input.
//!
//! This module is an adapter boundary only. It does not calculate bond orders,
//! does not clamp or otherwise rewrite negative backend values, and does not
//! make derived connectivity authoritative. Dense matrices are complete
//! per-pair evidence. Sparse reports contain only explicitly printed pairs;
//! omitted sparse pairs are never materialized as zero, and conversion first
//! proves that the report's signed omission upper bound cannot alter the
//! configured hysteresis decision.
//!
//! Negative entries cannot be represented by the domain's non-negative
//! [`BondOrder`] type; because any negative value is necessarily below every
//! valid hysteresis threshold, the pair is omitted from the positive-observation
//! list and an explicit diagnostic is emitted instead of silently rewriting the
//! value to zero.

use std::fmt;

use crate::backend::{BackendKind, BondOrderEvidence, SinglePointOutput, SinglePointRequest};
use crate::domain::{
    AnalysisConfidence, AnalysisProvenance, BondAnalysisThresholds, BondEndpoints, BondOrder,
    DomainError, QuantumBondOrderObservation,
};
use crate::i18n::{tr, tr_args};

/// Quantum connectivity input with complete provenance and conversion diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantumConnectivityInput {
    provenance: AnalysisProvenance,
    observations: Vec<QuantumBondOrderObservation>,
    diagnostics: Vec<String>,
    sparse_omission_upper_bound: Option<f64>,
}

impl QuantumConnectivityInput {
    /// Provenance required by the domain connectivity cache.
    pub fn provenance(&self) -> &AnalysisProvenance {
        &self.provenance
    }

    /// Non-negative pair observations in deterministic upper-triangular input order.
    pub fn observations(&self) -> &[QuantumBondOrderObservation] {
        &self.observations
    }

    /// Explicit conversion caveats, such as omitted negative backend entries.
    pub fn diagnostics(&self) -> &[String] {
        &self.diagnostics
    }

    /// Signed upper bound applicable to pairs omitted from sparse backend
    /// evidence. `None` means the evidence was dense, so every off-diagonal pair
    /// had an explicit value. This is never a magnitude bound and never evidence
    /// that omitted values are zero.
    pub const fn sparse_omission_upper_bound(&self) -> Option<f64> {
        self.sparse_omission_upper_bound
    }
}

/// Errors converting backend output into connectivity observations/provenance.
#[derive(Clone, Debug, PartialEq)]
pub enum QuantumConnectivityInputError {
    /// The backend did not report usable bond-order evidence for this calculation.
    MissingBondOrderEvidence {
        /// Exact backend diagnostic, or an explicit statement that none was reported.
        detail: String,
    },
    /// Sparse evidence is mathematically incompatible with the configured
    /// hysteresis thresholds because omitted values may affect removal.
    SparseEvidenceIncompatibleWithThresholds {
        /// Signed upper bound for omitted sparse pairs.
        omission_upper_bound: f64,
        /// Configured removal threshold.
        removal_threshold: f64,
    },
    /// Required provenance was absent or empty. Missing provenance must not be invented.
    MissingProvenance {
        /// Missing metadata field.
        field: &'static str,
    },
    /// Numeric output failed shape/finiteness validation.
    InvalidOutput(String),
    /// The matrix is not symmetric in the strict representation supplied by the backend.
    AsymmetricBondOrderMatrix {
        /// First row index.
        first: usize,
        /// Second column index.
        second: usize,
        /// Value at `(first, second)`.
        first_value: f64,
        /// Value at `(second, first)`.
        second_value: f64,
    },
    /// Stable atom mapping could not be represented as a domain endpoint pair.
    InvalidAtomMapping(DomainError),
    /// Quantum provenance could not be constructed from non-empty backend metadata.
    InvalidProvenance(DomainError),
}

impl fmt::Display for QuantumConnectivityInputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::MissingBondOrderEvidence { detail } => tr_args(
                "connectivity-error-missing-bond-order-evidence",
                &crate::i18n_args!("detail" => detail.as_str()),
            ),
            Self::SparseEvidenceIncompatibleWithThresholds {
                omission_upper_bound,
                removal_threshold,
            } => tr_args(
                "connectivity-error-sparse-evidence-incompatible-with-thresholds",
                &crate::i18n_args!(
                    "omission-upper-bound" => omission_upper_bound.to_string(),
                    "removal-threshold" => removal_threshold.to_string(),
                ),
            ),
            Self::MissingProvenance { field } => tr_args(
                "connectivity-error-missing-provenance",
                &crate::i18n_args!("field" => *field),
            ),
            Self::InvalidOutput(detail) => tr_args(
                "connectivity-error-invalid-output",
                &crate::i18n_args!("detail" => detail.as_str()),
            ),
            Self::AsymmetricBondOrderMatrix {
                first,
                second,
                first_value,
                second_value,
            } => tr_args(
                "connectivity-error-asymmetric-bond-order-matrix",
                &crate::i18n_args!(
                    "first" => first.to_string(),
                    "second" => second.to_string(),
                    "first-value" => first_value.to_string(),
                    "second-value" => second_value.to_string(),
                ),
            ),
            Self::InvalidAtomMapping(source) => {
                let source = source.to_string();
                tr_args(
                    "connectivity-error-invalid-atom-mapping",
                    &crate::i18n_args!("detail" => source),
                )
            }
            Self::InvalidProvenance(source) => {
                let source = source.to_string();
                tr_args(
                    "connectivity-error-invalid-provenance",
                    &crate::i18n_args!("detail" => source),
                )
            }
        };
        f.write_str(&text)
    }
}

impl std::error::Error for QuantumConnectivityInputError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidAtomMapping(source) | Self::InvalidProvenance(source) => Some(source),
            _ => None,
        }
    }
}

fn missing_bond_order_detail(output: &SinglePointOutput) -> String {
    output
        .diagnostics()
        .iter()
        .find(|diagnostic| {
            let lowercase = diagnostic.to_ascii_lowercase();
            lowercase.contains("bond order")
                || lowercase.contains("bond-order")
                || lowercase.contains("wbo")
                || lowercase.contains("mayer")
        })
        .cloned()
        .unwrap_or_else(|| tr("connectivity-diagnostic-missing-bond-order-explanation-absent"))
}

fn append_pair_observation(
    request: &SinglePointRequest,
    first: usize,
    second: usize,
    value: f64,
    observations: &mut Vec<QuantumBondOrderObservation>,
    diagnostics: &mut Vec<String>,
) -> Result<(), QuantumConnectivityInputError> {
    let endpoints = BondEndpoints::new(
        request.atoms()[first].atom_id(),
        request.atoms()[second].atom_id(),
    )
    .map_err(QuantumConnectivityInputError::InvalidAtomMapping)?;
    match BondOrder::new(value) {
        Ok(order) => observations.push(QuantumBondOrderObservation {
            endpoints,
            order,
            confidence: AnalysisConfidence::Unknown,
        }),
        Err(DomainError::Negative {
            field: "bond order",
        }) => diagnostics.push(tr_args(
            "connectivity-diagnostic-negative-bond-order",
            &crate::i18n_args!(
                "value" => value.to_string(),
                "first" => first.to_string(),
                "second" => second.to_string(),
            ),
        )),
        Err(error) => {
            return Err(QuantumConnectivityInputError::InvalidOutput(tr_args(
                "connectivity-error-invalid-bond-order-at-indices",
                &crate::i18n_args!(
                    "first" => first.to_string(),
                    "second" => second.to_string(),
                    "detail" => error.to_string(),
                ),
            )));
        }
    }
    Ok(())
}

/// Converts one validated single-point result into observations suitable for
/// [`crate::session::SessionState::update_quantum_connectivity`].
///
/// The backend kind is supplied by the adapter/runtime because the output value
/// deliberately does not canonicalize backend identity itself. Dense matrix rows
/// and columns are interpreted strictly in request atom order. Sparse evidence
/// is already strict upper-triangular request-order evidence; omitted sparse
/// pairs are never materialized as zero.
///
/// Hysteresis thresholds are part of conversion validation. If a sparse report's
/// signed omission upper bound is not strictly below the removal threshold, an
/// omitted pair could affect whether a previously present bond is removed. In
/// that case conversion fails honestly instead of guessing. The formation
/// threshold need not be checked separately because domain validation requires
/// it to be strictly greater than the removal threshold.
///
/// Provenance is part of the conversion result. If the backend does not provide
/// a non-empty exact version and method name, this function returns an error
/// rather than inventing metadata or producing an unprovenanced cache.
pub fn quantum_connectivity_input_from_single_point(
    backend_kind: BackendKind,
    request: &SinglePointRequest,
    output: &SinglePointOutput,
    thresholds: &BondAnalysisThresholds,
) -> Result<QuantumConnectivityInput, QuantumConnectivityInputError> {
    output
        .validate_for_atom_count(request.atoms().len())
        .map_err(|error| QuantumConnectivityInputError::InvalidOutput(error.to_string()))?;

    let Some(evidence) = output.bond_order_evidence() else {
        return Err(QuantumConnectivityInputError::MissingBondOrderEvidence {
            detail: missing_bond_order_detail(output),
        });
    };

    let backend_version = output
        .backend_version()
        .filter(|version| !version.trim().is_empty())
        .ok_or(QuantumConnectivityInputError::MissingProvenance {
            field: "backend version",
        })?;
    if output.method_name().trim().is_empty() {
        return Err(QuantumConnectivityInputError::MissingProvenance {
            field: "method name",
        });
    }
    let method = match output
        .method_version()
        .filter(|value| !value.trim().is_empty())
    {
        Some(method_version) => {
            format!("{} (method version {method_version})", output.method_name())
        }
        None => output.method_name().to_owned(),
    };
    let provenance =
        AnalysisProvenance::quantum_backend(backend_kind.as_str(), backend_version, method)
            .map_err(QuantumConnectivityInputError::InvalidProvenance)?;

    let atom_count = request.atoms().len();
    let mut observations = Vec::new();
    let mut diagnostics = Vec::new();
    let mut sparse_omission_upper_bound = None;

    match evidence {
        BondOrderEvidence::DenseMatrix(matrix) => {
            for (first, row) in matrix.iter().enumerate() {
                for (second, first_value) in row.iter().copied().enumerate().skip(first + 1) {
                    let second_value = matrix[second][first];
                    // Defense in depth: output validation above already rejects
                    // asymmetry as invalid backend output, so this branch should
                    // be unreachable. Retain the exact check because conversion
                    // consumes only the upper triangle and must never choose one.
                    if first_value != second_value {
                        return Err(QuantumConnectivityInputError::AsymmetricBondOrderMatrix {
                            first,
                            second,
                            first_value,
                            second_value,
                        });
                    }
                    append_pair_observation(
                        request,
                        first,
                        second,
                        first_value,
                        &mut observations,
                        &mut diagnostics,
                    )?;
                }
            }
        }
        BondOrderEvidence::SparseUpperTriangle(report) => {
            let omission_upper_bound = report.omission_upper_bound();
            let removal_threshold = thresholds.quantum_removal_order().value();
            if removal_threshold <= omission_upper_bound {
                return Err(
                    QuantumConnectivityInputError::SparseEvidenceIncompatibleWithThresholds {
                        omission_upper_bound,
                        removal_threshold,
                    },
                );
            }
            sparse_omission_upper_bound = Some(omission_upper_bound);

            let total_pair_count = atom_count
                .checked_mul(atom_count.saturating_sub(1))
                .map(|product| product / 2)
                .ok_or_else(|| {
                    QuantumConnectivityInputError::InvalidOutput(tr(
                        "connectivity-error-pair-count-overflow",
                    ))
                })?;
            if report.entries().len() < total_pair_count {
                diagnostics.push(tr_args(
                    "connectivity-diagnostic-sparse-partial-pairs",
                    &crate::i18n_args!(
                        "printed-pairs" => report.entries().len().to_string(),
                        "total-pairs" => total_pair_count.to_string(),
                        "omission-upper-bound" => omission_upper_bound.to_string(),
                        "removal-threshold" => removal_threshold.to_string(),
                    ),
                ));
            } else {
                diagnostics.push(tr_args(
                    "connectivity-diagnostic-sparse-all-pairs",
                    &crate::i18n_args!("total-pairs" => total_pair_count.to_string()),
                ));
            }

            for entry in report.entries() {
                append_pair_observation(
                    request,
                    entry.first_index(),
                    entry.second_index(),
                    entry.value(),
                    &mut observations,
                    &mut diagnostics,
                )?;
            }
        }
    }

    Ok(QuantumConnectivityInput {
        provenance,
        observations,
        diagnostics,
        sparse_omission_upper_bound,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{BackendGeometryAtom, SparseBondOrderEntry, SparseBondOrderReport};
    use crate::domain::{AtomId, Position, UnitlessRatio};

    fn atom_id(raw: u64) -> AtomId {
        AtomId::new(raw).expect("nonzero test atom ID")
    }

    fn position(x: f64) -> Position {
        Position::new(x, 0.0, 0.0).expect("finite test position")
    }

    fn request_two_atoms() -> SinglePointRequest {
        SinglePointRequest::new(
            vec![
                BackendGeometryAtom::new(atom_id(7), 1, "H", position(0.0)),
                BackendGeometryAtom::new(atom_id(11), 1, "H", position(0.74)),
            ],
            0,
            1,
        )
    }

    fn request_three_atoms() -> SinglePointRequest {
        SinglePointRequest::new(
            vec![
                BackendGeometryAtom::new(atom_id(7), 8, "O", position(0.0)),
                BackendGeometryAtom::new(atom_id(11), 1, "H", position(0.9)),
                BackendGeometryAtom::new(atom_id(13), 1, "H", position(-0.9)),
            ],
            0,
            1,
        )
    }

    fn output_with_matrix(matrix: Option<Vec<Vec<f64>>>) -> SinglePointOutput {
        SinglePointOutput::new(
            -1.0,
            vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            matrix.map(BondOrderEvidence::DenseMatrix),
            true,
            Some("test-backend 1.0".to_owned()),
            "test-method",
            Some("method-v1".to_owned()),
            Vec::new(),
        )
    }

    fn convert(
        kind: BackendKind,
        request: &SinglePointRequest,
        output: &SinglePointOutput,
    ) -> Result<QuantumConnectivityInput, QuantumConnectivityInputError> {
        quantum_connectivity_input_from_single_point(
            kind,
            request,
            output,
            &BondAnalysisThresholds::default(),
        )
    }

    fn output_with_sparse_entries(
        atom_count: usize,
        entries: Vec<SparseBondOrderEntry>,
    ) -> SinglePointOutput {
        let report = SparseBondOrderReport::new(entries, 0.1).expect("valid test sparse report");
        SinglePointOutput::new(
            -1.0,
            vec![[0.0, 0.0, 0.0]; atom_count],
            Some(BondOrderEvidence::SparseUpperTriangle(report)),
            true,
            Some("test-backend 1.0".to_owned()),
            "test-method",
            Some("method-v1".to_owned()),
            Vec::new(),
        )
    }

    fn sparse_entry(first: usize, second: usize, value: f64) -> SparseBondOrderEntry {
        SparseBondOrderEntry::new(first, second, value).expect("valid test sparse entry")
    }

    #[test]
    fn conversion_maps_upper_triangle_to_noncontiguous_stable_atom_ids() {
        let request = request_two_atoms();
        let output = output_with_matrix(Some(vec![vec![0.0, 1.0], vec![1.0, 0.0]]));

        let input =
            convert(BackendKind::Xtb, &request, &output).expect("valid matrix should convert");

        assert_eq!(input.observations().len(), 1);
        let observation = input.observations()[0];
        assert_eq!(observation.endpoints.first(), atom_id(7));
        assert_eq!(observation.endpoints.second(), atom_id(11));
        assert_eq!(observation.order.value(), 1.0);
        assert_eq!(observation.confidence, AnalysisConfidence::Unknown);
        assert!(input.diagnostics().is_empty());
    }

    #[test]
    fn conversion_uses_exact_backend_kind_and_complete_method_provenance() {
        let request = request_two_atoms();
        let output = output_with_matrix(Some(vec![vec![0.0, 0.4], vec![0.4, 0.0]]));

        let input =
            convert(BackendKind::Pyscf, &request, &output).expect("valid output should convert");

        assert_eq!(
            input.provenance(),
            &AnalysisProvenance::QuantumBackend {
                backend: "pyscf".to_owned(),
                version: "test-backend 1.0".to_owned(),
                method: "test-method (method version method-v1)".to_owned(),
            }
        );
    }

    #[test]
    fn missing_matrix_is_an_explicit_unavailable_state() {
        let request = request_two_atoms();
        let output = output_with_matrix(None);

        assert!(matches!(
            convert(BackendKind::Xtb, &request, &output),
            Err(QuantumConnectivityInputError::MissingBondOrderEvidence { detail })
                if detail.contains("no diagnostic explaining the absence")
        ));
    }

    #[test]
    fn missing_backend_version_is_not_invented() {
        let request = request_two_atoms();
        let mut output = output_with_matrix(Some(vec![vec![0.0, 0.4], vec![0.4, 0.0]]));
        output = SinglePointOutput::new(
            output.energy_hartree(),
            output.gradient_hartree_per_bohr().to_vec(),
            output
                .bond_order_matrix()
                .map(|matrix| BondOrderEvidence::DenseMatrix(matrix.to_vec())),
            output.converged(),
            Some(" ".to_owned()),
            output.method_name(),
            output.method_version().map(str::to_owned),
            output.diagnostics().to_vec(),
        );

        assert_eq!(
            convert(BackendKind::Xtb, &request, &output),
            Err(QuantumConnectivityInputError::MissingProvenance {
                field: "backend version"
            })
        );
    }

    #[test]
    fn negative_entries_are_omitted_with_diagnostic_not_clamped() {
        let request = request_two_atoms();
        let output = output_with_matrix(Some(vec![vec![0.0, -0.01], vec![-0.01, 0.0]]));

        let input = convert(BackendKind::Xtb, &request, &output)
            .expect("a negative pair cannot bond and should not invalidate unrelated output");

        assert!(input.observations().is_empty());
        assert_eq!(input.diagnostics().len(), 1);
        assert!(input.diagnostics()[0].contains("negative bond order"));
        assert!(input.diagnostics()[0].contains("rather than clamped"));
    }

    #[test]
    fn asymmetric_matrix_is_invalid_backend_output_before_conversion() {
        let request = request_two_atoms();
        let output = output_with_matrix(Some(vec![vec![0.0, 0.5], vec![0.4, 0.0]]));

        assert!(matches!(
            convert(BackendKind::Xtb, &request, &output),
            Err(QuantumConnectivityInputError::InvalidOutput(message))
                if message.contains("asymmetric at indices (0, 1)")
        ));
    }

    #[test]
    fn malformed_output_shape_is_rejected_before_conversion() {
        let request = request_two_atoms();
        let output = SinglePointOutput::new(
            -1.0,
            vec![[0.0, 0.0, 0.0]],
            Some(BondOrderEvidence::DenseMatrix(vec![
                vec![0.0, 0.4],
                vec![0.4, 0.0],
            ])),
            true,
            Some("test-backend 1.0".to_owned()),
            "test-method",
            None,
            Vec::new(),
        );

        assert!(matches!(
            convert(BackendKind::Xtb, &request, &output),
            Err(QuantumConnectivityInputError::InvalidOutput(message))
                if message.contains("gradient has 1 rows")
        ));
    }

    #[test]
    fn sparse_printed_pairs_convert_without_materializing_omitted_pairs() {
        let request = request_three_atoms();
        let output = output_with_sparse_entries(
            request.atoms().len(),
            vec![sparse_entry(0, 1, 0.8), sparse_entry(0, 2, 0.7)],
        );

        let input = convert(BackendKind::Xtb, &request, &output)
            .expect("compatible sparse evidence should convert printed pairs exactly");

        assert_eq!(input.observations().len(), 2);
        assert!(
            !input.observations().iter().any(|observation| {
                let endpoints = observation.endpoints;
                (endpoints.first() == atom_id(11) && endpoints.second() == atom_id(13))
                    || (endpoints.first() == atom_id(13) && endpoints.second() == atom_id(11))
            }),
            "the omitted H-H pair must not be materialized as a zero observation"
        );
        assert_eq!(input.sparse_omission_upper_bound(), Some(0.1));
        assert!(
            input
                .diagnostics()
                .iter()
                .any(|line| line.contains("printed 2/3 off-diagonal pairs"))
        );
        assert!(
            input
                .diagnostics()
                .iter()
                .any(|line| line.contains("were not treated as zero"))
        );
    }

    #[test]
    fn complete_sparse_report_is_explicitly_complete_not_dense_zero_fill() {
        let request = request_two_atoms();
        let output = output_with_sparse_entries(2, vec![sparse_entry(0, 1, 1.0)]);

        let input = convert(BackendKind::Xtb, &request, &output)
            .expect("complete sparse evidence should convert");

        assert_eq!(input.observations().len(), 1);
        assert_eq!(input.sparse_omission_upper_bound(), Some(0.1));
        assert!(
            input
                .diagnostics()
                .iter()
                .any(|line| line.contains("printed all 1/1 off-diagonal pairs"))
        );
    }

    #[test]
    fn sparse_report_at_or_below_removal_threshold_is_rejected() {
        let request = request_two_atoms();
        let output = output_with_sparse_entries(2, vec![sparse_entry(0, 1, 1.0)]);
        for removal in [0.1, 0.05] {
            let thresholds = BondAnalysisThresholds::new(
                BondOrder::new(0.2).expect("valid formation threshold"),
                BondOrder::new(removal).expect("valid removal threshold"),
                UnitlessRatio::new(1.2).expect("valid distance threshold"),
                UnitlessRatio::new(1.3).expect("valid distance threshold"),
            )
            .expect("test thresholds satisfy hysteresis ordering");

            assert_eq!(
                quantum_connectivity_input_from_single_point(
                    BackendKind::Xtb,
                    &request,
                    &output,
                    &thresholds,
                ),
                Err(
                    QuantumConnectivityInputError::SparseEvidenceIncompatibleWithThresholds {
                        omission_upper_bound: 0.1,
                        removal_threshold: removal,
                    }
                )
            );
        }
    }

    #[test]
    fn missing_evidence_error_includes_backend_absence_diagnostic() {
        let request = request_two_atoms();
        let output = SinglePointOutput::new(
            -1.0,
            vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            None,
            true,
            Some("test-backend 1.0".to_owned()),
            "test-method",
            None,
            vec!["bond orders unavailable: fixture analysis failure".to_owned()],
        );

        let error = convert(BackendKind::Xtb, &request, &output)
            .expect_err("missing evidence must be unavailable, not fabricated");

        match error {
            QuantumConnectivityInputError::MissingBondOrderEvidence { detail } => {
                assert_eq!(detail, "bond orders unavailable: fixture analysis failure");
            }
            other => panic!("expected missing-evidence error, got {other}"),
        }
    }

    #[test]
    fn sparse_indices_outside_request_range_are_rejected_before_conversion() {
        let request = request_two_atoms();
        let output = output_with_sparse_entries(2, vec![sparse_entry(1, 2, 0.8)]);

        assert!(matches!(
            convert(BackendKind::Xtb, &request, &output),
            Err(QuantumConnectivityInputError::InvalidOutput(message))
                if message.contains("outside strict upper-triangular range")
        ));
    }

    #[test]
    fn localized_error_wrappers_preserve_exact_default_english_wording() {
        assert_eq!(
            QuantumConnectivityInputError::MissingBondOrderEvidence {
                detail: "diagnostic detail".to_owned(),
            }
            .to_string(),
            "backend did not report usable bond-order evidence; quantum connectivity is unavailable: diagnostic detail"
        );
        assert_eq!(
            QuantumConnectivityInputError::SparseEvidenceIncompatibleWithThresholds {
                omission_upper_bound: 0.10,
                removal_threshold: 0.05,
            }
            .to_string(),
            "sparse bond-order evidence cannot honor quantum hysteresis: omitted pairs are only known to be <= 0.1, but the removal threshold is 0.05; omitted values could therefore affect removal. Use a removal threshold strictly greater than the omission bound or leave quantum connectivity unavailable"
        );
        assert_eq!(
            QuantumConnectivityInputError::MissingProvenance {
                field: "backend version",
            }
            .to_string(),
            "backend output lacks non-empty backend version provenance"
        );
        assert_eq!(
            QuantumConnectivityInputError::InvalidOutput("detail".to_owned()).to_string(),
            "invalid backend output for connectivity: detail"
        );
        assert_eq!(
            QuantumConnectivityInputError::AsymmetricBondOrderMatrix {
                first: 0,
                second: 1,
                first_value: 0.25,
                second_value: 0.5,
            }
            .to_string(),
            "backend bond-order matrix is asymmetric at indices (0, 1): 0.25 != 0.5"
        );
    }
}
