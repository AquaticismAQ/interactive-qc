//! Error types for domain validation and command execution.

use std::fmt;

use crate::domain::{AtomId, BondId};
use crate::i18n::{tr, tr_args};

/// Errors produced by authoritative domain validation.
///
/// The domain layer rejects invalid input before mutating state. Lookup errors
/// mean that caller-supplied scientific data was present but numerically
/// invalid; absent scientific data is represented separately as unavailable.
#[derive(Clone, Debug, PartialEq)]
pub enum DomainError {
    /// A floating-point input was NaN or infinite.
    NonFinite {
        /// Name of the rejected field.
        field: &'static str,
    },

    /// A floating-point input that must be positive was zero or negative.
    NonPositive {
        /// Name of the rejected field.
        field: &'static str,
    },

    /// A floating-point input that must be non-negative was negative.
    Negative {
        /// Name of the rejected field.
        field: &'static str,
    },

    /// Atomic number zero is not a nucleus.
    InvalidAtomicNumber {
        /// Rejected atomic number.
        z: u16,
    },

    /// Multiplicity zero is not a positive integer.
    NonPositiveMultiplicity,

    /// Multiplicity exceeded the binding rule `M <= electron_count + 1`.
    MultiplicityExceedsElectronCount {
        /// Rejected multiplicity.
        multiplicity: u32,
        /// Total electron count against which it was validated.
        electron_count: u64,
    },

    /// Spin multiplicity has the wrong parity for the electron count.
    ///
    /// For an even electron count the multiplicity must be odd; for an odd
    /// electron count it must be even. Equivalently, `electron_count + M`
    /// must be odd.
    MultiplicityParityMismatch {
        /// Rejected multiplicity.
        multiplicity: u32,
        /// Total electron count against which it was validated.
        electron_count: u64,
    },

    /// The per-atom configured input electron counts do not sum to the
    /// simulation-level electronic state's total electron count.
    ElectronicStateElectronMismatch {
        /// Sum of configured atom input electron counts.
        atom_electron_sum: u64,
        /// Total electron count in the simulation-level state.
        state_electron_count: u64,
    },

    /// Zero is reserved as an invalid stable identifier value.
    InvalidStableId {
        /// Kind of identifier.
        kind: &'static str,
    },

    /// An atom ID was not present in the scene.
    AtomNotFound {
        /// Missing atom ID.
        id: AtomId,
    },

    /// A bond ID was not present in the scene.
    BondNotFound {
        /// Missing bond ID.
        id: BondId,
    },

    /// A multi-atom edit did not identify any atoms.
    EmptyAtomIdSet,

    /// The same atom ID appeared more than once.
    DuplicateAtomId {
        /// Duplicated atom ID.
        id: AtomId,
    },

    /// The same bond ID appeared more than once.
    DuplicateBondId {
        /// Duplicated bond ID.
        id: BondId,
    },

    /// A bond endpoint pair appeared more than once in one analysis.
    DuplicateBondEndpoints {
        /// First canonical endpoint.
        first: AtomId,
        /// Second canonical endpoint.
        second: AtomId,
    },

    /// Bond endpoints must be two distinct atoms.
    IndistinctBondEndpoints,

    /// A derived bond references an atom that is not in the scene.
    BondEndpointNotFound {
        /// Bond containing the invalid reference.
        bond_id: BondId,
        /// Missing endpoint.
        atom_id: AtomId,
    },

    /// An identifier allocator exhausted its representable range.
    IdOverflow {
        /// Kind of identifier.
        kind: &'static str,
    },

    /// Quantum thresholds must satisfy removal order < formation order.
    InvalidQuantumThresholds,

    /// Distance thresholds must satisfy removal ratio > formation ratio.
    InvalidDistanceThresholds,

    /// A provenance string required for auditability was empty.
    EmptyProvenanceField {
        /// Name of the empty provenance field.
        field: &'static str,
    },

    /// A derived bond record is internally inconsistent.
    InvalidDerivedBond {
        /// Human-readable invariant violation.
        reason: &'static str,
    },

    /// A connectivity cache is internally inconsistent.
    InvalidConnectivity {
        /// Human-readable invariant violation.
        reason: &'static str,
    },

    /// Element symbols are required for formula generation but were absent.
    MissingElementSymbols {
        /// Atomic numbers with no caller-supplied symbol.
        atomic_numbers: Vec<u16>,
    },

    /// Caller-supplied scientific lookup data was numerically invalid.
    InvalidLookupValue {
        /// Name of the lookup value.
        field: &'static str,
    },

    /// A covalent radius required for a pairwise manual formation geometry plan
    /// was unavailable. The domain does not substitute a radius by fiat.
    MissingCovalentRadius {
        /// Atom whose element lacks radius data.
        atom_id: AtomId,
        /// Atomic number for which the lookup returned no radius.
        atomic_number: u16,
    },

    /// A covalent radius required for a pairwise manual formation geometry plan
    /// was NaN or infinite.
    NonFiniteCovalentRadius {
        /// Atom whose element supplied invalid radius data.
        atom_id: AtomId,
        /// Atomic number for which the lookup returned a non-finite radius.
        atomic_number: u16,
    },

    /// A covalent radius required for a pairwise manual formation geometry plan
    /// was zero or negative.
    NonPositiveCovalentRadius {
        /// Atom whose element supplied invalid radius data.
        atom_id: AtomId,
        /// Atomic number for which the lookup returned a non-positive radius.
        atomic_number: u16,
    },

    /// A floating-point calculation overflowed or otherwise became non-finite.
    NonFiniteCalculation {
        /// Name of the calculated value.
        field: &'static str,
    },

    /// The command history has no undo entry.
    NoUndoHistory,

    /// The command history has no redo entry.
    NoRedoHistory,

    /// The monotonic structural revision counter overflowed.
    StructureRevisionOverflow,

    /// A dynamics integration result did not cover exactly the atoms in the scene.
    IntegratedAtomStateCountMismatch {
        /// Number of atoms in the authoritative scene.
        expected: usize,
        /// Number of atom states supplied by the integrator.
        supplied: usize,
    },

    /// Manual bond formation/cleavage as an electronic-structure intervention
    /// requires a backend-aware pathway that can validate electron allocation
    /// and accept the resulting total state. Calculation backends may exist in
    /// the application, but no such validated intervention pathway is integrated.
    /// Geometry-only formation positioning is a separate explicit
    /// operation and is not evidence of backend acceptance.
    ManualInterventionUnavailable,

    /// A deserialized or otherwise assembled scene violated an invariant.
    InvalidScene {
        /// Human-readable invariant violation.
        reason: String,
    },
}

impl fmt::Display for DomainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::NonFinite { field } => tr_args(
                "domain-error-non-finite",
                &crate::i18n_args!("field" => *field),
            ),
            Self::NonPositive { field } => tr_args(
                "domain-error-non-positive",
                &crate::i18n_args!("field" => *field),
            ),
            Self::Negative { field } => tr_args(
                "domain-error-negative",
                &crate::i18n_args!("field" => *field),
            ),
            Self::InvalidAtomicNumber { z } => tr_args(
                "domain-error-invalid-atomic-number",
                &crate::i18n_args!("z" => z.to_string()),
            ),
            Self::NonPositiveMultiplicity => tr("domain-error-non-positive-multiplicity"),
            Self::MultiplicityExceedsElectronCount {
                multiplicity,
                electron_count,
            } => tr_args(
                "domain-error-multiplicity-exceeds-electron-count",
                &crate::i18n_args!(
                    "multiplicity" => multiplicity.to_string(),
                    "electron-count" => electron_count.to_string(),
                ),
            ),
            Self::MultiplicityParityMismatch {
                multiplicity,
                electron_count,
            } => tr_args(
                "domain-error-multiplicity-parity-mismatch",
                &crate::i18n_args!(
                    "multiplicity" => multiplicity.to_string(),
                    "electron-count" => electron_count.to_string(),
                ),
            ),
            Self::ElectronicStateElectronMismatch {
                atom_electron_sum,
                state_electron_count,
            } => tr_args(
                "domain-error-electronic-state-electron-mismatch",
                &crate::i18n_args!(
                    "atom-electron-sum" => atom_electron_sum.to_string(),
                    "state-electron-count" => state_electron_count.to_string(),
                ),
            ),
            Self::InvalidStableId { kind } => tr_args(
                "domain-error-invalid-stable-id",
                &crate::i18n_args!("kind" => *kind),
            ),
            Self::AtomNotFound { id } => tr_args(
                "domain-error-atom-not-found",
                &crate::i18n_args!("id" => id.to_string()),
            ),
            Self::BondNotFound { id } => tr_args(
                "domain-error-bond-not-found",
                &crate::i18n_args!("id" => id.to_string()),
            ),
            Self::EmptyAtomIdSet => tr("domain-error-empty-atom-id-set"),
            Self::DuplicateAtomId { id } => tr_args(
                "domain-error-duplicate-atom-id",
                &crate::i18n_args!("id" => id.to_string()),
            ),
            Self::DuplicateBondId { id } => tr_args(
                "domain-error-duplicate-bond-id",
                &crate::i18n_args!("id" => id.to_string()),
            ),
            Self::DuplicateBondEndpoints { first, second } => tr_args(
                "domain-error-duplicate-bond-endpoints",
                &crate::i18n_args!(
                    "first" => format!("{first:?}"),
                    "second" => format!("{second:?}"),
                ),
            ),
            Self::IndistinctBondEndpoints => tr("domain-error-indistinct-bond-endpoints"),
            Self::BondEndpointNotFound { bond_id, atom_id } => tr_args(
                "domain-error-bond-endpoint-not-found",
                &crate::i18n_args!(
                    "bond-id" => bond_id.to_string(),
                    "atom-id" => atom_id.to_string(),
                ),
            ),
            Self::IdOverflow { kind } => tr_args(
                "domain-error-id-overflow",
                &crate::i18n_args!("kind" => *kind),
            ),
            Self::InvalidQuantumThresholds => tr("domain-error-invalid-quantum-thresholds"),
            Self::InvalidDistanceThresholds => tr("domain-error-invalid-distance-thresholds"),
            Self::EmptyProvenanceField { field } => tr_args(
                "domain-error-empty-provenance-field",
                &crate::i18n_args!("field" => *field),
            ),
            Self::InvalidDerivedBond { reason } => tr_args(
                "domain-error-invalid-derived-bond",
                &crate::i18n_args!("reason" => *reason),
            ),
            Self::InvalidConnectivity { reason } => tr_args(
                "domain-error-invalid-connectivity",
                &crate::i18n_args!("reason" => *reason),
            ),
            Self::MissingElementSymbols { atomic_numbers } => tr_args(
                "domain-error-missing-element-symbols",
                &crate::i18n_args!("atomic-numbers" => format!("{atomic_numbers:?}")),
            ),
            Self::InvalidLookupValue { field } => tr_args(
                "domain-error-invalid-lookup-value",
                &crate::i18n_args!("field" => *field),
            ),
            Self::MissingCovalentRadius {
                atom_id,
                atomic_number,
            } => tr_args(
                "domain-error-missing-covalent-radius",
                &crate::i18n_args!(
                    "atom-id" => atom_id.to_string(),
                    "atomic-number" => atomic_number.to_string(),
                ),
            ),
            Self::NonFiniteCovalentRadius {
                atom_id,
                atomic_number,
            } => tr_args(
                "domain-error-non-finite-covalent-radius",
                &crate::i18n_args!(
                    "atom-id" => atom_id.to_string(),
                    "atomic-number" => atomic_number.to_string(),
                ),
            ),
            Self::NonPositiveCovalentRadius {
                atom_id,
                atomic_number,
            } => tr_args(
                "domain-error-non-positive-covalent-radius",
                &crate::i18n_args!(
                    "atom-id" => atom_id.to_string(),
                    "atomic-number" => atomic_number.to_string(),
                ),
            ),
            Self::NonFiniteCalculation { field } => tr_args(
                "domain-error-non-finite-calculation",
                &crate::i18n_args!("field" => *field),
            ),
            Self::NoUndoHistory => tr("domain-error-no-undo-history"),
            Self::NoRedoHistory => tr("domain-error-no-redo-history"),
            Self::StructureRevisionOverflow => tr("domain-error-structure-revision-overflow"),
            Self::IntegratedAtomStateCountMismatch { expected, supplied } => tr_args(
                "domain-error-integrated-atom-state-count-mismatch",
                &crate::i18n_args!(
                    "expected" => expected.to_string(),
                    "supplied" => supplied.to_string(),
                ),
            ),
            Self::ManualInterventionUnavailable => {
                tr("domain-error-manual-intervention-unavailable")
            }
            Self::InvalidScene { reason } => tr_args(
                "domain-error-invalid-scene",
                &crate::i18n_args!("reason" => reason.as_str()),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for DomainError {}
