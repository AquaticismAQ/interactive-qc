//! Structured errors produced at the session/persistence adapter boundary.

use std::fmt;

use crate::domain::{DomainError, UndoRedoDirection};
use crate::i18n::tr_args;
use crate::persistence::{PersistenceError, ValidationErrors};
use crate::simulation::{CommitStepError, Femtoseconds, RngStateError};

/// Human-readable algorithm spelling used in diagnostics. This is deliberately
/// distinct from the lowercase persistence machine identifier and is passed to
/// Fluent as data rather than embedded in translated prose.
const XOSHIRO256_STAR_STAR_DISPLAY_NAME: &str = "xoshiro256**";

/// Errors produced while converting between the persistence DTO and the
/// session aggregate.
///
/// These errors are deliberately distinct from persistence-format validation:
/// the DTO can be internally valid while still being unrepresentable in the
/// narrower, unit-aware runtime types (for example a positive but huge proton
/// count, or a generator state with the wrong word count for xoshiro256**).
#[derive(Clone, Debug, PartialEq)]
pub enum AdapterError {
    /// The document tag is not the scene document tag.
    WrongFormat {
        /// Expected persistence format tag.
        expected: &'static str,
        /// Tag found in the DTO.
        found: String,
    },

    /// The DTO schema version is not the version this adapter supports.
    UnsupportedSchemaVersion {
        /// Version found in the DTO.
        found: i64,
        /// Version supported by this build.
        supported: i64,
    },

    /// The DTO violates persistence-format invariants. The contained validation
    /// batch preserves every machine-readable issue kind and path.
    InvalidSceneDto(ValidationErrors),

    /// A file-format integer cannot be represented by the runtime type without
    /// loss. This is an adapter error rather than a silently truncating cast.
    IntegerNarrowing {
        /// JSON-ish location of the value.
        path: String,
        /// Original integer widened to `i128` so both signed and unsigned
        /// runtime values can be reported exactly.
        value: i128,
        /// Runtime target type or constrained integer role.
        target: &'static str,
    },

    /// A numeric scalar with explicit units failed its runtime validation.
    InvalidQuantity {
        /// JSON-ish location of the value.
        path: String,
        /// Rejected scalar value in the unit named by the DTO field.
        value: f64,
        /// Requirement violated by the value.
        requirement: &'static str,
    },

    /// The persisted generator algorithm is not the algorithm implemented by
    /// this build.
    InvalidRngAlgorithm {
        /// Algorithm implemented by this build.
        expected: &'static str,
        /// Algorithm identifier found in the DTO.
        found: String,
    },

    /// The persisted generator state has the wrong number of words.
    InvalidRngStateLength {
        /// Required word count.
        expected: usize,
        /// Word count found in the DTO.
        found: usize,
    },

    /// The generator state is structurally the right length but invalid for
    /// xoshiro256** (currently: the all-zero fixed point).
    InvalidRngState {
        /// Generator-state validation error.
        source: RngStateError,
    },

    /// The optional display connectivity cache is malformed or internally
    /// inconsistent after format validation.
    InvalidCache {
        /// JSON-ish location of the cache problem.
        path: String,
        /// Human-readable invariant violation.
        reason: String,
    },

    /// Runtime method provenance cannot be represented as a valid DTO.
    InvalidMethodMetadata {
        /// JSON-ish location of the metadata problem.
        path: String,
        /// Human-readable invariant violation.
        reason: String,
    },

    /// A domain constructor or aggregate invariant rejected the adapted value.
    DomainValidation {
        /// JSON-ish location or logical subsystem being adapted.
        path: String,
        /// Domain validation error.
        source: DomainError,
    },
}

impl fmt::Display for AdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::WrongFormat { expected, found } => tr_args(
                "session-adapter-error-wrong-format",
                &crate::i18n_args!(
                    "expected" => *expected,
                    "found" => format!("{found:?}"),
                ),
            ),
            Self::UnsupportedSchemaVersion { found, supported } => tr_args(
                "session-adapter-error-unsupported-schema-version",
                &crate::i18n_args!(
                    "found" => found.to_string(),
                    "supported" => supported.to_string(),
                ),
            ),
            Self::InvalidSceneDto(errors) => tr_args(
                "session-adapter-error-invalid-scene-dto",
                &crate::i18n_args!("details" => errors.to_string()),
            ),
            Self::IntegerNarrowing {
                path,
                value,
                target,
            } => tr_args(
                "session-adapter-error-integer-narrowing",
                &crate::i18n_args!(
                    "path" => path.as_str(),
                    "value" => value.to_string(),
                    "target" => *target,
                ),
            ),
            Self::InvalidQuantity {
                path,
                value,
                requirement,
            } => tr_args(
                "session-adapter-error-invalid-quantity",
                &crate::i18n_args!(
                    "path" => path.as_str(),
                    "value" => value.to_string(),
                    "requirement" => *requirement,
                ),
            ),
            Self::InvalidRngAlgorithm { expected, found } => tr_args(
                "session-adapter-error-invalid-rng-algorithm",
                &crate::i18n_args!(
                    "found" => format!("{found:?}"),
                    "expected" => format!("{:?}", *expected),
                ),
            ),
            Self::InvalidRngStateLength { expected, found } => tr_args(
                "session-adapter-error-invalid-rng-state-length",
                &crate::i18n_args!(
                    "algorithm" => XOSHIRO256_STAR_STAR_DISPLAY_NAME,
                    "expected" => expected.to_string(),
                    "found" => found.to_string(),
                ),
            ),
            Self::InvalidRngState { source } => tr_args(
                "session-adapter-error-invalid-rng-state",
                &crate::i18n_args!(
                    "algorithm" => XOSHIRO256_STAR_STAR_DISPLAY_NAME,
                    "source" => source.to_string(),
                ),
            ),
            Self::InvalidCache { path, reason } => tr_args(
                "session-adapter-error-invalid-cache",
                &crate::i18n_args!(
                    "path" => path.as_str(),
                    "reason" => reason.as_str(),
                ),
            ),
            Self::InvalidMethodMetadata { path, reason } => tr_args(
                "session-adapter-error-invalid-method-metadata",
                &crate::i18n_args!(
                    "path" => path.as_str(),
                    "reason" => reason.as_str(),
                ),
            ),
            Self::DomainValidation { path, source } => tr_args(
                "session-adapter-error-domain-validation",
                &crate::i18n_args!(
                    "path" => path.as_str(),
                    "source" => source.to_string(),
                ),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for AdapterError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidSceneDto(source) => Some(source),
            Self::InvalidRngState { source } => Some(source),
            Self::DomainValidation { source, .. } => Some(source),
            _ => None,
        }
    }
}

fn undo_redo_direction_name(direction: &UndoRedoDirection) -> &'static str {
    match *direction {
        UndoRedoDirection::Undo => "undo",
        UndoRedoDirection::Redo => "redo",
    }
}

/// Errors produced when applying session-level structural undo/redo history.
///
/// The nonzero-time variant is a policy error of the session aggregate, not a
/// domain-history error: committed simulation time is monotonic and undoing an
/// old structural state at a later time would falsely mix states from different
/// time coordinates. When structural history exists, rejection happens before
/// that history is mutated, so undo/redo stacks are retained exactly.
#[derive(Clone, Debug, PartialEq)]
pub enum SessionUndoRedoError {
    /// Structural undo/redo was requested after committed simulation time
    /// became nonzero. The session cannot rewind that clock, so the correction
    /// must be made as a new forward-time edit.
    UnavailableAtNonzeroSimulationTime {
        /// Whether undo or redo was requested.
        direction: UndoRedoDirection,
        /// Current committed simulation time. The value is guaranteed nonzero
        /// when this variant is constructed by [`crate::session::SessionState`].
        simulation_time: Femtoseconds,
    },

    /// The domain command history itself rejected the operation, for example
    /// because the requested undo/redo stack is empty.
    Domain(DomainError),
}

impl fmt::Display for SessionUndoRedoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnavailableAtNonzeroSimulationTime {
                direction,
                simulation_time,
            } => {
                let text = tr_args(
                    "session-undo-redo-error-unavailable-at-nonzero-simulation-time",
                    &crate::i18n_args!(
                        "direction" => undo_redo_direction_name(direction),
                        "simulation-time" => simulation_time.as_f64().to_string(),
                    ),
                );
                f.write_str(&text)
            }
            // This variant was transparent under thiserror: both Display and
            // Error::source forward through it without adding session wording.
            Self::Domain(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for SessionUndoRedoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::UnavailableAtNonzeroSimulationTime { .. } => None,
            // thiserror's transparent source behavior forwards the wrapped
            // error's own source rather than inserting the wrapped error as a
            // new source-chain link.
            Self::Domain(error) => std::error::Error::source(error),
        }
    }
}

impl From<DomainError> for SessionUndoRedoError {
    fn from(source: DomainError) -> Self {
        Self::Domain(source)
    }
}

/// Errors raised when a validated backend integration cannot be committed to
/// the session aggregate.
#[derive(Debug)]
pub enum SessionIntegrationError {
    /// The integrated kinematic state is inconsistent with the authoritative scene.
    InvalidIntegratedState(DomainError),
    /// Zero-atom bookkeeping was requested for a scene that contains atoms.
    NonEmptyScene {
        /// Authoritative atom count that requires real backend-validated integration.
        atom_count: usize,
    },
    /// The simulation controller rejected the step commit.
    StepCommit(CommitStepError),
}

impl fmt::Display for SessionIntegrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::InvalidIntegratedState(source) => tr_args(
                "session-integration-error-invalid-integrated-state",
                &crate::i18n_args!("source" => source.to_string()),
            ),
            Self::NonEmptyScene { atom_count } => tr_args(
                "session-integration-error-non-empty-scene",
                &crate::i18n_args!("atom-count" => atom_count.to_string()),
            ),
            Self::StepCommit(source) => tr_args(
                "session-integration-error-step-commit",
                &crate::i18n_args!("source" => source.to_string()),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for SessionIntegrationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidIntegratedState(source) => Some(source),
            Self::NonEmptyScene { .. } => None,
            Self::StepCommit(source) => Some(source),
        }
    }
}

impl From<DomainError> for SessionIntegrationError {
    fn from(source: DomainError) -> Self {
        Self::InvalidIntegratedState(source)
    }
}

impl From<CommitStepError> for SessionIntegrationError {
    fn from(source: CommitStepError) -> Self {
        Self::StepCommit(source)
    }
}

/// Error returned by session save/load convenience functions.
#[derive(Debug)]
pub enum SessionFileError {
    /// The runtime session and DTO could not be converted losslessly.
    Adapter(AdapterError),

    /// Reading, parsing, validating or atomically writing the scene file failed.
    Persistence(PersistenceError),
}

impl fmt::Display for SessionFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::Adapter(source) => tr_args(
                "session-file-error-adapter",
                &crate::i18n_args!("source" => source.to_string()),
            ),
            Self::Persistence(source) => tr_args(
                "session-file-error-persistence",
                &crate::i18n_args!("source" => source.to_string()),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for SessionFileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Adapter(source) => Some(source),
            Self::Persistence(source) => Some(source),
        }
    }
}

impl From<AdapterError> for SessionFileError {
    fn from(source: AdapterError) -> Self {
        Self::Adapter(source)
    }
}

impl From<PersistenceError> for SessionFileError {
    fn from(source: PersistenceError) -> Self {
        Self::Persistence(source)
    }
}
