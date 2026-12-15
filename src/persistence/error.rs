//! Structured error types for persistence.
//!
//! The error taxonomy is designed for actionability: every failure carries
//! enough structure for the application to tell the user *what* is wrong,
//! *where*, and usually what to do about it, without surfacing raw internal
//! errors as the only explanation. Nothing in this module ever panics on
//! hostile input.
//!
//! Layers:
//!
//! - [`ValidationErrors`] / [`ValidationIssue`] — content-level problems in
//!   an otherwise parseable document, collected as a batch so a user can fix
//!   everything in one pass instead of one error per attempt.
//! - [`FormatError`] — everything that can be wrong with a document's text,
//!   independent of where the text came from (file, memory, network).
//! - [`PersistenceError`] — file-level failures: I/O errors with the
//!   operation and path, or a [`FormatError`] plus the path it came from.

use std::fmt;
use std::path::PathBuf;

use crate::i18n::tr_args;
use crate::persistence::validate::ValidationErrors;

/// Everything that can be wrong with the textual content of a document,
/// before any consideration of filesystems.
#[derive(Debug)]
pub enum FormatError {
    /// The text is not well-formed JSON, or is well-formed JSON whose value
    /// shapes do not match the schema's types (wrong types are structural
    /// corruption, not validation failures). The wrapped error carries line
    /// and column information.
    MalformedJson(serde_json::Error),

    /// The document's `format` tag is missing or does not match the expected
    /// document kind — for example a preferences file opened as a scene, or
    /// an unrelated JSON file.
    WrongFormat {
        expected: &'static str,
        details: String,
    },

    /// The document declares a schema version this build does not read.
    /// Versions newer than the build usually mean the file was written by a
    /// newer application version; older versions require migration support
    /// that does not exist yet.
    UnsupportedVersion { found: i64, supported: &'static str },

    /// The bytes are not valid UTF-8 at all — typically a binary file (or a
    /// file in a legacy text encoding) opened by mistake, since every
    /// document this application writes is UTF-8 JSON.
    NotUtf8(std::string::FromUtf8Error),

    /// The document parsed but violates format invariants. All detected
    /// problems are reported together.
    Validation(ValidationErrors),
}

/// A file-level persistence failure.
#[derive(Debug)]
pub enum PersistenceError {
    /// An operating-system I/O failure. `operation` describes what was being
    /// attempted in plain language (e.g. "create temporary file",
    /// "replace existing scene file"), `path` is the file or directory
    /// involved, and `source` is the OS error.
    Io {
        operation: &'static str,
        path: PathBuf,
        source: std::io::Error,
    },

    /// The file's content failed to parse or validate. The path is attached
    /// here rather than inside [`FormatError`] so the same content errors can
    /// be produced for in-memory text.
    Content { path: PathBuf, source: FormatError },
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::MalformedJson(error) => tr_args(
                "persistence-format-error-malformed-json",
                &crate::i18n_args!("detail" => error.to_string()),
            ),
            Self::WrongFormat { expected, details } => tr_args(
                "persistence-format-error-wrong-format",
                &crate::i18n_args!("expected" => *expected, "details" => details.as_str()),
            ),
            Self::UnsupportedVersion { found, supported } => tr_args(
                "persistence-format-error-unsupported-version",
                &crate::i18n_args!("found" => found.to_string(), "supported" => *supported),
            ),
            Self::NotUtf8(error) => tr_args(
                "persistence-format-error-not-utf8",
                &crate::i18n_args!("detail" => error.to_string()),
            ),
            Self::Validation(errors) => tr_args(
                "persistence-format-error-validation",
                &crate::i18n_args!("details" => errors.to_string()),
            ),
        };
        f.write_str(&text)
    }
}

// FormatError's tuple payloads were not Error::source links under the old
// thiserror derive either: thiserror only treats fields named `source` (or
// explicitly annotated fields) that way. Keep that observable behavior exact;
// the payloads remain verbatim diagnostic data in the display text.
impl std::error::Error for FormatError {}

impl fmt::Display for PersistenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::Io {
                operation,
                path,
                source,
            } => tr_args(
                "persistence-error-io",
                &crate::i18n_args!(
                    "operation" => *operation,
                    "path" => path.display().to_string(),
                    "source" => source.to_string(),
                ),
            ),
            Self::Content { path, source } => tr_args(
                "persistence-error-content",
                &crate::i18n_args!(
                    "path" => path.display().to_string(),
                    "source" => source.to_string(),
                ),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for PersistenceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Content { source, .. } => Some(source),
        }
    }
}

impl PersistenceError {
    /// Wrap a content error with the path it came from.
    pub(crate) fn content(path: impl Into<PathBuf>, source: FormatError) -> Self {
        PersistenceError::Content {
            path: path.into(),
            source,
        }
    }

    /// Build an I/O error with operation context.
    pub(crate) fn io(
        operation: &'static str,
        path: impl Into<PathBuf>,
        source: std::io::Error,
    ) -> Self {
        PersistenceError::Io {
            operation,
            path: path.into(),
            source,
        }
    }
}
