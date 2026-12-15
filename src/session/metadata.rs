//! Runtime representation of method and reference-data provenance.
//!
//! This metadata is descriptive reproducibility state only. It does not select
//! or validate a backend, does not imply that a calculation was performed, and
//! does not make any scientific claim beyond the provenance strings supplied by
//! the caller/file.

use crate::persistence::MethodInfoDto;
use crate::session::AdapterError;

/// Method/backend/data-version provenance associated with a session.
///
/// All fields are optional because provenance may be unknown before a real
/// backend has been probed or used. Presence of a string is metadata only; the
/// adapter validates structural consistency (non-empty strings and versions
/// attached to the thing they version), never scientific adequacy.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MethodMetadata {
    backend: Option<String>,
    backend_version: Option<String>,
    method_name: Option<String>,
    method_version: Option<String>,
    periodic_table_data_version: Option<String>,
}

impl MethodMetadata {
    /// Constructs metadata from optional provenance strings. Structural
    /// validity is checked when crossing the persistence boundary; use
    /// `None` rather than empty strings for unknown values.
    pub fn new(
        backend: Option<String>,
        backend_version: Option<String>,
        method_name: Option<String>,
        method_version: Option<String>,
        periodic_table_data_version: Option<String>,
    ) -> Self {
        Self {
            backend,
            backend_version,
            method_name,
            method_version,
            periodic_table_data_version,
        }
    }

    /// Compute backend identifier, when one was actually used/selected.
    pub fn backend(&self) -> Option<&str> {
        self.backend.as_deref()
    }

    /// Backend version string. Meaningful only when [`Self::backend`] is set.
    pub fn backend_version(&self) -> Option<&str> {
        self.backend_version.as_deref()
    }

    /// Electronic-structure method identifier, when one exists.
    pub fn method_name(&self) -> Option<&str> {
        self.method_name.as_deref()
    }

    /// Method definition/parameter version. Meaningful only when
    /// [`Self::method_name`] is set.
    pub fn method_version(&self) -> Option<&str> {
        self.method_version.as_deref()
    }

    /// Version of the reference periodic-table/isotope data used to interpret
    /// nuclear identities.
    pub fn periodic_table_data_version(&self) -> Option<&str> {
        self.periodic_table_data_version.as_deref()
    }

    /// Validates the same structural rules as the persistence format. This is
    /// not scientific validation and must never be presented as backend
    /// feasibility checking.
    pub(crate) fn validate(&self) -> Result<(), AdapterError> {
        for (path, value) in [
            ("method.backend", self.backend()),
            ("method.backend_version", self.backend_version()),
            ("method.method_name", self.method_name()),
            ("method.method_version", self.method_version()),
            (
                "method.periodic_table_data_version",
                self.periodic_table_data_version(),
            ),
        ] {
            if let Some(text) = value
                && text.trim().is_empty()
            {
                return Err(AdapterError::InvalidMethodMetadata {
                    path: path.to_owned(),
                    reason: "identifier/version strings must be non-empty when present".to_owned(),
                });
            }
        }

        if self.backend_version.is_some() && self.backend.is_none() {
            return Err(AdapterError::InvalidMethodMetadata {
                path: "method.backend_version".to_owned(),
                reason: "a backend version requires a backend identifier".to_owned(),
            });
        }
        if self.method_version.is_some() && self.method_name.is_none() {
            return Err(AdapterError::InvalidMethodMetadata {
                path: "method.method_version".to_owned(),
                reason: "a method version requires a method identifier".to_owned(),
            });
        }
        Ok(())
    }

    /// Converts validated persistence metadata into runtime metadata. No
    /// scientific interpretation is attached to the strings.
    pub(crate) fn from_dto(dto: &MethodInfoDto) -> Self {
        Self::new(
            dto.backend.clone(),
            dto.backend_version.clone(),
            dto.method_name.clone(),
            dto.method_version.clone(),
            dto.periodic_table_data_version.clone(),
        )
    }

    /// Converts runtime metadata to the persistence representation. Callers
    /// should validate first with [`Self::validate`].
    pub(crate) fn to_dto(&self) -> MethodInfoDto {
        MethodInfoDto {
            backend: self.backend.clone(),
            backend_version: self.backend_version.clone(),
            method_name: self.method_name.clone(),
            method_version: self.method_version.clone(),
            periodic_table_data_version: self.periodic_table_data_version.clone(),
        }
    }
}
