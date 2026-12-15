//! Display-only connectivity cache retained across scene loading.
//!
//! The persisted cache format does not carry the full analysis provenance,
//! confidence, or mode-specific order semantics required by the domain's
//! fully provenanced (but still derived/approximate) connectivity cache. It may
//! also contain slightly negative quantum bond-order values, while the domain's
//! `BondOrder` type is non-negative. Consequently a persisted cache is retained
//! in this separate, explicitly display-only representation instead of being
//! injected into `ChemicalScene::derived_connectivity` and mistaken for
//! authoritative or fully provenanced analysis output.

use std::collections::BTreeSet;
use std::fmt;

use crate::domain::{AtomId, BondEndpoints};
use crate::i18n::{tr, tr_args};

/// Validation failure for a display-only connectivity cache.
#[derive(Clone, Debug, PartialEq)]
pub enum DisplayCacheError {
    /// A display bond-order scalar was NaN or infinite.
    NonFiniteBondOrder,

    /// The same unordered endpoint pair occurred more than once.
    DuplicateBondEndpoints {
        /// Canonical first endpoint.
        first: AtomId,
        /// Canonical second endpoint.
        second: AtomId,
    },

    /// A cache entry references an atom absent from the session scene.
    MissingAtom {
        /// Missing atom ID.
        id: AtomId,
    },

    /// The cache generation does not match the session's current calculation
    /// generation, so it cannot be installed as current display state.
    StaleGeneration {
        /// Generation carried by the cache.
        cache_generation: u64,
        /// Current session calculation generation.
        current_generation: u64,
    },
}

impl fmt::Display for DisplayCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::NonFiniteBondOrder => tr("session-display-cache-error-non-finite-bond-order"),
            Self::DuplicateBondEndpoints { first, second } => tr_args(
                "session-display-cache-error-duplicate-bond-endpoints",
                &crate::i18n_args!(
                    "first" => first.to_string(),
                    "second" => second.to_string(),
                ),
            ),
            Self::MissingAtom { id } => tr_args(
                "session-display-cache-error-missing-atom",
                &crate::i18n_args!("id" => id.to_string()),
            ),
            Self::StaleGeneration {
                cache_generation,
                current_generation,
            } => tr_args(
                "session-display-cache-error-stale-generation",
                &crate::i18n_args!(
                    "cache-generation" => cache_generation.to_string(),
                    "current-generation" => current_generation.to_string(),
                ),
            ),
        };
        f.write_str(&text)
    }
}

// No DisplayCacheError variant carried an Error::source link under the legacy
// thiserror derive; the explicit empty implementation preserves that contract.
impl std::error::Error for DisplayCacheError {}

/// One display-only cached connection.
///
/// `bond_order` is the analysis-produced scalar stored in the file. It is not
/// interpreted as a chemically authoritative bond order here, and it is not
/// constrained to be non-negative because the file format explicitly permits
/// small negative values from some quantum analyses. Its meaning is mode- and
/// backend-dependent; in particular it must not be reinterpreted as a quantum
/// `BondOrder` merely because it is numeric.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DisplayCachedBond {
    endpoints: BondEndpoints,
    bond_order: f64,
}

impl DisplayCachedBond {
    /// Constructs one finite display-cache record.
    pub fn new(endpoints: BondEndpoints, bond_order: f64) -> Result<Self, DisplayCacheError> {
        if bond_order.is_finite() {
            Ok(Self {
                endpoints,
                bond_order,
            })
        } else {
            Err(DisplayCacheError::NonFiniteBondOrder)
        }
    }

    /// Canonical endpoint atom IDs.
    pub const fn endpoints(self) -> BondEndpoints {
        self.endpoints
    }

    /// Display-only analysis scalar exactly as persisted. This is not an
    /// authoritative or domain-validated bond order.
    pub const fn bond_order(self) -> f64 {
        self.bond_order
    }
}

/// An optional, disposable display-only connectivity cache.
///
/// This cache exists so a loaded scene can render prior connectivity while a
/// fresh calculation is pending. It is never authoritative chemistry, must be
/// labeled as cached/approximate analysis, and may be dropped at any time. It
/// is separate from the domain connectivity cache because the file format does
/// not preserve enough provenance to reconstruct domain `DerivedBond` records
/// honestly.
#[derive(Clone, Debug, PartialEq)]
pub struct DisplayConnectivityCache {
    generation: u64,
    bonds: Vec<DisplayCachedBond>,
}

impl DisplayConnectivityCache {
    /// Constructs a cache and rejects duplicate unordered endpoint pairs.
    /// Scene membership and generation freshness are validated by
    /// [`crate::session::SessionState::set_display_connectivity_cache`].
    pub fn new(generation: u64, bonds: Vec<DisplayCachedBond>) -> Result<Self, DisplayCacheError> {
        let mut seen = BTreeSet::new();
        for bond in &bonds {
            if !seen.insert(bond.endpoints()) {
                return Err(DisplayCacheError::DuplicateBondEndpoints {
                    first: bond.endpoints().first(),
                    second: bond.endpoints().second(),
                });
            }
        }
        Ok(Self { generation, bonds })
    }

    /// Calculation generation associated with this display cache.
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Cached display bonds in the order stored by the cache.
    pub fn bonds(&self) -> &[DisplayCachedBond] {
        &self.bonds
    }

    /// Number of cached display bonds.
    pub fn len(&self) -> usize {
        self.bonds.len()
    }

    /// True when there are no cached display bonds. This does not mean the
    /// underlying analysis was authoritative or even successful.
    pub fn is_empty(&self) -> bool {
        self.bonds.is_empty()
    }
}
