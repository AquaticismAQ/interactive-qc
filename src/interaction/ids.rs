//! Stable identifier types shared by the interaction model.
//!
//! The interaction layer intentionally does not own chemistry state.  It uses
//! these small copyable identifiers as a backend-independent representation of
//! stable scene entities.  Integration code is expected to adapt domain entity
//! IDs to and from these values when building picking and graph snapshots.

use core::fmt;

/// Stable identifier of an atom in the interaction snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AtomId(pub u64);

impl AtomId {
    /// Creates an atom identifier from its stable raw value.
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Returns the stable raw value.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl fmt::Display for AtomId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "atom-{}", self.0)
    }
}

/// Stable identifier of a derived or manually represented bond in the
/// interaction snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BondId(pub u64);

impl BondId {
    /// Creates a bond identifier from its stable raw value.
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Returns the stable raw value.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl fmt::Display for BondId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "bond-{}", self.0)
    }
}
