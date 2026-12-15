//! Stable entity identifiers.
//!
//! IDs are nonzero, monotonically allocated by [`crate::domain::ChemicalScene`]
//! and are never reused while a scene history remains alive. Reappearing
//! connectivity after a genuine removal receives a new bond ID; redoing an
//! undone edit restores the original ID because it is the same edit entity.

use serde::{Deserialize, Serialize};

use crate::domain::DomainError;

macro_rules! stable_id {
    ($name:ident, $label:literal) => {
        #[doc = concat!("A stable nonzero ", $label, " identifier.")]
        #[derive(
            Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
        )]
        #[serde(try_from = "u64")]
        pub struct $name(u64);

        impl $name {
            /// Constructs an ID from a raw nonzero value.
            pub fn new(raw: u64) -> Result<Self, DomainError> {
                if raw == 0 {
                    Err(DomainError::InvalidStableId { kind: $label })
                } else {
                    Ok(Self(raw))
                }
            }

            /// Returns the raw nonzero integer.
            pub const fn get(self) -> u64 {
                self.0
            }
        }

        impl TryFrom<u64> for $name {
            type Error = DomainError;

            fn try_from(value: u64) -> Result<Self, Self::Error> {
                Self::new(value)
            }
        }

        impl core::fmt::Display for $name {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(f, concat!($label, "-{}"), self.0)
            }
        }
    };
}

stable_id!(AtomId, "atom");
stable_id!(BondId, "bond");
