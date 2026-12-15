//! Simulation-level electronic state.
//!
//! The authoritative electronic input is a **total** electron count plus a
//! total spin multiplicity. Per-atom electron counts are configured input
//! fragment bookkeeping only; they are not calculated partial populations.
//! Manual fragment allocations required by future cleavage interventions are
//! likewise intervention metadata and must never be presented as backend output.

use serde::{Deserialize, Serialize};

use crate::domain::DomainError;

/// Positive integer spin multiplicity `M = 2S + 1`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(try_from = "u32")]
pub struct Multiplicity(u32);

impl Multiplicity {
    /// Creates a positive multiplicity.
    pub fn new(value: u32) -> Result<Self, DomainError> {
        if value == 0 {
            Err(DomainError::NonPositiveMultiplicity)
        } else {
            Ok(Self(value))
        }
    }

    /// Returns the positive integer value.
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl TryFrom<u32> for Multiplicity {
    type Error = DomainError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl core::fmt::Display for Multiplicity {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Validates the physically required multiplicity bounds for `electron_count`.
///
/// Binding rules:
///
/// * `M` is a positive integer;
/// * `M <= electron_count + 1`;
/// * even electron counts require odd multiplicity, and odd electron counts
///   require even multiplicity. Equivalently, `electron_count + M` is odd.
///
/// The parity rule follows because total spin `S` is integral for an even
/// number of electrons and half-integral for an odd number. It is a validity
/// constraint only; it does not select or predict the ground-state spin.
pub fn validate_multiplicity(
    electron_count: u64,
    multiplicity: Multiplicity,
) -> Result<(), DomainError> {
    let m = multiplicity.get();
    if m as u128 > electron_count as u128 + 1 {
        return Err(DomainError::MultiplicityExceedsElectronCount {
            multiplicity: m,
            electron_count,
        });
    }

    if (electron_count % 2) == (m as u64 % 2) {
        return Err(DomainError::MultiplicityParityMismatch {
            multiplicity: m,
            electron_count,
        });
    }

    Ok(())
}

/// Returns the lowest mathematically valid multiplicity for a total electron
/// count: singlet for even counts and doublet for odd counts.
///
/// This is only the automatic input choice required by the binding decision.
/// It is **not** a claim that this multiplicity is the electronic ground
/// state.
pub const fn lowest_valid_multiplicity(electron_count: u64) -> Multiplicity {
    if electron_count.is_multiple_of(2) {
        Multiplicity(1)
    } else {
        Multiplicity(2)
    }
}

/// Authoritative simulation-level electronic input state.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(try_from = "ElectronicStateWire")]
pub struct ElectronicState {
    total_electron_count: u64,
    multiplicity: Multiplicity,
}

#[derive(Deserialize)]
struct ElectronicStateWire {
    total_electron_count: u64,
    multiplicity: Multiplicity,
}

impl ElectronicState {
    /// Creates a validated total electronic state.
    pub fn new(total_electron_count: u64, multiplicity: Multiplicity) -> Result<Self, DomainError> {
        validate_multiplicity(total_electron_count, multiplicity)?;
        Ok(Self {
            total_electron_count,
            multiplicity,
        })
    }

    /// Creates the lowest valid automatic state for the supplied total
    /// electron count. See [`lowest_valid_multiplicity`] for the important
    /// non-ground-state caveat.
    pub fn automatic_lowest_valid(total_electron_count: u64) -> Self {
        Self::new(
            total_electron_count,
            lowest_valid_multiplicity(total_electron_count),
        )
        .expect("the lowest valid multiplicity construction is internally consistent")
    }

    /// Total electron count controlled by the combined calculation.
    pub const fn total_electron_count(self) -> u64 {
        self.total_electron_count
    }

    /// Total spin multiplicity controlled by the combined calculation.
    pub const fn multiplicity(self) -> Multiplicity {
        self.multiplicity
    }
}

impl TryFrom<ElectronicStateWire> for ElectronicState {
    type Error = DomainError;

    fn try_from(value: ElectronicStateWire) -> Result<Self, Self::Error> {
        Self::new(value.total_electron_count, value.multiplicity)
    }
}

/// Selection semantics for the total multiplicity after an atom edit.
///
/// `AutomaticLowestValid` means exactly the mathematically lowest compatible
/// multiplicity (singlet for even electron count, doublet for odd). It must
/// not be displayed as a predicted ground state.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MultiplicitySelection {
    /// Use singlet for an even resulting electron count or doublet for an odd
    /// resulting count, without claiming energetic preference.
    AutomaticLowestValid,
    /// Use an explicitly validated multiplicity.
    Manual(Multiplicity),
}

impl MultiplicitySelection {
    /// Resolves this selection against a resulting electron count.
    pub fn resolve(self, electron_count: u64) -> Result<Multiplicity, DomainError> {
        match self {
            Self::AutomaticLowestValid => Ok(lowest_valid_multiplicity(electron_count)),
            Self::Manual(multiplicity) => {
                validate_multiplicity(electron_count, multiplicity)?;
                Ok(multiplicity)
            }
        }
    }
}
