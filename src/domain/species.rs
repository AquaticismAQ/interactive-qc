//! Nuclear species and caller-supplied scientific-data lookup traits.
//!
//! The domain stores integer nuclear identity only: atomic number `Z` and
//! neutron count `N`. The mass number is always derived as `A = Z + N`.
//! Element symbols, covalent radii and actual isotope masses are scientific
//! data with provenance and must be supplied by the data layer through the
//! traits in this module. The domain never falls back to mass number `A` as if
//! it were an isotope mass.

use serde::{Deserialize, Serialize};

use crate::domain::DomainError;

/// A nucleus identified by atomic number `Z` and neutron count `N`.
///
/// `Z` must be positive. The domain deliberately does not cap `Z` at the
/// currently known periodic table: scientific coverage and backend support are
/// data/backend concerns and must be reported separately rather than encoded
/// as pretend support here.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(try_from = "NuclearSpeciesWire")]
pub struct NuclearSpecies {
    z: u16,
    neutron_count: u16,
}

#[derive(Deserialize)]
struct NuclearSpeciesWire {
    z: u16,
    neutron_count: u16,
}

impl NuclearSpecies {
    /// Creates a species after validating that `Z` is nonzero.
    pub fn new(z: u16, neutron_count: u16) -> Result<Self, DomainError> {
        if z == 0 {
            Err(DomainError::InvalidAtomicNumber { z })
        } else {
            Ok(Self { z, neutron_count })
        }
    }

    /// Atomic number `Z` (proton count).
    pub const fn z(self) -> u16 {
        self.z
    }

    /// Neutron count `N`.
    pub const fn neutron_count(self) -> u16 {
        self.neutron_count
    }

    /// Mass number `A = Z + N`.
    ///
    /// This is an integer nucleon count, not an isotope mass in unified
    /// atomic mass units.
    pub const fn mass_number(self) -> u32 {
        self.z as u32 + self.neutron_count as u32
    }

    /// Configured input charge in units of elementary charge for a given
    /// input electron count `E`: `Z - E`.
    ///
    /// This is an input/initial-configuration charge. It is not a calculated
    /// partial atomic population.
    pub const fn input_charge_e(self, input_electron_count: u32) -> i64 {
        self.z as i64 - input_electron_count as i64
    }

    /// Electron count of the neutral input configuration, `E = Z`.
    pub const fn neutral_electron_count(self) -> u32 {
        self.z as u32
    }
}

impl TryFrom<NuclearSpeciesWire> for NuclearSpecies {
    type Error = DomainError;

    fn try_from(value: NuclearSpeciesWire) -> Result<Self, Self::Error> {
        Self::new(value.z, value.neutron_count)
    }
}

/// Lookup of element symbols by atomic number.
///
/// Implementations must use sourced periodic-table data. Returning `None`
/// means unavailable; the domain must not invent a placeholder symbol.
pub trait ElementSymbolLookup {
    /// Returns the element symbol for `z`, or `None` when unavailable.
    fn element_symbol(&self, z: u16) -> Option<&str>;
}

/// Lookup of actual isotope masses in unified atomic mass units.
///
/// Implementations must use sourced isotope data. The mass number `A` is not
/// an acceptable fallback. Returned values must be finite and positive;
/// invalid values are diagnosed separately by the domain.
pub trait IsotopeMassLookup {
    /// Returns the mass of isotope `(Z, N)` in unified atomic mass units, or
    /// `None` when that mass is unavailable.
    fn isotope_mass_u(&self, z: u16, neutron_count: u16) -> Option<f64>;
}

/// Lookup of covalent radii in angstroms.
///
/// Covalent radii are model/data parameters used only by the approximate
/// distance connectivity mode. Implementations must source them and return
/// `None` when unavailable. Returned values must be finite and positive.
pub trait CovalentRadiusLookup {
    /// Returns the covalent radius of the element in angstroms, or `None`
    /// when unavailable.
    fn covalent_radius_angstrom(&self, z: u16) -> Option<f64>;
}
