//! Adapters exposing the static reference tables through domain lookup traits.
//!
//! These implementations deliberately return `None` when the tables do not
//! contain a value. They never substitute the integer mass number for an
//! isotope mass, never invent an element symbol, and never invent a covalent
//! radius.

use crate::data::{element_by_number, isotope_by_mass_number, mass_number_from_neutron_count};
use crate::domain::{CovalentRadiusLookup, ElementSymbolLookup, IsotopeMassLookup};

/// Zero-sized lookup implementation backed by the versioned static tables.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReferenceDataLookup;

impl ElementSymbolLookup for ReferenceDataLookup {
    fn element_symbol(&self, z: u16) -> Option<&str> {
        let z = u8::try_from(z).ok()?;
        element_by_number(z).map(|element| element.symbol)
    }
}

impl IsotopeMassLookup for ReferenceDataLookup {
    fn isotope_mass_u(&self, z: u16, neutron_count: u16) -> Option<f64> {
        let z_u8 = u8::try_from(z).ok()?;
        let mass_number = mass_number_from_neutron_count(z_u8, neutron_count)?;
        let isotope = isotope_by_mass_number(z_u8, mass_number)?;
        (isotope.atomic_mass.mass_u.is_finite() && isotope.atomic_mass.mass_u > 0.0)
            .then_some(isotope.atomic_mass.mass_u)
    }
}

impl CovalentRadiusLookup for ReferenceDataLookup {
    fn covalent_radius_angstrom(&self, z: u16) -> Option<f64> {
        let z = u8::try_from(z).ok()?;
        let radius = element_by_number(z)?.covalent_radius?;
        (radius.radius_angstrom.is_finite() && radius.radius_angstrom > 0.0)
            .then_some(radius.radius_angstrom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hydrogen_data_is_available_without_fabrication() {
        let lookup = ReferenceDataLookup;
        assert_eq!(lookup.element_symbol(1), Some("H"));
        assert_eq!(lookup.isotope_mass_u(1, 0), Some(1.0078250319));
        assert!(lookup.covalent_radius_angstrom(1).unwrap() > 0.0);
    }

    #[test]
    fn mass_number_is_never_used_as_a_mass_fallback() {
        let lookup = ReferenceDataLookup;
        // Z=1, N=50 implies A=51, which is not a tabulated hydrogen isotope.
        assert_eq!(lookup.isotope_mass_u(1, 50), None);
    }

    #[test]
    fn out_of_table_values_are_unavailable() {
        let lookup = ReferenceDataLookup;
        assert_eq!(lookup.element_symbol(119), None);
        assert_eq!(lookup.covalent_radius_angstrom(119), None);
        assert_eq!(lookup.isotope_mass_u(119, 0), None);
    }
}
