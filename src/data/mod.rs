//! Versioned scientific reference data and provenance.
//!
//! This module contains static periodic-table and isotope reference data plus
//! lookup and validation APIs. Important interpretation rules:
//!
//! - Isotope masses are AME2020 **neutral atomic masses** in unified atomic
//!   mass units, not bare nuclear masses and not integer mass numbers.
//! - Natural abundances are representative CIAAW amount fractions normalized
//!   to sum to one per element; they are not universal constants.
//! - Presence of an isotope mass row does not imply stability, natural
//!   occurrence, or backend support.
//! - Quick-add availability is scientific reference-data availability only.
//!   Every element's backend status is currently [`BackendSupport::NotEvaluated`]
//!   because no backend has been selected or validated.
//! - Element colors are visualization constants, not scientific data.
//!
//! See [`DATA_VERSION`], [`DATA_PROVENANCE`] and [`UNIT_SEMANTICS`] for
//! machine-readable versioning, citations, adaptation decisions, limitations
//! and units.

mod api;
mod domain_lookup;
mod generated;
mod model;
mod provenance;

pub use api::{
    InputElectronCountError, InputElectronCountValidation, IsotopeSelectionError,
    MAX_ATOMIC_NUMBER, QuickAddError, element_at_layout_position, element_by_number,
    element_by_symbol, elements, input_ion_charge, is_valid_atomic_number,
    is_valid_isotope_mass_number, isotope_by_mass_number, isotopes, isotopes_for_element,
    layout_placeholder_at, mass_number_from_neutron_count, most_abundant_natural_isotope,
    natural_isotopes_for_element, neutral_electron_count, neutron_count_from_mass_number,
    periodic_table_layout, quick_add_availability_by_number, quick_add_default_isotope_by_number,
    validate_input_electron_count, validate_isotope_mass_number, validate_neutron_count,
};
pub use domain_lookup::ReferenceDataLookup;
pub use generated::{
    ELEMENT_COUNT, ELEMENTS, ISOTOPE_COUNT, ISOTOPES, NATURAL_COMPOSITION_ELEMENT_COUNT,
    NATURAL_REPRESENTED_ISOTOPE_COUNT,
};
pub use model::{
    AtomicMass, BackendSupport, CovalentRadius, CovalentRadiusEvidence, DataProvenance,
    DataVersion, DisplayBlock, Element, Isotope, LayoutPlaceholder, MassDetermination,
    NO_BACKEND_EVALUATED_REASON, NO_NATURAL_ABUNDANCE_REASON, NaturalAbundance,
    PERIODIC_TABLE_LAYOUT, PeriodicTableLayout, PeriodicTablePosition, QuickAddAvailability,
    RgbColor, ScientificDataSupport, SourceCitation, StandardAtomicWeight, UnitSemantics,
    UpstreamFilePin,
};
pub use provenance::{DATA_PROVENANCE, DATA_VERSION, UNIT_SEMANTICS};

#[cfg(test)]
mod tests;
