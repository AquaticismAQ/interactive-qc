//! Lookup, selection, layout and validation APIs for the static tables.

use std::error::Error;
use std::fmt;

use crate::i18n::tr_args;

use super::generated::{ELEMENT_COUNT, ELEMENTS, ISOTOPE_COUNT, ISOTOPE_RANGES, ISOTOPES};
use super::model::{
    Element, Isotope, LayoutPlaceholder, PERIODIC_TABLE_LAYOUT, PeriodicTableLayout,
    QuickAddAvailability,
};

/// Highest atomic number represented by this dataset.
pub const MAX_ATOMIC_NUMBER: u8 = 118;

/// Return all elements in atomic-number order.
pub const fn elements() -> &'static [Element; ELEMENT_COUNT] {
    &ELEMENTS
}

/// Return all isotope rows, sorted by atomic number and then mass number.
///
/// This is a superset of naturally occurring isotopes. Inspect
/// [`Isotope::natural_abundance`] before treating an entry as natural.
pub const fn isotopes() -> &'static [Isotope; ISOTOPE_COUNT] {
    &ISOTOPES
}

/// Return the canonical periodic-table layout metadata.
pub const fn periodic_table_layout() -> PeriodicTableLayout {
    PERIODIC_TABLE_LAYOUT
}

/// Whether `atomic_number` is in the represented range 1-118.
pub const fn is_valid_atomic_number(atomic_number: u8) -> bool {
    atomic_number >= 1 && atomic_number <= MAX_ATOMIC_NUMBER
}

/// Look up an element by atomic number.
pub fn element_by_number(atomic_number: u8) -> Option<&'static Element> {
    if !is_valid_atomic_number(atomic_number) {
        return None;
    }
    ELEMENTS.get(usize::from(atomic_number - 1))
}

/// Look up an element by symbol.
///
/// Surrounding ASCII whitespace is ignored and comparison is ASCII
/// case-insensitive, so `"H"`, `"h"` and `" Fe "` are accepted. No localized
/// symbols or element names are matched.
pub fn element_by_symbol(symbol: &str) -> Option<&'static Element> {
    let trimmed = symbol.trim_ascii();
    if trimmed.is_empty() {
        return None;
    }
    ELEMENTS
        .iter()
        .find(|element| element.symbol.eq_ignore_ascii_case(trimmed))
}

/// Return all AME2020 isotope rows known for an element, sorted by mass number.
pub fn isotopes_for_element(atomic_number: u8) -> Option<&'static [Isotope]> {
    if !is_valid_atomic_number(atomic_number) {
        return None;
    }
    let (start, len) = ISOTOPE_RANGES[usize::from(atomic_number)];
    Some(&ISOTOPES[start..start + len])
}

/// Iterate over isotopes with representative natural abundance for an element.
///
/// The iterator is empty for invalid atomic numbers and for elements without
/// representative natural composition.
pub fn natural_isotopes_for_element(atomic_number: u8) -> impl Iterator<Item = &'static Isotope> {
    ISOTOPES.iter().filter(move |isotope| {
        isotope.atomic_number == atomic_number && isotope.natural_abundance.is_some()
    })
}

/// Look up one tabulated isotope by atomic number and mass number.
///
/// Success means the isotope has an AME2020 mass entry in this dataset. It does
/// not imply natural abundance, stability, or backend support.
pub fn isotope_by_mass_number(atomic_number: u8, mass_number: u16) -> Option<&'static Isotope> {
    isotopes_for_element(atomic_number)?
        .iter()
        .find(|isotope| isotope.mass_number == mass_number)
}

/// Find the most abundant representative natural isotope for an element.
///
/// If exactly equal fractions ever occur, the lower mass number is retained.
pub fn most_abundant_natural_isotope(atomic_number: u8) -> Option<&'static Isotope> {
    let mut best: Option<&'static Isotope> = None;
    for isotope in natural_isotopes_for_element(atomic_number) {
        let Some(best_so_far) = best else {
            best = Some(isotope);
            continue;
        };
        let fraction = isotope
            .natural_abundance
            .expect("natural iterator only yields abundant isotopes")
            .atom_fraction;
        let best_fraction = best_so_far
            .natural_abundance
            .expect("natural iterator only yields abundant isotopes")
            .atom_fraction;
        if fraction > best_fraction {
            best = Some(isotope);
        }
    }
    best
}

/// Return scientific quick-add availability for an atomic number.
///
/// This is reference-data availability only. It does not assert backend support.
pub fn quick_add_availability_by_number(atomic_number: u8) -> Option<QuickAddAvailability> {
    element_by_number(atomic_number).map(|element| element.quick_add)
}

/// Error returned when a quick-add default isotope cannot be selected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuickAddError {
    /// Atomic number is outside the represented table.
    UnknownElement {
        /// Supplied atomic number.
        atomic_number: u8,
    },
    /// The element has no defensible representative natural default.
    Unavailable {
        /// Atomic number.
        atomic_number: u8,
        /// Element symbol.
        symbol: &'static str,
        /// User-presentable reason.
        reason: &'static str,
    },
    /// The static tables disagree with each other. This indicates a data bug.
    MissingDefaultIsotopeData {
        /// Atomic number.
        atomic_number: u8,
        /// Expected default mass number.
        mass_number: u16,
    },
}

impl fmt::Display for QuickAddError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownElement { atomic_number } => {
                write!(
                    formatter,
                    "{}",
                    tr_args(
                        "data-unknown-atomic-number",
                        &crate::i18n_args!("atomic-number" => atomic_number.to_string()),
                    )
                )
            }
            Self::Unavailable {
                atomic_number,
                symbol,
                reason,
            } => write!(
                formatter,
                "{}",
                tr_args(
                    "data-quick-add-unavailable",
                    &crate::i18n_args!(
                        "symbol" => *symbol,
                        "atomic-number" => atomic_number.to_string(),
                        "reason" => *reason,
                    ),
                )
            ),
            Self::MissingDefaultIsotopeData {
                atomic_number,
                mass_number,
            } => write!(
                formatter,
                "{}",
                tr_args(
                    "data-quick-add-missing-default-isotope-data",
                    &crate::i18n_args!(
                        "atomic-number" => atomic_number.to_string(),
                        "mass-number" => mass_number.to_string(),
                    ),
                )
            ),
        }
    }
}

impl Error for QuickAddError {}

/// Return the natural default isotope used by quick add.
///
/// The `Unavailable` error carries the explicit reason that must be shown to a
/// user. This function does not check backend support.
pub fn quick_add_default_isotope_by_number(
    atomic_number: u8,
) -> Result<&'static Isotope, QuickAddError> {
    let element =
        element_by_number(atomic_number).ok_or(QuickAddError::UnknownElement { atomic_number })?;
    match element.quick_add {
        QuickAddAvailability::Available {
            default_mass_number,
        } => isotope_by_mass_number(atomic_number, default_mass_number).ok_or(
            QuickAddError::MissingDefaultIsotopeData {
                atomic_number,
                mass_number: default_mass_number,
            },
        ),
        QuickAddAvailability::Unavailable { reason } => Err(QuickAddError::Unavailable {
            atomic_number,
            symbol: element.symbol,
            reason,
        }),
    }
}

/// Compute `A = Z + N` with checked arithmetic.
///
/// Returns `None` for an invalid atomic number or arithmetic overflow. Success
/// is arithmetic only; use [`validate_neutron_count`] to require a tabulated
/// isotope mass entry.
pub fn mass_number_from_neutron_count(atomic_number: u8, neutron_count: u16) -> Option<u16> {
    if !is_valid_atomic_number(atomic_number) {
        return None;
    }
    u16::from(atomic_number).checked_add(neutron_count)
}

/// Compute `N = A - Z` with checked arithmetic.
///
/// Returns `None` for an invalid atomic number or `A < Z`. Success is
/// arithmetic only; use [`validate_isotope_mass_number`] to require a tabulated
/// isotope mass entry.
pub fn neutron_count_from_mass_number(atomic_number: u8, mass_number: u16) -> Option<u16> {
    if !is_valid_atomic_number(atomic_number) {
        return None;
    }
    mass_number.checked_sub(u16::from(atomic_number))
}

/// Error returned by isotope input validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IsotopeSelectionError {
    /// Atomic number is outside the represented table.
    UnknownElement {
        /// Supplied atomic number.
        atomic_number: u8,
    },
    /// Mass number is smaller than the number of protons, so `N` would be negative.
    MassNumberBelowAtomicNumber {
        /// Supplied atomic number.
        atomic_number: u8,
        /// Supplied mass number.
        mass_number: u16,
    },
    /// `Z + N` cannot fit in the mass-number representation.
    NeutronCountOverflow {
        /// Supplied atomic number.
        atomic_number: u8,
        /// Supplied neutron count.
        neutron_count: u16,
    },
    /// Arithmetic is valid but this dataset has no AME2020 mass row for the isotope.
    IsotopeNotInTable {
        /// Supplied atomic number.
        atomic_number: u8,
        /// Supplied mass number.
        mass_number: u16,
    },
}

impl fmt::Display for IsotopeSelectionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownElement { atomic_number } => {
                write!(
                    formatter,
                    "{}",
                    tr_args(
                        "data-unknown-atomic-number",
                        &crate::i18n_args!("atomic-number" => atomic_number.to_string()),
                    )
                )
            }
            Self::MassNumberBelowAtomicNumber {
                atomic_number,
                mass_number,
            } => write!(
                formatter,
                "{}",
                tr_args(
                    "data-isotope-mass-below-atomic-number",
                    &crate::i18n_args!(
                        "mass-number" => mass_number.to_string(),
                        "atomic-number" => atomic_number.to_string(),
                    ),
                )
            ),
            Self::NeutronCountOverflow {
                atomic_number,
                neutron_count,
            } => write!(
                formatter,
                "{}",
                tr_args(
                    "data-neutron-count-overflow",
                    &crate::i18n_args!(
                        "neutron-count" => neutron_count.to_string(),
                        "atomic-number" => atomic_number.to_string(),
                    ),
                )
            ),
            Self::IsotopeNotInTable {
                atomic_number,
                mass_number,
            } => write!(
                formatter,
                "{}",
                tr_args(
                    "data-isotope-not-in-table",
                    &crate::i18n_args!(
                        "atomic-number" => atomic_number.to_string(),
                        "mass-number" => mass_number.to_string(),
                    ),
                )
            ),
        }
    }
}

impl Error for IsotopeSelectionError {}

/// Validate an isotope selection by mass number and return its table entry.
pub fn validate_isotope_mass_number(
    atomic_number: u8,
    mass_number: u16,
) -> Result<&'static Isotope, IsotopeSelectionError> {
    if !is_valid_atomic_number(atomic_number) {
        return Err(IsotopeSelectionError::UnknownElement { atomic_number });
    }
    if mass_number < u16::from(atomic_number) {
        return Err(IsotopeSelectionError::MassNumberBelowAtomicNumber {
            atomic_number,
            mass_number,
        });
    }
    isotope_by_mass_number(atomic_number, mass_number).ok_or(
        IsotopeSelectionError::IsotopeNotInTable {
            atomic_number,
            mass_number,
        },
    )
}

/// Validate a neutron count by converting `N` to `A = Z + N` and requiring a
/// tabulated isotope mass row.
pub fn validate_neutron_count(
    atomic_number: u8,
    neutron_count: u16,
) -> Result<&'static Isotope, IsotopeSelectionError> {
    if !is_valid_atomic_number(atomic_number) {
        return Err(IsotopeSelectionError::UnknownElement { atomic_number });
    }
    let mass_number = u16::from(atomic_number).checked_add(neutron_count).ok_or(
        IsotopeSelectionError::NeutronCountOverflow {
            atomic_number,
            neutron_count,
        },
    )?;
    validate_isotope_mass_number(atomic_number, mass_number)
}

/// Whether a mass-number selection is present in the isotope table.
pub fn is_valid_isotope_mass_number(atomic_number: u8, mass_number: u16) -> bool {
    isotope_by_mass_number(atomic_number, mass_number).is_some()
}

/// Neutral input electron count `E = Z` for an element.
pub fn neutral_electron_count(atomic_number: u8) -> Option<u32> {
    is_valid_atomic_number(atomic_number).then_some(u32::from(atomic_number))
}

/// Input-ion charge in units of elementary charge, computed as `Z - E`.
///
/// Positive values are cations and negative values are anions. This is input
/// bookkeeping only; calculated partial charges are a separate concern.
pub fn input_ion_charge(atomic_number: u8, electron_count: u32) -> Option<i64> {
    if !is_valid_atomic_number(atomic_number) {
        return None;
    }
    Some(i64::from(atomic_number) - i64::from(electron_count))
}

/// Validation result for an input electron count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputElectronCountValidation {
    /// Atomic number Z.
    pub atomic_number: u8,
    /// Input electron count E.
    pub electron_count: u32,
    /// Input charge `Z - E` in units of elementary charge.
    pub charge_in_units_of_elementary_charge: i64,
    /// Whether `E == Z`.
    pub is_neutral: bool,
}

/// Error returned by input electron-count validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputElectronCountError {
    /// Atomic number is outside the represented table.
    UnknownElement {
        /// Supplied atomic number.
        atomic_number: u8,
    },
}

impl fmt::Display for InputElectronCountError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownElement { atomic_number } => {
                write!(
                    formatter,
                    "{}",
                    tr_args(
                        "data-unknown-atomic-number",
                        &crate::i18n_args!("atomic-number" => atomic_number.to_string()),
                    )
                )
            }
        }
    }
}

impl Error for InputElectronCountError {}

/// Validate input electron-count bookkeeping and compute input charge.
///
/// The `u32` type already rejects negative counts at the API boundary. This
/// data layer intentionally imposes no upper bound: chemical and backend
/// constraints are model-specific and must be validated by those layers rather
/// than invented here.
pub fn validate_input_electron_count(
    atomic_number: u8,
    electron_count: u32,
) -> Result<InputElectronCountValidation, InputElectronCountError> {
    let charge = input_ion_charge(atomic_number, electron_count)
        .ok_or(InputElectronCountError::UnknownElement { atomic_number })?;
    Ok(InputElectronCountValidation {
        atomic_number,
        electron_count,
        charge_in_units_of_elementary_charge: charge,
        is_neutral: electron_count == u32::from(atomic_number),
    })
}

/// Find the element occupying a canonical layout cell.
///
/// Returns `None` for empty cells and for the two f-block placeholder cells.
pub fn element_at_layout_position(row: u8, column: u8) -> Option<&'static Element> {
    ELEMENTS.iter().find(|element| {
        element.position.display_row == row && element.position.display_column == column
    })
}

/// Find a non-element f-block placeholder at a canonical layout cell.
pub fn layout_placeholder_at(row: u8, column: u8) -> Option<&'static LayoutPlaceholder> {
    PERIODIC_TABLE_LAYOUT
        .placeholders
        .iter()
        .find(|placeholder| placeholder.row == row && placeholder.column == column)
}
