//! Core types for versioned periodic-table and isotope reference data.
//!
//! The data layer deliberately separates **reference-data availability** from
//! **backend support**. A complete isotope entry does not imply that any
//! electronic-structure backend can simulate it.

use serde::Serialize;

/// Shared explanation used while per-element backend support remains unevaluated.
pub const NO_BACKEND_EVALUATED_REASON: &str = "per-element backend support has not been evaluated; backend support is unknown for every element";

/// Shared explanation for elements without representative natural isotopic composition.
pub const NO_NATURAL_ABUNDANCE_REASON: &str = "no defensible representative natural isotopic composition in the CIAAW 2021 adaptation used by this dataset";

/// Machine-readable version identity for this crate's reference dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DataVersion {
    /// Version of the Rust data schema. Increment when field semantics change.
    pub schema_major: u16,
    /// Backwards-compatible schema additions.
    pub schema_minor: u16,
    /// Schema patch version.
    pub schema_patch: u16,
    /// Semantic version of the packaged dataset content.
    pub dataset_release: &'static str,
    /// Upstream compilation from which scientific values were adapted.
    pub upstream_compilation: &'static str,
    /// Pinned upstream compilation release.
    pub upstream_release: &'static str,
}

/// Citation and retrieval metadata for one data source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SourceCitation {
    /// Short machine-readable source identifier.
    pub id: &'static str,
    /// Human-readable source title.
    pub title: &'static str,
    /// Author list or responsible organization.
    pub authors_or_organization: &'static str,
    /// Publication or release year.
    pub year: u16,
    /// Version, release, or retrieval identifier.
    pub version_or_release: &'static str,
    /// Canonical or retrieval URL.
    pub url: &'static str,
    /// Digital object identifier, when one is applicable.
    pub doi: Option<&'static str>,
    /// Date the upstream compilation was retrieved for this adaptation, ISO-8601.
    pub accessed: &'static str,
    /// License or terms note. This field is descriptive, not legal advice.
    pub license: &'static str,
}

/// A pinned upstream file used by the generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct UpstreamFilePin {
    /// Path within the upstream `periodictable` package.
    pub path: &'static str,
    /// Lowercase SHA-256 hex digest of the exact bytes used.
    pub sha256: &'static str,
}

/// Machine-readable provenance for the complete packaged dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DataProvenance {
    /// Public-domain compilation used as the immediate adaptation source.
    pub upstream_compilation: SourceCitation,
    /// Exact upstream files and SHA-256 pins used by the generator.
    pub upstream_file_pins: [UpstreamFilePin; 3],
    /// Primary isotope-mass evaluation underlying the compilation.
    pub isotope_masses: SourceCitation,
    /// Atomic-weight and isotopic-composition source underlying the compilation.
    pub atomic_weights_and_abundances: SourceCitation,
    /// Covalent-radius publication underlying the compilation.
    pub covalent_radii: SourceCitation,
    /// Provenance of the display colors. Colors are presentation data, not measurements.
    pub colors: SourceCitation,
    /// License caveats in machine-readable text.
    pub license_notes: &'static str,
    /// Adaptation decisions needed to convert source tables into this representation.
    pub adaptation_notes: &'static str,
    /// Known retrieval and interpretation limitations.
    pub retrieval_limitations: &'static str,
}

/// Unit and representation semantics for numeric values in this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct UnitSemantics {
    /// Semantics of [`AtomicMass::mass_u`] and [`AtomicMass::uncertainty_u`].
    pub isotope_mass: &'static str,
    /// Semantics of [`StandardAtomicWeight`].
    pub standard_atomic_weight: &'static str,
    /// Semantics of [`NaturalAbundance`].
    pub natural_abundance: &'static str,
    /// Semantics of [`CovalentRadius`].
    pub covalent_radius: &'static str,
    /// Semantics of [`RgbColor`].
    pub color: &'static str,
    /// Semantics of [`PeriodicTablePosition`].
    pub periodic_table_position: &'static str,
    /// Semantics of input electron-count and input-ion-charge helpers.
    pub input_electron_count_and_charge: &'static str,
}

/// An sRGB color encoded as 8-bit red, green and blue components.
///
/// Colors in this dataset are visualization choices. They are not scientific
/// measurements and must not be used as the sole carrier of availability state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RgbColor {
    /// Red component, 0-255.
    pub red: u8,
    /// Green component, 0-255.
    pub green: u8,
    /// Blue component, 0-255.
    pub blue: u8,
}

impl RgbColor {
    /// Construct an sRGB color.
    pub const fn new(red: u8, green: u8, blue: u8) -> Self {
        Self { red, green, blue }
    }

    /// Return `[red, green, blue]`.
    pub const fn as_array(self) -> [u8; 3] {
        [self.red, self.green, self.blue]
    }
}

/// Periodic-table column-region classification used only by the selected display layout.
///
/// This is not a claim about every element's precise electronic-structure block;
/// for example helium is in the rightmost display column even though it is often
/// chemically discussed with s-block behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum DisplayBlock {
    /// s-block display classification.
    S,
    /// p-block display classification.
    P,
    /// d-block display classification.
    D,
    /// f-block display classification.
    F,
}

/// Chemical period/group and display-grid position for one element.
///
/// `group` is the conventional 1-18 display group only where this dataset can
/// assign one without inventing f-block membership. It is `Some(3)` for La and
/// Ac solely as this layout's common display convention (the precise membership
/// of group 3 is a known IUPAC debate) and `None` for the other detached
/// f-block members. `display_row` and `display_column` are always present and
/// use [`crate::data::PERIODIC_TABLE_LAYOUT`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PeriodicTablePosition {
    /// Chemical period, 1-7.
    pub period: u8,
    /// Conventional display group where defensible, 1-18.
    pub group: Option<u8>,
    /// Display row in the split f-block layout, 1-9.
    pub display_row: u8,
    /// Display column in the split f-block layout, 1-18.
    pub display_column: u8,
    /// Display column-region classification.
    pub display_block: DisplayBlock,
}

/// A non-element placeholder cell in the periodic-table display grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LayoutPlaceholder {
    /// Display row of the placeholder.
    pub row: u8,
    /// Display column of the placeholder.
    pub column: u8,
    /// First atomic number in the detached series represented by the placeholder.
    pub first_atomic_number: u8,
    /// Last atomic number in the detached series represented by the placeholder.
    pub last_atomic_number: u8,
    /// Short label suitable for the placeholder cell.
    pub label: &'static str,
}

/// Metadata for the canonical display layout used by [`PeriodicTablePosition`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PeriodicTableLayout {
    /// Stable machine-readable layout identifier.
    pub id: &'static str,
    /// Total display rows, excluding any visual spacer a UI may add.
    pub rows: u8,
    /// Total display columns.
    pub columns: u8,
    /// Rows that correspond directly to chemical periods.
    pub main_period_rows: u8,
    /// Detached row containing La-Lu.
    pub detached_lanthanide_row: u8,
    /// Detached row containing Ac-Lr.
    pub detached_actinide_row: u8,
    /// Placeholder cells in the main table for detached series.
    pub placeholders: [LayoutPlaceholder; 2],
    /// Human-readable layout policy.
    pub notes: &'static str,
}

/// Canonical split-f-block 18-column layout.
///
/// Rows 1-7 are chemical periods. Elements La-Lu occupy row 8, columns 3-17,
/// and Ac-Lr occupy row 9, columns 3-17. Consequently row 6/column 3 and
/// row 7/column 3 are placeholders rather than element cells. This is a common
/// educational rendering choice; it is display metadata, not a claim settling
/// the composition of group 3.
pub const PERIODIC_TABLE_LAYOUT: PeriodicTableLayout = PeriodicTableLayout {
    id: "split-f-block-18-column-v1",
    rows: 9,
    columns: 18,
    main_period_rows: 7,
    detached_lanthanide_row: 8,
    detached_actinide_row: 9,
    placeholders: [
        LayoutPlaceholder {
            row: 6,
            column: 3,
            first_atomic_number: 57,
            last_atomic_number: 71,
            label: "La-Lu",
        },
        LayoutPlaceholder {
            row: 7,
            column: 3,
            first_atomic_number: 89,
            last_atomic_number: 103,
            label: "Ac-Lr",
        },
    ],
    notes: "rows 1-7 are chemical periods; La-Lu and Ac-Lr are shown in detached rows 8 and 9 at columns 3-17; placeholders occupy period 6/7 column 3",
};

/// Availability of scientific reference data for an element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ScientificDataSupport {
    /// Representative natural isotopic composition, a standard atomic weight,
    /// detailed isotope masses, and a sourced covalent radius are available.
    NaturalCompositionAvailable,
    /// AME2020 isotope mass entries exist, but representative natural
    /// composition is absent, so no natural default isotope is defensible.
    /// Other element-level data such as covalent radius may still be present.
    NoRepresentativeNaturalComposition,
}

/// Backend support for an element, deliberately independent of reference data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum BackendSupport {
    /// No backend comparison or validation has been performed yet.
    NotEvaluated {
        /// Actionable explanation suitable for display.
        reason: &'static str,
    },
    /// A named backend has explicitly validated the element.
    Supported {
        /// Backend/version identifier.
        backend: &'static str,
    },
    /// A named backend rejects or cannot validate the element.
    Unsupported {
        /// Backend/version identifier.
        backend: &'static str,
        /// Actionable explanation suitable for display.
        reason: &'static str,
    },
}

/// Whether quick add can select a natural default isotope.
///
/// `Available` means only that reference data justify a default. It does not
/// mean a backend can simulate the element; inspect [`Element::backend_support`]
/// separately.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum QuickAddAvailability {
    /// Quick add may use this naturally abundant mass number.
    Available {
        /// Mass number of the most abundant representative natural isotope.
        default_mass_number: u16,
    },
    /// Quick add must be disabled for the supplied reason.
    Unavailable {
        /// Actionable explanation suitable for display.
        reason: &'static str,
    },
}

impl QuickAddAvailability {
    /// Whether a default natural isotope is available.
    pub const fn is_available(self) -> bool {
        matches!(self, Self::Available { .. })
    }

    /// The default mass number when available.
    pub const fn default_mass_number(self) -> Option<u16> {
        match self {
            Self::Available {
                default_mass_number,
            } => Some(default_mass_number),
            Self::Unavailable { .. } => None,
        }
    }

    /// The unavailable reason when unavailable.
    pub const fn unavailable_reason(self) -> Option<&'static str> {
        match self {
            Self::Available { .. } => None,
            Self::Unavailable { reason } => Some(reason),
        }
    }
}

/// CIAAW standard atomic weight information.
///
/// The central value is the abridged value used by python-periodictable. It is
/// intentionally rounded for display and need not be the midpoint of, or even
/// lie exactly inside, a narrow conventional interval. When CIAAW gives a
/// conventional interval for normal terrestrial material, it is retained
/// separately rather than pretending the abridged value is exact.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct StandardAtomicWeight {
    /// Abridged standard atomic weight as a dimensionless relative atomic mass.
    /// The numerical value is equivalent to the mean atomic mass in `u` for one atom.
    pub abridged_value_dimensionless: f64,
    /// Tabulated uncertainty of the abridged dimensionless value.
    pub uncertainty_dimensionless: Option<f64>,
    /// Inclusive conventional interval `[low, high]`, dimensionless.
    pub conventional_interval_dimensionless: Option<[f64; 2]>,
    /// CIAAW annotation letters preserved from the upstream table, space-separated.
    pub annotations: &'static str,
}

/// Evidence category for a covalent-radius value.
///
/// Every Cordero radius is an evaluated average rather than a direct measurement
/// of "the" atomic radius. This enum distinguishes rows backed by multiple
/// tabulated measurements from rows the source itself handles as zero/one-measurement
/// cases whose zero uncertainty must not be interpreted as exactness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum CovalentRadiusEvidence {
    /// Source table reports multiple measurements and a nonzero evaluation uncertainty.
    EvaluatedFromMeasurements,
    /// Source table reports zero or one measurements, or assigns zero uncertainty
    /// because measurements are insufficient. Treat as estimated/interpolated.
    FewOrNoDirectMeasurements,
}

/// Covalent radius selected from Cordero et al. (2008).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct CovalentRadius {
    /// Radius in angstrom.
    pub radius_angstrom: f64,
    /// Reported uncertainty in angstrom. Zero is preserved from the source and
    /// can indicate zero or one measurements; it must not be read as exactness.
    pub uncertainty_angstrom: f64,
    /// Number of measurements in the source table, or zero when not reported.
    pub measurement_count: u16,
    /// Whether the value is an evaluated multi-measurement average or a sparse-data estimate.
    pub evidence: CovalentRadiusEvidence,
    /// Spin/hybridization selection note for elements with alternate source rows.
    pub selection_note: Option<&'static str>,
}

/// Whether an AME2020 mass is flagged as including non-experimental input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum MassDetermination {
    /// No AME2020 non-experimental flag was present in the adapted table.
    Evaluated,
    /// AME2020 marks the value as not solely derived from experiment.
    IncludesNonExperimental,
}

/// Atomic mass of one isotope.
///
/// This is the AME-style mass of a neutral atom in unified atomic mass units,
/// not the mass of a bare nucleus and not the integer mass number.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct AtomicMass {
    /// Central mass value in unified atomic mass units.
    pub mass_u: f64,
    /// Evaluated uncertainty in unified atomic mass units when available.
    pub uncertainty_u: Option<f64>,
    /// Experimental/non-experimental flag propagated from AME2020.
    pub determination: MassDetermination,
}

/// Representative natural abundance as an amount (atom) fraction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct NaturalAbundance {
    /// Representative amount fraction in the inclusive range 0-1. Values for an
    /// element are normalized to sum to one, following python-periodictable.
    pub atom_fraction: f64,
    /// Uncertainty in the amount fraction. For interval-only CIAAW data this is
    /// the rectangular-equivalent one-sigma value used by python-periodictable,
    /// after normalization; it is not a mass fraction and not a half-width.
    pub uncertainty_atom_fraction: Option<f64>,
}

/// One isotope mass entry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Isotope {
    /// Atomic number Z.
    pub atomic_number: u8,
    /// Mass number A (total nucleons).
    pub mass_number: u16,
    /// Neutron count N, with `A = Z + N` for every generated row.
    pub neutron_count: u16,
    /// Neutral atomic mass in unified atomic mass units.
    pub atomic_mass: AtomicMass,
    /// Representative natural amount fraction, or `None` when the isotope is not
    /// part of the CIAAW representative natural composition.
    pub natural_abundance: Option<NaturalAbundance>,
}

/// Static reference data for one element.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Element {
    /// Atomic number Z, 1-118.
    pub atomic_number: u8,
    /// Canonical element symbol using conventional capitalization.
    pub symbol: &'static str,
    /// English element name in lowercase, matching IUPAC prose style.
    pub name: &'static str,
    /// Standard atomic weight where CIAAW data make one defensible.
    pub standard_atomic_weight: Option<StandardAtomicWeight>,
    /// Visualization color in sRGB. Not scientific data.
    pub color: RgbColor,
    /// Scientific reference-data support status.
    pub scientific_data_support: ScientificDataSupport,
    /// Backend support status. Currently all rows are `NotEvaluated`.
    pub backend_support: BackendSupport,
    /// Covalent radius where Cordero et al. provide one (Z <= 96).
    pub covalent_radius: Option<CovalentRadius>,
    /// Chemical and display position.
    pub position: PeriodicTablePosition,
    /// Scientific quick-add availability. Backend support remains separate.
    pub quick_add: QuickAddAvailability,
}

impl Element {
    /// Whether reference data justify quick add. This ignores backend support.
    pub const fn scientific_quick_add_available(&self) -> bool {
        self.quick_add.is_available()
    }
}
