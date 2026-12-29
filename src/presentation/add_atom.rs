//! UI-independent form state machine for adding one atom.
//!
//! This module backs the two atom-creation workflows of the binding
//! implementation decisions without depending on any UI toolkit:
//!
//! * **Quick add** uses the most abundant representative natural isotope,
//!   adds `Z` electrons (the neutral input configuration), and selects the
//!   automatic lowest valid total-system multiplicity. Quick add is disabled
//!   when the reference data have no defensible natural default, and the
//!   reason is exposed verbatim so a UI can present it.
//! * **Detailed add** offers explicit isotope selection through synchronized
//!   mass-number/neutron-count text inputs, a configurable atom input electron
//!   count, and automatic/manual toggles for both the atom fragment
//!   multiplicity intent and the resulting total-system multiplicity.
//!   Explicit convenience shortcuts can reset the electron count to the
//!   neutral input `E = Z` and select the representative natural-default
//!   isotope; both write through the same inspectable text inputs and the
//!   same validation path as typed input, and the isotope shortcut refuses
//!   with the carried reference-data reason when no natural default exists.
//!
//! # Honesty boundaries
//!
//! * The automatic multiplicity choice is singlet for an even electron count
//!   and doublet for an odd count. It is the mathematically lowest valid
//!   input value only; it is **not** a claim that this is the electronic
//!   ground state, here or anywhere else in this module.
//! * The atom fragment multiplicity is configured **input intent** for the
//!   isolated fragment. A future backend may be unable to impose that fragment
//!   spin on the combined system. Only the total-system multiplicity controls
//!   the combined calculation; this module keeps the two strictly separate.
//! * Backend support is currently [`BackendSupport::NotEvaluated`] for every
//!   element and is surfaced, never implied. Successful form validation means
//!   only that the input is internally consistent and covered by the
//!   tabulated reference data. It does **not** mean any electronic-structure
//!   backend can simulate the result.
//! * Numeric input fields keep their raw text. Invalid text is retained
//!   verbatim for correction and reported through structured, actionable
//!   validation errors; the form never silently rewrites a field the user is
//!   editing. Synchronized companion fields are only updated as the direct,
//!   visible consequence of a valid edit in the edited field.
//! * The optional Bohr-style diagram model is a flat educational schematic:
//!   simple circular shell guides and sequential `2n²` shell filling are not
//!   quantum orbital shapes, calculated electronic structure, lone-pair or
//!   hybridization information, nuclear geometry, or backend validation.
//!   Individual nucleon markers are used only below mass number 40; at 40 and
//!   above the nucleus is simplified to one labeled marker for legibility.
//!
//! # Example
//!
//! ```
//! use interactive_qc::data::element_by_symbol;
//! use interactive_qc::domain::{Position, Velocity};
//! use interactive_qc::presentation::add_atom::{AddAtomForm, FinishContext};
//!
//! let carbon = element_by_symbol("C").expect("carbon is in the table");
//! let form = AddAtomForm::quick_add(carbon);
//!
//! let context = FinishContext::new(
//!     Position::new(0.0, 0.0, 0.0).expect("finite"),
//!     Velocity::zero(),
//!     0, // the scene is empty before the atom is added
//! );
//! let addition = form.finish(context).expect("quick add of carbon is valid");
//! assert_eq!(addition.atom_spec().input_electron_count(), 6);
//! assert_eq!(addition.atom_spec().species().mass_number(), 12);
//! ```

use crate::i18n::{tr, tr_args};
use std::error::Error;
use std::fmt;

use crate::data::{
    BackendSupport, Element, Isotope, IsotopeSelectionError, QuickAddAvailability, QuickAddError,
    isotopes_for_element, mass_number_from_neutron_count, neutron_count_from_mass_number,
    quick_add_default_isotope_by_number, validate_isotope_mass_number, validate_neutron_count,
};
use crate::domain::{
    AtomSpec, DomainCommand, DomainError, Multiplicity, MultiplicitySelection, NuclearSpecies,
    Position, Velocity, lowest_valid_multiplicity, validate_multiplicity,
};

/// Which atom-creation workflow the form is running.
///
/// Switching modes never discards detailed-add input; the detailed state is
/// retained so the user can compare or correct entries across mode switches.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AddAtomMode {
    /// Natural default isotope, `Z` electrons, automatic lowest valid
    /// total-system multiplicity. No detailed input is consulted.
    Quick,
    /// Fully configurable isotope, electron count, fragment multiplicity
    /// intent and resulting total-system multiplicity selection.
    Detailed,
}

/// Automatic/manual toggle state of one multiplicity input.
///
/// `AutomaticLowestValid` is exactly the mathematically lowest compatible
/// multiplicity for the relevant electron count (singlet for even, doublet
/// for odd). It is not a predicted or claimed ground state.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum MultiplicityInputMode {
    /// Use the lowest mathematically valid multiplicity for the relevant
    /// electron count, without claiming energetic preference.
    AutomaticLowestValid,
    /// Validate and use the multiplicity typed into the manual text input.
    Manual,
}

/// Mass-number threshold for the schematic nucleus drawing model.
///
/// Mass numbers strictly below this limit use individually distinguishable
/// proton/neutron markers. At this limit and above the nucleus is represented
/// by one simplified marker so the preview remains legible and deterministic.
pub const BOHR_INDIVIDUAL_NUCLEON_MASS_NUMBER_LIMIT: u16 = 40;

/// Rendering-model selection for the schematic nucleus.
///
/// This is purely a presentation model. It makes no claim about nuclear
/// geometry, nucleon positions, nuclear stability, or backend support.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum BohrNucleusRenderingModel {
    /// Draw individual clustered proton and neutron markers. This model is
    /// selected only for mass numbers below
    /// [`BOHR_INDIVIDUAL_NUCLEON_MASS_NUMBER_LIMIT`].
    IndividualNucleons {
        /// Proton count `Z`.
        proton_count: u16,
        /// Neutron count `N`.
        neutron_count: u16,
    },
    /// Draw one simplified nucleus marker labeled with nucleon counts. This
    /// model is selected for mass numbers at or above
    /// [`BOHR_INDIVIDUAL_NUCLEON_MASS_NUMBER_LIMIT`].
    SimplifiedNucleus {
        /// Proton count `Z`.
        proton_count: u16,
        /// Neutron count `N`.
        neutron_count: u16,
    },
}

impl BohrNucleusRenderingModel {
    /// Select the nucleus rendering model for a tabulated isotope.
    ///
    /// The threshold is strict: `A < 40` is individual and `A >= 40` is
    /// simplified. The isotope row supplies both counts; no independent
    /// nuclear-structure inference is performed.
    pub fn for_isotope(isotope: &Isotope) -> Self {
        let proton_count = u16::from(isotope.atomic_number);
        let neutron_count = isotope.neutron_count;
        if isotope.mass_number < BOHR_INDIVIDUAL_NUCLEON_MASS_NUMBER_LIMIT {
            Self::IndividualNucleons {
                proton_count,
                neutron_count,
            }
        } else {
            Self::SimplifiedNucleus {
                proton_count,
                neutron_count,
            }
        }
    }

    /// Proton count `Z` represented by either rendering model.
    pub const fn proton_count(self) -> u16 {
        match self {
            Self::IndividualNucleons { proton_count, .. }
            | Self::SimplifiedNucleus { proton_count, .. } => proton_count,
        }
    }

    /// Neutron count `N` represented by either rendering model.
    pub const fn neutron_count(self) -> u16 {
        match self {
            Self::IndividualNucleons { neutron_count, .. }
            | Self::SimplifiedNucleus { neutron_count, .. } => neutron_count,
        }
    }

    /// Total nucleon count `Z + N` represented by the model.
    pub const fn nucleon_count(self) -> u16 {
        self.proton_count() + self.neutron_count()
    }

    /// Whether individual proton/neutron markers should be drawn.
    pub const fn is_individual(self) -> bool {
        matches!(self, Self::IndividualNucleons { .. })
    }
}

/// Occupancy of one shell in the simplified educational Bohr filling model.
///
/// `capacity` is the simplified `2n²` capacity of shell number `n`. This is a
/// schematic filling rule only; it is not the quantum electron configuration
/// of any real atom and must not be presented as one, especially for heavy
/// atoms.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct BohrShellFill {
    shell_number: u32,
    capacity: u64,
    electron_count: u32,
}

impl BohrShellFill {
    /// One-based shell number `n`.
    pub const fn shell_number(self) -> u32 {
        self.shell_number
    }

    /// Simplified educational capacity `2n²` of this shell.
    pub const fn capacity(self) -> u64 {
        self.capacity
    }

    /// Electrons assigned to this shell by the sequential schematic fill.
    pub const fn electron_count(self) -> u32 {
        self.electron_count
    }
}

/// Distribute electrons sequentially through simplified Bohr shell capacities.
///
/// Shell number `n` has capacity `2n²`; electrons fill shell 1 completely,
/// then shell 2, and so on. The input count is represented exactly in the sum
/// of the returned shell occupancies, even when it is chemically unrealistic.
/// Zero electrons returns an empty vector because no shell has nonzero
/// occupancy. The algorithm is deterministic and UI-independent.
///
/// This helper deliberately does **not** implement aufbau ordering, subshell
/// angular shapes, lone pairs, hybridization, or a quantum electron
/// configuration. It exists only to make a clearly labeled educational sketch
/// testable.
pub fn educational_bohr_shell_filling(electron_count: u32) -> Vec<BohrShellFill> {
    let mut shells = Vec::new();
    let mut remaining = electron_count;
    let mut shell_number = 1_u32;
    while remaining > 0 {
        let n = u64::from(shell_number);
        let capacity = 2_u64 * n * n;
        let shell_electron_count = u64::from(remaining).min(capacity) as u32;
        shells.push(BohrShellFill {
            shell_number,
            capacity,
            electron_count: shell_electron_count,
        });
        remaining -= shell_electron_count;
        shell_number += 1;
    }
    shells
}

/// UI-independent data model behind the flat schematic Bohr-style preview.
///
/// Every value is input/reference-data bookkeeping: `Z` is the atomic number,
/// `N = A - Z` comes from the selected tabulated isotope row, the mass in `u`
/// is the AME2020 neutral atomic mass (distinct from integer mass number
/// `A`), and charge is exactly `Z - E` in units of elementary charge. The
/// model does not calculate electronic structure or partial atomic charge.
#[derive(Clone, Debug, PartialEq)]
pub struct BohrAtomDiagramModel {
    atomic_number: u8,
    mass_number: u16,
    neutron_count: u16,
    neutral_atomic_mass_u: f64,
    electron_count: u32,
    input_charge_e: i64,
    nucleus_rendering: BohrNucleusRenderingModel,
    shell_filling: Vec<BohrShellFill>,
}

impl BohrAtomDiagramModel {
    /// Construct the schematic model from a tabulated isotope and an input
    /// electron count. The isotope row is never invented by this constructor.
    pub fn new(isotope: &Isotope, electron_count: u32) -> Self {
        let atomic_number = isotope.atomic_number;
        Self {
            atomic_number,
            mass_number: isotope.mass_number,
            neutron_count: isotope.neutron_count,
            neutral_atomic_mass_u: isotope.atomic_mass.mass_u,
            electron_count,
            input_charge_e: i64::from(atomic_number) - i64::from(electron_count),
            nucleus_rendering: BohrNucleusRenderingModel::for_isotope(isotope),
            shell_filling: educational_bohr_shell_filling(electron_count),
        }
    }

    /// Atomic number and proton count `Z`.
    pub const fn atomic_number(&self) -> u8 {
        self.atomic_number
    }

    /// Proton count `Z` as a `u16`, matching the nucleus model.
    pub const fn proton_count(&self) -> u16 {
        self.atomic_number as u16
    }

    /// Integer mass number `A` (total nucleon count), not a mass in `u`.
    pub const fn mass_number(&self) -> u16 {
        self.mass_number
    }

    /// Neutron count `N = A - Z` from the selected tabulated isotope row.
    pub const fn neutron_count(&self) -> u16 {
        self.neutron_count
    }

    /// Tabulated neutral atomic mass in unified atomic mass units.
    ///
    /// This is intentionally distinct from integer mass number `A` and is not
    /// a bare nuclear mass.
    pub const fn neutral_atomic_mass_u(&self) -> f64 {
        self.neutral_atomic_mass_u
    }

    /// Input electron count `E` used by the schematic filling model.
    pub const fn electron_count(&self) -> u32 {
        self.electron_count
    }

    /// Exact input bookkeeping charge `Z - E` in units of elementary charge.
    /// Positive values are cations and negative values are anions; this is not
    /// a calculated partial atomic charge.
    pub const fn input_charge_e(&self) -> i64 {
        self.input_charge_e
    }

    /// Nucleus rendering model selected by the strict mass-number threshold.
    pub const fn nucleus_rendering(&self) -> BohrNucleusRenderingModel {
        self.nucleus_rendering
    }

    /// Sequential simplified shell occupancy. See
    /// [`educational_bohr_shell_filling`] for the deliberate honesty boundary.
    pub fn shell_filling(&self) -> &[BohrShellFill] {
        &self.shell_filling
    }
}

/// Which form values supplied a schematic Bohr-style preview.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum BohrAtomValueSource {
    /// Representative natural-default isotope and neutral input `E = Z`, as
    /// used by quick add or by an element hover without detailed input.
    RepresentativeNaturalDefaultNeutralInput,
    /// Currently entered detailed-form isotope inputs and atom input electron
    /// count. These are input bookkeeping values, not validated electronic
    /// structure.
    DetailedFormCurrentInput,
}

/// A constructible schematic preview plus the source of its values.
#[derive(Clone, Debug, PartialEq)]
pub struct BohrAtomPreview {
    model: BohrAtomDiagramModel,
    value_source: BohrAtomValueSource,
}

impl BohrAtomPreview {
    /// UI-independent diagram model.
    pub const fn model(&self) -> &BohrAtomDiagramModel {
        &self.model
    }

    /// Which form values supplied the diagram model.
    pub const fn value_source(&self) -> BohrAtomValueSource {
        self.value_source
    }
}

/// Why a schematic Bohr-style preview cannot be constructed honestly.
///
/// These cases intentionally do not substitute a different isotope or a
/// neutral electron count while the user is editing detailed input.
#[derive(Clone, Debug, PartialEq)]
pub enum BohrAtomPreviewUnavailable {
    /// Quick/natural-default input has no defensible representative natural
    /// isotope (or the static reference data are inconsistent). The original
    /// error carries the user-presentable reference-data explanation.
    NaturalDefault {
        /// Reference-data selection error.
        error: QuickAddError,
    },
    /// Detailed mass-number and neutron-count inputs do not consistently
    /// identify one tabulated isotope.
    IsotopeInputUnavailable,
    /// Detailed electron-count input does not parse as a non-negative whole
    /// number representable as `u32`.
    ElectronCountInputUnavailable,
    /// Both the detailed isotope inputs and electron-count input are
    /// unavailable.
    IsotopeAndElectronCountInputUnavailable,
}

/// Detailed-add editable state. Text is stored verbatim, including invalid
/// input, so the user can correct rather than retype it.
#[derive(Clone, Debug)]
struct DetailedAddState {
    /// Verbatim mass-number input `A` (total nucleons).
    mass_number_text: String,
    /// Verbatim neutron-count input `N`, synchronized with `A` by `A = Z + N`.
    neutron_count_text: String,
    /// Verbatim atom input electron count `E`.
    electron_count_text: String,
    /// Automatic/manual toggle for the fragment multiplicity intent.
    fragment_multiplicity_mode: MultiplicityInputMode,
    /// Verbatim manual fragment multiplicity input.
    fragment_multiplicity_text: String,
    /// Automatic/manual toggle for the resulting total-system multiplicity.
    total_multiplicity_mode: MultiplicityInputMode,
    /// Verbatim manual total-system multiplicity input.
    total_multiplicity_text: String,
}

impl DetailedAddState {
    /// Initial detailed state for `element`.
    ///
    /// The isotope inputs are prefilled with the most abundant representative
    /// natural isotope when the reference data justify one — the same default
    /// quick add uses. When no natural default is defensible both isotope
    /// inputs start empty and the user must make an explicit selection; no
    /// substitute default is invented. The electron count starts at the
    /// neutral input `E = Z` and both multiplicities start automatic.
    fn new(element: &Element) -> Self {
        let (mass_number_text, neutron_count_text) =
            match quick_add_default_isotope_by_number(element.atomic_number) {
                Ok(isotope) => (
                    isotope.mass_number.to_string(),
                    isotope.neutron_count.to_string(),
                ),
                Err(_) => (String::new(), String::new()),
            };
        Self {
            mass_number_text,
            neutron_count_text,
            electron_count_text: element.atomic_number.to_string(),
            fragment_multiplicity_mode: MultiplicityInputMode::AutomaticLowestValid,
            fragment_multiplicity_text: String::new(),
            total_multiplicity_mode: MultiplicityInputMode::AutomaticLowestValid,
            total_multiplicity_text: String::new(),
        }
    }
}

/// UI-independent state machine backing the quick-add and detailed-add atom
/// creation workflows for one element.
///
/// The form is constructed for a specific [`Element`] of the reference table,
/// so unknown atomic numbers are unrepresentable by construction. A UI feeds
/// text edits and toggle changes into the form, queries
/// [`Self::validation_errors`] for live feedback, and calls [`Self::finish`]
/// when the placement (position/velocity) is known. Finishing never mutates
/// the form, so a rejected finish loses nothing and input can be corrected.
///
/// Nothing in this form asserts backend support: a valid form output is input
/// bookkeeping only, and [`Self::backend_support`] is always surfaced for
/// display alongside it.
#[derive(Clone, Debug)]
pub struct AddAtomForm {
    element: &'static Element,
    mode: AddAtomMode,
    detailed: DetailedAddState,
}

impl AddAtomForm {
    /// Creates a form in quick-add mode for `element`.
    ///
    /// Quick add may still be unavailable for this element when no natural
    /// default isotope is defensible; inspect [`Self::quick_add_availability`]
    /// to disable the control and show the reason.
    pub fn quick_add(element: &'static Element) -> Self {
        Self::new(element, AddAtomMode::Quick)
    }

    /// Creates a form in detailed-add mode for `element`.
    pub fn detailed_add(element: &'static Element) -> Self {
        Self::new(element, AddAtomMode::Detailed)
    }

    fn new(element: &'static Element, mode: AddAtomMode) -> Self {
        Self {
            element,
            mode,
            detailed: DetailedAddState::new(element),
        }
    }

    /// The element this form configures.
    pub const fn element(&self) -> &'static Element {
        self.element
    }

    /// Atomic number `Z` of the configured element.
    pub const fn atomic_number(&self) -> u8 {
        self.element.atomic_number
    }

    /// Current workflow mode.
    pub const fn mode(&self) -> AddAtomMode {
        self.mode
    }

    /// Switches the workflow mode. Detailed-add input is retained in either
    /// direction.
    pub fn set_mode(&mut self, mode: AddAtomMode) {
        self.mode = mode;
    }

    /// Reference-data quick-add availability for this element.
    ///
    /// When this is [`QuickAddAvailability::Unavailable`], quick add must be
    /// disabled and the carried reason shown to the user. This is
    /// reference-data availability only; it says nothing about backend
    /// support, which is currently unevaluated for every element.
    pub const fn quick_add_availability(&self) -> QuickAddAvailability {
        self.element.quick_add
    }

    /// Backend support for this element as recorded in the reference data.
    ///
    /// This is currently [`BackendSupport::NotEvaluated`] for every element
    /// because no backend has been selected or validated. It is exposed so a
    /// UI can display it honestly; it must never be upgraded, inferred or
    /// hidden by this layer.
    pub const fn backend_support(&self) -> BackendSupport {
        self.element.backend_support
    }

    /// All AME2020 isotope rows tabulated for this element, sorted by mass
    /// number.
    ///
    /// This is the explicit selection set for detailed add. Presence of a row
    /// means only that a mass evaluation exists; it implies neither natural
    /// occurrence, nor stability, nor backend support.
    pub fn tabulated_isotopes(&self) -> &'static [Isotope] {
        isotopes_for_element(self.element.atomic_number)
            .expect("form elements always come from the represented table")
    }

    /// Verbatim mass-number input text.
    pub fn mass_number_text(&self) -> &str {
        &self.detailed.mass_number_text
    }

    /// Replaces the mass-number input text verbatim.
    ///
    /// When the new text parses as a whole number `A` with `A >= Z`, the
    /// neutron-count input is synchronized to `N = A - Z` as the direct,
    /// visible consequence of this edit. The mass-number text itself is never
    /// rewritten, and the neutron-count input is left untouched when the
    /// arithmetic is impossible (unparsable text or `A < Z`).
    pub fn set_mass_number_text(&mut self, text: impl Into<String>) {
        let text = text.into();
        if let Ok(mass_number) = parse_lenient_u16(&text)
            && let Some(neutron_count) =
                neutron_count_from_mass_number(self.element.atomic_number, mass_number)
        {
            self.detailed.neutron_count_text = neutron_count.to_string();
        }
        self.detailed.mass_number_text = text;
    }

    /// Verbatim neutron-count input text.
    pub fn neutron_count_text(&self) -> &str {
        &self.detailed.neutron_count_text
    }

    /// Replaces the neutron-count input text verbatim.
    ///
    /// When the new text parses as a whole number `N` and `A = Z + N` fits the
    /// representation, the mass-number input is synchronized to that `A`. The
    /// neutron-count text itself is never rewritten, and the mass-number input
    /// is left untouched when the arithmetic is impossible.
    pub fn set_neutron_count_text(&mut self, text: impl Into<String>) {
        let text = text.into();
        if let Ok(neutron_count) = parse_lenient_u16(&text)
            && let Some(mass_number) =
                mass_number_from_neutron_count(self.element.atomic_number, neutron_count)
        {
            self.detailed.mass_number_text = mass_number.to_string();
        }
        self.detailed.neutron_count_text = text;
    }

    /// Verbatim atom input electron-count text.
    pub fn electron_count_text(&self) -> &str {
        &self.detailed.electron_count_text
    }

    /// Replaces the atom input electron-count text verbatim. No upper bound
    /// is imposed beyond the `u32` representation, matching the data layer:
    /// chemical and backend limits are validated by their own layers rather
    /// than invented here.
    pub fn set_electron_count_text(&mut self, text: impl Into<String>) {
        self.detailed.electron_count_text = text.into();
    }

    /// Resets the electron-count input to the neutral input configuration
    /// `E = Z`. This is an explicit user-level convenience action, not a
    /// silent rewrite.
    pub fn reset_electron_count_to_neutral(&mut self) {
        self.detailed.electron_count_text = self.element.atomic_number.to_string();
    }

    /// Reference-data availability of the representative natural-default
    /// isotope for this element.
    ///
    /// This is the same default quick add uses: the most abundant
    /// representative natural isotope, where the reference data justify one.
    /// It is exposed so a UI can decide whether the detailed-add natural
    /// default shortcut is available and present the carried reason when it
    /// is not. A returned row is AME2020/CIAAW reference data only: it
    /// implies neither stability nor backend support, and natural abundance
    /// is representative rather than universal.
    pub fn natural_default_isotope(&self) -> Result<&'static Isotope, QuickAddError> {
        quick_add_default_isotope_by_number(self.element.atomic_number)
    }

    /// Selects the representative natural-default isotope in the detailed
    /// isotope inputs.
    ///
    /// This is an explicit user-level convenience action, not a silent
    /// rewrite: the mass-number input is set to the default mass number
    /// exactly as if the user had typed it, so the neutron-count input
    /// synchronizes as the direct, visible consequence and both inputs are
    /// still validated through the ordinary detailed-add validation path.
    /// Nothing about validation is bypassed; in particular a data-inconsistent
    /// default would still fail validation rather than produce output.
    ///
    /// When the reference data carry no defensible natural default the form
    /// is left completely untouched and the error carrying the
    /// user-presentable reason is returned; no substitute isotope is ever
    /// invented.
    pub fn select_natural_default_isotope(&mut self) -> Result<&'static Isotope, QuickAddError> {
        let isotope = self.natural_default_isotope()?;
        self.set_mass_number_text(isotope.mass_number.to_string());
        Ok(isotope)
    }

    /// Resolve the detailed isotope inputs only when they consistently select
    /// one tabulated isotope row.
    ///
    /// The mass-number and neutron-count fields are redundant public input
    /// representations of the same species. If either is invalid or they
    /// disagree, this method returns `None` rather than privileging one field
    /// and silently drawing a species the complete input does not identify.
    fn consistent_detailed_isotope_input(&self) -> Option<&'static Isotope> {
        let z = self.element.atomic_number;
        let mass_number = parse_lenient_u16(&self.detailed.mass_number_text).ok()?;
        let neutron_count = parse_lenient_u16(&self.detailed.neutron_count_text).ok()?;
        let mass_isotope = validate_isotope_mass_number(z, mass_number).ok()?;
        let neutron_isotope = validate_neutron_count(z, neutron_count).ok()?;
        (mass_isotope.mass_number == neutron_isotope.mass_number).then_some(mass_isotope)
    }

    /// Parse the current detailed electron-count input without changing it.
    fn detailed_input_electron_count(&self) -> Option<u32> {
        validate_electron_count_field(&self.detailed.electron_count_text).ok()
    }

    /// Construct the UI-independent schematic Bohr-style preview model for
    /// the current form values.
    ///
    /// Quick mode uses the representative natural-default isotope and neutral
    /// input `E = Z`, exactly like quick-add validation. Detailed mode uses
    /// the current detailed input values, but only when the mass-number and
    /// neutron-count inputs consistently identify one tabulated isotope and
    /// the electron count parses as a `u32`. Invalid detailed input is never
    /// replaced by a neutral/default substitute merely to keep the picture
    /// alive; the caller receives an explicit unavailability case instead.
    ///
    /// The returned model remains a schematic educational representation. It
    /// is not a quantum electron configuration, calculated electronic
    /// structure, nuclear geometry, or evidence of backend support.
    pub fn bohr_atom_preview(&self) -> Result<BohrAtomPreview, BohrAtomPreviewUnavailable> {
        match self.mode {
            AddAtomMode::Quick => match self.natural_default_isotope() {
                Ok(isotope) => Ok(BohrAtomPreview {
                    model: BohrAtomDiagramModel::new(isotope, u32::from(self.atomic_number())),
                    value_source: BohrAtomValueSource::RepresentativeNaturalDefaultNeutralInput,
                }),
                Err(error) => Err(BohrAtomPreviewUnavailable::NaturalDefault { error }),
            },
            AddAtomMode::Detailed => {
                let isotope = self.consistent_detailed_isotope_input();
                let electron_count = self.detailed_input_electron_count();
                match (isotope, electron_count) {
                    (Some(isotope), Some(electron_count)) => Ok(BohrAtomPreview {
                        model: BohrAtomDiagramModel::new(isotope, electron_count),
                        value_source: BohrAtomValueSource::DetailedFormCurrentInput,
                    }),
                    (None, Some(_)) => Err(BohrAtomPreviewUnavailable::IsotopeInputUnavailable),
                    (Some(_), None) => {
                        Err(BohrAtomPreviewUnavailable::ElectronCountInputUnavailable)
                    }
                    (None, None) => {
                        Err(BohrAtomPreviewUnavailable::IsotopeAndElectronCountInputUnavailable)
                    }
                }
            }
        }
    }

    /// Automatic/manual toggle state of the fragment multiplicity intent.
    pub const fn fragment_multiplicity_mode(&self) -> MultiplicityInputMode {
        self.detailed.fragment_multiplicity_mode
    }

    /// Sets the automatic/manual toggle of the fragment multiplicity intent.
    /// Manual input text is retained in both directions.
    pub fn set_fragment_multiplicity_mode(&mut self, mode: MultiplicityInputMode) {
        self.detailed.fragment_multiplicity_mode = mode;
    }

    /// Verbatim manual fragment multiplicity input text.
    pub fn fragment_multiplicity_text(&self) -> &str {
        &self.detailed.fragment_multiplicity_text
    }

    /// Replaces the manual fragment multiplicity input text verbatim.
    pub fn set_fragment_multiplicity_text(&mut self, text: impl Into<String>) {
        self.detailed.fragment_multiplicity_text = text.into();
    }

    /// Automatic/manual toggle state of the resulting total-system
    /// multiplicity selection.
    pub const fn total_multiplicity_mode(&self) -> MultiplicityInputMode {
        self.detailed.total_multiplicity_mode
    }

    /// Sets the automatic/manual toggle of the resulting total-system
    /// multiplicity selection. Manual input text is retained in both
    /// directions.
    pub fn set_total_multiplicity_mode(&mut self, mode: MultiplicityInputMode) {
        self.detailed.total_multiplicity_mode = mode;
    }

    /// Verbatim manual total-system multiplicity input text.
    pub fn total_multiplicity_text(&self) -> &str {
        &self.detailed.total_multiplicity_text
    }

    /// Replaces the manual total-system multiplicity input text verbatim.
    pub fn set_total_multiplicity_text(&mut self, text: impl Into<String>) {
        self.detailed.total_multiplicity_text = text.into();
    }

    /// Computes the current structured validation errors without producing an
    /// output.
    ///
    /// `existing_total_electron_count` is the total electron count of the
    /// scene before this atom is added; it is required because manual
    /// total-system multiplicities validate against the resulting total. In
    /// quick mode only quick-add availability is validated; in detailed mode
    /// every editable field is validated and all errors are reported together.
    /// An empty result means [`Self::finish`] will succeed for the same
    /// inputs.
    pub fn validation_errors(&self, existing_total_electron_count: u64) -> AddAtomValidationErrors {
        match self.validate_core(existing_total_electron_count) {
            Ok(_) => AddAtomValidationErrors::default(),
            Err(errors) => errors,
        }
    }

    /// Validates the form and produces the atom addition for the given
    /// placement context.
    ///
    /// On success this returns a validated [`domain`]-ready output: an
    /// [`AtomSpec`] carrying the configured species, input electron count,
    /// fragment multiplicity intent, position and velocity, plus the
    /// resulting total-system [`MultiplicitySelection`]. On failure it returns
    /// structured validation errors; every invalid input text is retained in
    /// the form for correction, and the form itself is never mutated by this
    /// call.
    ///
    /// [`domain`]: crate::domain
    pub fn finish(
        &self,
        context: FinishContext,
    ) -> Result<ValidatedAtomAddition, AddAtomValidationErrors> {
        let core = self.validate_core(context.existing_total_electron_count)?;
        // The fragment multiplicity was already validated against this exact
        // electron count by `validate_core`; `AtomSpec::manual` repeats the
        // same deterministic check and therefore cannot fail here.
        let atom_spec = AtomSpec::manual(
            core.species,
            core.input_electron_count,
            core.fragment_multiplicity,
            context.position,
            context.velocity,
        )
        .expect("fragment multiplicity was validated against this exact electron count");
        Ok(ValidatedAtomAddition {
            atom_spec,
            resulting_multiplicity: core.resulting_multiplicity,
            isotope: core.isotope,
            backend_support: self.element.backend_support,
        })
    }

    fn validate_core(
        &self,
        existing_total_electron_count: u64,
    ) -> Result<ValidatedCore, AddAtomValidationErrors> {
        match self.mode {
            AddAtomMode::Quick => self.validate_quick_core(),
            AddAtomMode::Detailed => self.validate_detailed_core(existing_total_electron_count),
        }
    }

    /// Quick add: natural default isotope, `Z` electrons, automatic lowest
    /// valid fragment and total multiplicities.
    fn validate_quick_core(&self) -> Result<ValidatedCore, AddAtomValidationErrors> {
        let z = self.element.atomic_number;
        match quick_add_default_isotope_by_number(z) {
            Ok(isotope) => {
                let species = NuclearSpecies::new(u16::from(z), isotope.neutron_count)
                    .expect("table atomic numbers are nonzero");
                let input_electron_count = u32::from(z);
                Ok(ValidatedCore {
                    species,
                    isotope,
                    input_electron_count,
                    fragment_multiplicity: lowest_valid_multiplicity(u64::from(
                        input_electron_count,
                    )),
                    resulting_multiplicity: MultiplicitySelection::AutomaticLowestValid,
                })
            }
            Err(error) => Err(AddAtomValidationErrors {
                quick_add: Some(error),
                ..AddAtomValidationErrors::default()
            }),
        }
    }

    /// Detailed add: validate every editable field independently, collect all
    /// errors, then resolve consistent output values.
    fn validate_detailed_core(
        &self,
        existing_total_electron_count: u64,
    ) -> Result<ValidatedCore, AddAtomValidationErrors> {
        let z = self.element.atomic_number;
        let detailed = &self.detailed;

        let mass_result = validate_mass_number_field(z, &detailed.mass_number_text);
        let neutron_result = validate_neutron_count_field(z, &detailed.neutron_count_text);
        let electron_result = validate_electron_count_field(&detailed.electron_count_text);

        let electron_count = electron_result.as_ref().ok().copied();
        // The resulting total is the scene total plus this atom's input
        // electrons, matching the domain command semantics. Overflow of the
        // u64 representation is a validation error rather than a panic, even
        // though it is physically unreachable for any realizable scene.
        let resulting_total = electron_count
            .and_then(|count| existing_total_electron_count.checked_add(u64::from(count)));

        let fragment_validation = validate_manual_multiplicity_field(
            detailed.fragment_multiplicity_mode,
            &detailed.fragment_multiplicity_text,
            electron_count.map(u64::from),
        );
        let total_validation = validate_manual_multiplicity_field(
            detailed.total_multiplicity_mode,
            &detailed.total_multiplicity_text,
            resulting_total,
        );

        let mut errors = AddAtomValidationErrors::default();
        if let Err(error) = &mass_result {
            errors.mass_number = Some(error.clone());
        }
        if let Err(error) = &neutron_result {
            errors.neutron_count = Some(error.clone());
        }
        if let Err(error) = &electron_result {
            errors.electron_count = Some(error.clone());
        } else if electron_count.is_some() && resulting_total.is_none() {
            errors.electron_count = Some(ElectronCountInputError::ResultingTotalOverflow);
        }
        if let Some(error) = fragment_validation.error {
            errors.fragment_multiplicity = Some(error);
        }
        if let Some(error) = total_validation.error {
            errors.total_multiplicity = Some(error);
        }

        if errors.has_errors() {
            return Err(errors);
        }

        // Success path: every field validated. The synchronization invariant
        // guarantees the two isotope inputs agree whenever both are valid, so
        // either one identifies the species; assert it in debug builds as a
        // guard against future synchronization regressions.
        let mass_isotope = mass_result.expect("no errors means the mass number validated");
        let neutron_isotope = neutron_result.expect("no errors means the neutron count validated");
        debug_assert_eq!(
            mass_isotope.mass_number, neutron_isotope.mass_number,
            "synchronized isotope inputs must agree when both validate"
        );
        let input_electron_count =
            electron_count.expect("no errors means the electron count parsed");
        let fragment_multiplicity = match detailed.fragment_multiplicity_mode {
            MultiplicityInputMode::AutomaticLowestValid => {
                lowest_valid_multiplicity(u64::from(input_electron_count))
            }
            MultiplicityInputMode::Manual => fragment_validation
                .multiplicity
                .expect("a valid manual fragment multiplicity was validated above"),
        };
        let resulting_multiplicity = match detailed.total_multiplicity_mode {
            MultiplicityInputMode::AutomaticLowestValid => {
                MultiplicitySelection::AutomaticLowestValid
            }
            MultiplicityInputMode::Manual => MultiplicitySelection::Manual(
                total_validation
                    .multiplicity
                    .expect("a valid manual total multiplicity was validated above"),
            ),
        };
        let species = NuclearSpecies::new(u16::from(z), neutron_isotope.neutron_count)
            .expect("table atomic numbers are nonzero");
        Ok(ValidatedCore {
            species,
            isotope: mass_isotope,
            input_electron_count,
            fragment_multiplicity,
            resulting_multiplicity,
        })
    }
}

/// External values needed to finish an atom addition.
///
/// Positions and velocities are already validated finite unit types, so they
/// need no further checking here; `existing_total_electron_count` is the
/// authoritative total electron count of the scene before the new atom is
/// added (zero for an empty scene).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FinishContext {
    /// Placement position in angstroms.
    pub position: Position,
    /// Initial velocity in Å/fs.
    pub velocity: Velocity,
    /// Total electron count of the scene before this atom is added.
    pub existing_total_electron_count: u64,
}

impl FinishContext {
    /// Creates a finish context.
    pub const fn new(
        position: Position,
        velocity: Velocity,
        existing_total_electron_count: u64,
    ) -> Self {
        Self {
            position,
            velocity,
            existing_total_electron_count,
        }
    }
}

/// Internally resolved, fully validated addition values.
struct ValidatedCore {
    species: NuclearSpecies,
    isotope: &'static Isotope,
    input_electron_count: u32,
    fragment_multiplicity: Multiplicity,
    resulting_multiplicity: MultiplicitySelection,
}

/// A fully validated atom addition: the output of the form state machine.
///
/// * [`Self::atom_spec`] is ready for `DomainCommand::AddAtom`. Its fragment
///   multiplicity is **input intent** for the isolated atom fragment only; a
///   backend may be unable to impose that fragment spin on the combined
///   system.
/// * [`Self::resulting_multiplicity`] is the selection for the authoritative
///   total electronic state after the atom is added. `AutomaticLowestValid`
///   is singlet for an even resulting electron count and doublet for an odd
///   one — the lowest mathematically valid input, never a ground-state claim.
/// * [`Self::backend_support`] is currently `NotEvaluated` for every element.
///   The validity of this output must not be presented as backend capability.
#[derive(Copy, Clone, Debug)]
#[must_use]
pub struct ValidatedAtomAddition {
    atom_spec: AtomSpec,
    resulting_multiplicity: MultiplicitySelection,
    isotope: &'static Isotope,
    backend_support: BackendSupport,
}

impl ValidatedAtomAddition {
    /// Validated atom input specification for the configured fragment.
    pub const fn atom_spec(&self) -> AtomSpec {
        self.atom_spec
    }

    /// Automatic or manual selection for the total-system multiplicity after
    /// this atom is added. This — not the fragment intent — is what controls
    /// the combined calculation.
    pub const fn resulting_multiplicity(&self) -> MultiplicitySelection {
        self.resulting_multiplicity
    }

    /// The tabulated isotope row the species was selected from. This is
    /// AME2020 reference data; it implies neither stability nor backend
    /// support.
    pub const fn isotope(&self) -> &'static Isotope {
        self.isotope
    }

    /// Backend support recorded for the element, surfaced for honest display.
    /// Currently always [`BackendSupport::NotEvaluated`].
    pub const fn backend_support(&self) -> BackendSupport {
        self.backend_support
    }

    /// Builds the validated domain command for this addition.
    pub const fn to_domain_command(&self) -> DomainCommand {
        DomainCommand::add_atom(self.atom_spec, self.resulting_multiplicity)
    }
}

/// Error for one isotope text input (mass number or neutron count).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum IsotopeInputError {
    /// The field is empty or contains only whitespace.
    Empty,
    /// The text is not a representable non-negative whole number.
    NotAWholeNumber,
    /// The number is well-formed but is not a selectable tabulated isotope.
    Selection(IsotopeSelectionError),
}

impl fmt::Display for IsotopeInputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(formatter, "{}", tr("add-atom-error-value-required")),
            Self::NotAWholeNumber => write!(
                formatter,
                "{}",
                tr("add-atom-error-nonnegative-whole-number")
            ),
            Self::Selection(error) => write!(formatter, "{error}"),
        }
    }
}

impl Error for IsotopeInputError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Selection(error) => Some(error),
            _ => None,
        }
    }
}

/// Error for the atom input electron-count text field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ElectronCountInputError {
    /// The field is empty or contains only whitespace.
    Empty,
    /// The text is not a non-negative whole number representable as `u32`.
    NotAWholeNumber,
    /// Adding this many electrons to the existing total overflows the `u64`
    /// total electron-count representation used by the domain. This is
    /// physically unreachable for any realizable scene but is reported rather
    /// than silently wrapped.
    ResultingTotalOverflow,
}

impl fmt::Display for ElectronCountInputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(formatter, "{}", tr("add-atom-error-value-required")),
            Self::NotAWholeNumber => write!(
                formatter,
                "{}",
                tr("presentation-enter-a-whole-number-of-electrons-0-or-greater")
            ),
            Self::ResultingTotalOverflow => write!(
                formatter,
                "{}",
                tr(
                    "presentation-adding-this-many-electrons-exceeds-the-representable-total-electron-count"
                )
            ),
        }
    }
}

impl Error for ElectronCountInputError {}

/// Error for one manual multiplicity text input.
///
/// The same type serves the fragment intent and the total-system selection;
/// which electron count a bound or parity error refers to is determined by
/// which field of [`AddAtomValidationErrors`] carries it.
#[derive(Clone, Debug, PartialEq)]
pub enum MultiplicityInputError {
    /// The field is empty or contains only whitespace while manual mode is
    /// selected.
    Empty,
    /// The text is not a whole number representable as `u32`.
    NotAWholeNumber,
    /// The number is well-formed but violates positivity, the
    /// `M <= electron_count + 1` bound, or the electron-count parity rule.
    Invalid(DomainError),
}

impl fmt::Display for MultiplicityInputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(formatter, "{}", tr("add-atom-error-value-required")),
            Self::NotAWholeNumber => {
                write!(formatter, "{}", tr("add-atom-error-positive-whole-number"))
            }
            Self::Invalid(DomainError::NonPositiveMultiplicity) => {
                write!(
                    formatter,
                    "{}",
                    tr("add-atom-error-multiplicity-at-least-one")
                )
            }
            Self::Invalid(DomainError::MultiplicityExceedsElectronCount {
                multiplicity,
                electron_count,
            }) => write!(
                formatter,
                "{}",
                tr_args(
                    "add-atom-error-multiplicity-too-large",
                    &crate::i18n_args!(
                        "multiplicity" => multiplicity.to_string(),
                        "electron-count" => electron_count.to_string(),
                        "maximum" => electron_count.saturating_add(1).to_string(),
                    ),
                )
            ),
            Self::Invalid(DomainError::MultiplicityParityMismatch {
                multiplicity,
                electron_count,
            }) => write!(
                formatter,
                "{}",
                tr_args(
                    "add-atom-error-multiplicity-parity",
                    &crate::i18n_args!(
                        "multiplicity" => multiplicity.to_string(),
                        "electron-count" => electron_count.to_string(),
                    ),
                )
            ),
            Self::Invalid(error) => write!(formatter, "{error}"),
        }
    }
}

impl Error for MultiplicityInputError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Invalid(error) => Some(error),
            _ => None,
        }
    }
}

/// Structured validation errors of the whole form.
///
/// Every present field error is reported together so the user can correct all
/// problems in one pass. Which slots can be occupied depends on the mode:
/// quick mode reports only [`Self::quick_add`], detailed mode never uses that
/// slot. Multiplicity slots are only occupied in manual mode. Electron-count
/// problems suppress the dependent multiplicity bound/parity checks (parse
/// errors are still reported), because those checks need a valid electron
/// count to validate against.
#[derive(Clone, Debug, Default, PartialEq)]
#[must_use]
pub struct AddAtomValidationErrors {
    quick_add: Option<QuickAddError>,
    mass_number: Option<IsotopeInputError>,
    neutron_count: Option<IsotopeInputError>,
    electron_count: Option<ElectronCountInputError>,
    fragment_multiplicity: Option<MultiplicityInputError>,
    total_multiplicity: Option<MultiplicityInputError>,
}

impl AddAtomValidationErrors {
    /// Whether any validation error is present.
    pub const fn has_errors(&self) -> bool {
        self.quick_add.is_some()
            || self.mass_number.is_some()
            || self.neutron_count.is_some()
            || self.electron_count.is_some()
            || self.fragment_multiplicity.is_some()
            || self.total_multiplicity.is_some()
    }

    /// Quick-add availability error, including the user-presentable reason.
    pub const fn quick_add(&self) -> Option<&QuickAddError> {
        self.quick_add.as_ref()
    }

    /// Mass-number input error.
    pub const fn mass_number(&self) -> Option<&IsotopeInputError> {
        self.mass_number.as_ref()
    }

    /// Neutron-count input error.
    pub const fn neutron_count(&self) -> Option<&IsotopeInputError> {
        self.neutron_count.as_ref()
    }

    /// Atom input electron-count error.
    pub const fn electron_count(&self) -> Option<&ElectronCountInputError> {
        self.electron_count.as_ref()
    }

    /// Manual fragment multiplicity intent error.
    pub const fn fragment_multiplicity(&self) -> Option<&MultiplicityInputError> {
        self.fragment_multiplicity.as_ref()
    }

    /// Manual resulting total-system multiplicity error.
    pub const fn total_multiplicity(&self) -> Option<&MultiplicityInputError> {
        self.total_multiplicity.as_ref()
    }
}

impl fmt::Display for AddAtomValidationErrors {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut lines = Vec::new();
        if let Some(error) = &self.quick_add {
            lines.push(tr_args(
                "add-atom-validation-quick-add-detail",
                &crate::i18n_args!("error" => error.to_string()),
            ));
        }
        if let Some(error) = &self.mass_number {
            lines.push(tr_args(
                "periodic-table-validation-mass-number",
                &crate::i18n_args!("error" => error.to_string()),
            ));
        }
        if let Some(error) = &self.neutron_count {
            lines.push(tr_args(
                "periodic-table-validation-neutron-count",
                &crate::i18n_args!("error" => error.to_string()),
            ));
        }
        if let Some(error) = &self.electron_count {
            lines.push(tr_args(
                "periodic-table-validation-electron-count",
                &crate::i18n_args!("error" => error.to_string()),
            ));
        }
        if let Some(error) = &self.fragment_multiplicity {
            lines.push(tr_args(
                "periodic-table-validation-fragment-multiplicity",
                &crate::i18n_args!("error" => error.to_string()),
            ));
        }
        if let Some(error) = &self.total_multiplicity {
            lines.push(tr_args(
                "periodic-table-validation-total-multiplicity",
                &crate::i18n_args!("error" => error.to_string()),
            ));
        }
        write!(formatter, "{}", lines.join("\n"))
    }
}

impl Error for AddAtomValidationErrors {}

/// Parses trimmed text as a `u16`, used only for synchronization arithmetic.
fn parse_lenient_u16(text: &str) -> Result<u16, ()> {
    text.trim_ascii().parse::<u16>().map_err(|_| ())
}

/// Validates the mass-number input against the tabulated isotope data.
fn validate_mass_number_field(z: u8, text: &str) -> Result<&'static Isotope, IsotopeInputError> {
    let trimmed = text.trim_ascii();
    if trimmed.is_empty() {
        return Err(IsotopeInputError::Empty);
    }
    let mass_number = trimmed
        .parse::<u16>()
        .map_err(|_| IsotopeInputError::NotAWholeNumber)?;
    validate_isotope_mass_number(z, mass_number).map_err(IsotopeInputError::Selection)
}

/// Validates the neutron-count input against the tabulated isotope data.
fn validate_neutron_count_field(z: u8, text: &str) -> Result<&'static Isotope, IsotopeInputError> {
    let trimmed = text.trim_ascii();
    if trimmed.is_empty() {
        return Err(IsotopeInputError::Empty);
    }
    let neutron_count = trimmed
        .parse::<u16>()
        .map_err(|_| IsotopeInputError::NotAWholeNumber)?;
    validate_neutron_count(z, neutron_count).map_err(IsotopeInputError::Selection)
}

/// Validates the atom input electron count. No upper bound beyond `u32` is
/// imposed, matching the data layer's deliberate choice.
fn validate_electron_count_field(text: &str) -> Result<u32, ElectronCountInputError> {
    let trimmed = text.trim_ascii();
    if trimmed.is_empty() {
        return Err(ElectronCountInputError::Empty);
    }
    trimmed
        .parse::<u32>()
        .map_err(|_| ElectronCountInputError::NotAWholeNumber)
}

/// Parses a manual multiplicity text input, independent of any electron count.
fn parse_multiplicity_text(text: &str) -> Result<Multiplicity, MultiplicityInputError> {
    let trimmed = text.trim_ascii();
    if trimmed.is_empty() {
        return Err(MultiplicityInputError::Empty);
    }
    let value = trimmed
        .parse::<u32>()
        .map_err(|_| MultiplicityInputError::NotAWholeNumber)?;
    Multiplicity::new(value).map_err(MultiplicityInputError::Invalid)
}

/// Result of validating one manual multiplicity input.
struct ManualMultiplicityValidation {
    multiplicity: Option<Multiplicity>,
    error: Option<MultiplicityInputError>,
}

/// Validates one multiplicity input.
///
/// Automatic mode never produces an error and ignores the manual text.
/// Manual mode reports parse errors unconditionally; the positivity, upper
/// bound and parity rules are additionally checked when the relevant electron
/// count is available. When the electron count is unavailable (because its
/// own input is invalid) the bound/parity check is skipped as a dependent
/// check and the unvalidated value is returned — the form as a whole still
/// fails on the electron-count error, so no invalid output can escape.
fn validate_manual_multiplicity_field(
    mode: MultiplicityInputMode,
    text: &str,
    electron_count: Option<u64>,
) -> ManualMultiplicityValidation {
    if mode != MultiplicityInputMode::Manual {
        return ManualMultiplicityValidation {
            multiplicity: None,
            error: None,
        };
    }
    let multiplicity = match parse_multiplicity_text(text) {
        Ok(multiplicity) => multiplicity,
        Err(error) => {
            return ManualMultiplicityValidation {
                multiplicity: None,
                error: Some(error),
            };
        }
    };
    if let Some(count) = electron_count
        && let Err(error) = validate_multiplicity(count, multiplicity)
    {
        return ManualMultiplicityValidation {
            multiplicity: None,
            error: Some(MultiplicityInputError::Invalid(error)),
        };
    }
    ManualMultiplicityValidation {
        multiplicity: Some(multiplicity),
        error: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{
        NO_NATURAL_ABUNDANCE_REASON, element_by_number, element_by_symbol, isotope_by_mass_number,
    };
    use crate::domain::{ChemicalScene, lowest_valid_multiplicity};

    fn element(z: u8) -> &'static Element {
        element_by_number(z).expect("test fixture element must exist")
    }

    fn position() -> Position {
        Position::new(1.5, -2.0, 3.25).expect("finite coordinates")
    }

    fn velocity() -> Velocity {
        Velocity::new(0.01, -0.02, 0.03).expect("finite components")
    }

    fn context(existing_total_electron_count: u64) -> FinishContext {
        FinishContext::new(position(), velocity(), existing_total_electron_count)
    }

    fn valid_detailed_carbon() -> AddAtomForm {
        AddAtomForm::detailed_add(element(6))
    }

    // ---- Quick add: valid behavior -------------------------------------

    #[test]
    fn quick_add_hydrogen_uses_most_abundant_isotope_and_neutral_count() {
        let form = AddAtomForm::quick_add(element(1));
        let addition = form
            .finish(context(0))
            .expect("hydrogen quick add is valid");

        let spec = addition.atom_spec();
        assert_eq!(spec.species().z(), 1);
        assert_eq!(spec.species().neutron_count(), 0, "protium is the default");
        assert_eq!(spec.species().mass_number(), 1);
        assert_eq!(spec.input_electron_count(), 1, "quick add adds Z electrons");
        assert_eq!(spec.input_charge_e(), 0, "neutral input configuration");
        assert_eq!(addition.isotope().mass_number, 1);
    }

    #[test]
    fn quick_add_boron_selects_the_more_abundant_isotope() {
        // Boron-11 (about 80%) is more abundant than boron-10 (about 20%).
        let form = AddAtomForm::quick_add(element(5));
        let addition = form.finish(context(0)).expect("boron quick add is valid");
        assert_eq!(addition.atom_spec().species().mass_number(), 11);
        assert_eq!(addition.atom_spec().species().neutron_count(), 6);
    }

    #[test]
    fn quick_add_chlorine_selects_chlorine_35() {
        let form = AddAtomForm::quick_add(element(17));
        let addition = form
            .finish(context(0))
            .expect("chlorine quick add is valid");
        assert_eq!(addition.atom_spec().species().mass_number(), 35);
    }

    #[test]
    fn quick_add_uses_automatic_total_multiplicity_and_lowest_fragment() {
        let form = AddAtomForm::quick_add(element(6));
        let addition = form.finish(context(0)).expect("carbon quick add is valid");

        assert_eq!(
            addition.resulting_multiplicity(),
            MultiplicitySelection::AutomaticLowestValid,
            "quick add never exposes a manual total multiplicity"
        );
        assert_eq!(
            addition.atom_spec().input_multiplicity(),
            lowest_valid_multiplicity(6),
            "the fragment intent is the lowest valid value, not a ground-state claim"
        );
        assert_eq!(addition.atom_spec().input_multiplicity().get(), 1);
    }

    #[test]
    fn quick_add_odd_electron_count_yields_doublet_fragment() {
        let form = AddAtomForm::quick_add(element(7));
        let addition = form
            .finish(context(0))
            .expect("nitrogen quick add is valid");
        assert_eq!(addition.atom_spec().input_multiplicity().get(), 2);
    }

    #[test]
    fn quick_add_carries_position_and_velocity() {
        let form = AddAtomForm::quick_add(element(8));
        let addition = form.finish(context(0)).expect("oxygen quick add is valid");
        assert_eq!(addition.atom_spec().position(), position());
        assert_eq!(addition.atom_spec().velocity(), velocity());
    }

    #[test]
    fn quick_add_output_matches_data_default_for_every_available_element() {
        let mut checked = 0_u32;
        for z in 1..=118_u8 {
            let availability = crate::data::quick_add_availability_by_number(z)
                .expect("every z in 1-118 is in the table");
            if !availability.is_available() {
                continue;
            }
            checked += 1;
            let form = AddAtomForm::quick_add(element(z));
            let addition = form
                .finish(context(0))
                .unwrap_or_else(|errors| panic!("quick add of Z={z} should succeed: {errors}"));
            let expected_isotope =
                quick_add_default_isotope_by_number(z).expect("availability implies a default row");
            assert_eq!(
                addition.atom_spec().species().mass_number(),
                u32::from(expected_isotope.mass_number),
                "quick add of Z={z} must use the tabulated natural default"
            );
            assert_eq!(
                addition.atom_spec().species().neutron_count(),
                expected_isotope.neutron_count
            );
            assert_eq!(addition.atom_spec().input_electron_count(), u32::from(z));
            assert_eq!(
                addition.resulting_multiplicity(),
                MultiplicitySelection::AutomaticLowestValid
            );
        }
        assert!(
            checked > 80,
            "most elements have a natural quick-add default"
        );
    }

    #[test]
    fn quick_add_error_is_structured_for_every_unavailable_element() {
        let mut checked = 0_u32;
        for z in 1..=118_u8 {
            let availability = crate::data::quick_add_availability_by_number(z).expect("in table");
            if availability.is_available() {
                continue;
            }
            checked += 1;
            let form = AddAtomForm::quick_add(element(z));
            let errors = form
                .finish(context(0))
                .expect_err("quick add must be rejected when no natural default exists");
            let error = errors
                .quick_add()
                .expect("the quick-add slot carries the error");
            match error {
                QuickAddError::Unavailable {
                    atomic_number,
                    reason,
                    ..
                } => {
                    assert_eq!(*atomic_number, z);
                    assert!(
                        !reason.is_empty(),
                        "an actionable reason must be exposed for Z={z}"
                    );
                }
                other => panic!("unexpected quick-add error for Z={z}: {other}"),
            }
            // No other field may be implicated by a quick-add rejection.
            assert!(errors.mass_number().is_none());
            assert!(errors.electron_count().is_none());
        }
        assert!(checked > 0, "some elements have no natural default");
    }

    #[test]
    fn quick_add_technetium_is_disabled_with_the_dataset_reason() {
        let form = AddAtomForm::quick_add(element(43));
        assert!(!form.quick_add_availability().is_available());
        assert_eq!(
            form.quick_add_availability().unavailable_reason(),
            Some(NO_NATURAL_ABUNDANCE_REASON)
        );

        let errors = form
            .finish(context(0))
            .expect_err("Tc quick add is disabled");
        let display = errors.to_string();
        assert!(
            display.contains(NO_NATURAL_ABUNDANCE_REASON),
            "the reason must be exposed verbatim, got: {display}"
        );
        assert!(
            display.contains("detailed add"),
            "the guidance must point at the detailed-add alternative, got: {display}"
        );
    }

    #[test]
    fn quick_add_ignores_detailed_input_entirely() {
        let mut form = AddAtomForm::quick_add(element(6));
        form.set_mass_number_text("garbage");
        form.set_neutron_count_text("also garbage");
        form.set_electron_count_text("-5");
        form.set_fragment_multiplicity_mode(MultiplicityInputMode::Manual);
        form.set_fragment_multiplicity_text("0");
        form.set_total_multiplicity_mode(MultiplicityInputMode::Manual);
        form.set_total_multiplicity_text("nonsense");

        let addition = form
            .finish(context(0))
            .expect("quick mode never consults detailed input");
        assert_eq!(addition.atom_spec().species().mass_number(), 12);
        assert_eq!(addition.atom_spec().input_electron_count(), 6);
        assert!(!form.validation_errors(0).has_errors());
    }

    // ---- Detailed add: valid behavior ------------------------------------

    #[test]
    fn detailed_form_prefills_natural_default_isotope_and_neutral_electrons() {
        let form = valid_detailed_carbon();
        assert_eq!(form.mass_number_text(), "12");
        assert_eq!(form.neutron_count_text(), "6");
        assert_eq!(form.electron_count_text(), "6");
        assert_eq!(
            form.fragment_multiplicity_mode(),
            MultiplicityInputMode::AutomaticLowestValid
        );
        assert_eq!(
            form.total_multiplicity_mode(),
            MultiplicityInputMode::AutomaticLowestValid
        );
        assert!(
            !form.validation_errors(0).has_errors(),
            "the prefilled carbon form must be immediately valid"
        );
    }

    #[test]
    fn detailed_form_is_empty_isotope_for_elements_without_natural_default() {
        let form = AddAtomForm::detailed_add(element(43));
        assert_eq!(form.mass_number_text(), "");
        assert_eq!(form.neutron_count_text(), "");
        assert_eq!(form.electron_count_text(), "43");

        let errors = form.validation_errors(0);
        assert_eq!(errors.mass_number(), Some(&IsotopeInputError::Empty));
        assert_eq!(errors.neutron_count(), Some(&IsotopeInputError::Empty));
        assert!(
            form.finish(context(0)).is_err(),
            "no substitute default is invented: explicit selection is required"
        );
    }

    #[test]
    fn detailed_explicit_selection_makes_technetium_valid() {
        let mut form = AddAtomForm::detailed_add(element(43));
        form.set_neutron_count_text("55");

        assert_eq!(
            form.mass_number_text(),
            "98",
            "valid neutron edits synchronize A"
        );
        let addition = form
            .finish(context(0))
            .expect("explicit Tc-98 selection is valid reference input");
        assert_eq!(addition.atom_spec().species().mass_number(), 98);
        assert_eq!(addition.atom_spec().species().neutron_count(), 55);
        assert_eq!(addition.atom_spec().input_electron_count(), 43);
    }

    #[test]
    fn detailed_mass_number_entry_synchronizes_neutron_count() {
        let mut form = valid_detailed_carbon();
        form.set_mass_number_text("13");
        assert_eq!(form.neutron_count_text(), "7");

        let addition = form.finish(context(0)).expect("carbon-13 is valid");
        assert_eq!(addition.atom_spec().species().mass_number(), 13);
        assert_eq!(addition.atom_spec().species().neutron_count(), 7);
    }

    #[test]
    fn detailed_neutron_entry_synchronizes_mass_number() {
        let mut form = valid_detailed_carbon();
        form.set_neutron_count_text("8");
        assert_eq!(form.mass_number_text(), "14");

        let addition = form.finish(context(0)).expect("carbon-14 is valid");
        assert_eq!(addition.atom_spec().species().mass_number(), 14);
        assert_eq!(addition.atom_spec().species().neutron_count(), 8);
    }

    #[test]
    fn detailed_deuterium_selection_is_explicit() {
        let mut form = AddAtomForm::detailed_add(element(1));
        form.set_mass_number_text("2");
        assert_eq!(form.neutron_count_text(), "1");

        let addition = form.finish(context(0)).expect("deuterium is tabulated");
        assert_eq!(addition.atom_spec().species().mass_number(), 2);
        assert_eq!(addition.atom_spec().species().neutron_count(), 1);
        assert_eq!(addition.isotope().mass_number, 2);
    }

    #[test]
    fn detailed_nondefault_electron_count_sets_input_charge() {
        let mut form = valid_detailed_carbon();
        form.set_electron_count_text("5");
        let addition = form.finish(context(0)).expect("cation input is valid");
        assert_eq!(addition.atom_spec().input_electron_count(), 5);
        assert_eq!(addition.atom_spec().input_charge_e(), 1);

        let mut anion = valid_detailed_carbon();
        anion.set_electron_count_text("7");
        let addition = anion.finish(context(0)).expect("anion input is valid");
        assert_eq!(addition.atom_spec().input_charge_e(), -1);
    }

    #[test]
    fn detailed_zero_electron_count_is_valid_bare_nucleus_input() {
        let mut form = valid_detailed_carbon();
        form.set_electron_count_text("0");
        let addition = form
            .finish(context(0))
            .expect("zero is a valid u32 input count");
        assert_eq!(addition.atom_spec().input_electron_count(), 0);
        assert_eq!(addition.atom_spec().input_charge_e(), 6);
        // Even count zero maps to the lowest valid singlet input intent.
        assert_eq!(addition.atom_spec().input_multiplicity().get(), 1);
    }

    #[test]
    fn detailed_fragment_manual_multiplicity_validates_and_separates_from_total() {
        let mut form = valid_detailed_carbon();
        form.set_fragment_multiplicity_mode(MultiplicityInputMode::Manual);
        form.set_fragment_multiplicity_text("3");

        let addition = form
            .finish(context(0))
            .expect("triplet fragment intent is valid for 6 electrons");
        assert_eq!(addition.atom_spec().input_multiplicity().get(), 3);
        assert_eq!(
            addition.resulting_multiplicity(),
            MultiplicitySelection::AutomaticLowestValid,
            "the authoritative total selection stays independent of fragment intent"
        );
    }

    #[test]
    fn detailed_total_manual_multiplicity_validates_against_resulting_total() {
        let mut form = valid_detailed_carbon();
        form.set_total_multiplicity_mode(MultiplicityInputMode::Manual);
        form.set_total_multiplicity_text("3");

        let addition = form
            .finish(context(0))
            .expect("triplet is valid for a resulting total of 6 electrons");
        assert_eq!(
            addition.resulting_multiplicity(),
            MultiplicitySelection::Manual(Multiplicity::new(3).expect("positive"))
        );
        // The fragment intent remains the automatic lowest-valid input.
        assert_eq!(addition.atom_spec().input_multiplicity().get(), 1);
    }

    #[test]
    fn detailed_manual_total_multiplicity_accounts_for_existing_electrons() {
        let mut form = valid_detailed_carbon(); // adds 6 electrons
        form.set_total_multiplicity_mode(MultiplicityInputMode::Manual);
        form.set_total_multiplicity_text("4");

        // Resulting total 0 + 6 = 6 (even): quartet input 4 is even, so parity forbids it.
        let errors = form
            .finish(context(0))
            .expect_err("even multiplicity is incompatible with an even resulting total");
        assert!(matches!(
            errors.total_multiplicity(),
            Some(MultiplicityInputError::Invalid(
                DomainError::MultiplicityParityMismatch { .. }
            ))
        ));

        // Resulting total 5 + 6 = 11 (odd): quartet input 4 satisfies parity and the bound.
        let addition = form
            .finish(context(5))
            .expect("quartet is valid for a resulting total of 11 electrons");
        assert_eq!(
            addition
                .resulting_multiplicity()
                .resolve(11)
                .map(|m| m.get()),
            Ok(4)
        );
    }

    #[test]
    fn detailed_even_electron_count_accepts_manual_odd_multiplicities() {
        for manual in ["1", "3", "5", "7"] {
            let mut form = valid_detailed_carbon();
            form.set_fragment_multiplicity_mode(MultiplicityInputMode::Manual);
            form.set_fragment_multiplicity_text(manual);
            let addition = form.finish(context(0)).unwrap_or_else(|errors| {
                panic!("M={manual} should be valid for 6 electrons: {errors}")
            });
            assert_eq!(
                addition.atom_spec().input_multiplicity().get(),
                manual.parse::<u32>().expect("digits")
            );
        }
    }

    // ---- Detailed add: invalid input, retention and correction -----------

    #[test]
    fn non_numeric_mass_number_is_retained_verbatim_for_correction() {
        let mut form = valid_detailed_carbon();
        form.set_mass_number_text("twelve");

        let errors = form
            .finish(context(0))
            .expect_err("non-numeric input is invalid");
        assert_eq!(
            errors.mass_number(),
            Some(&IsotopeInputError::NotAWholeNumber)
        );
        assert_eq!(
            form.mass_number_text(),
            "twelve",
            "invalid input is never discarded"
        );

        // The user corrects the text in place; the form then validates.
        form.set_mass_number_text("12");
        assert!(form.finish(context(0)).is_ok());
    }

    #[test]
    fn empty_isotope_inputs_are_required_errors() {
        let mut form = valid_detailed_carbon();
        form.set_mass_number_text("");
        let errors = form.validation_errors(0);
        assert_eq!(errors.mass_number(), Some(&IsotopeInputError::Empty));

        let mut form = valid_detailed_carbon();
        form.set_neutron_count_text("   ");
        let errors = form.validation_errors(0);
        assert_eq!(errors.neutron_count(), Some(&IsotopeInputError::Empty));
    }

    #[test]
    fn mass_number_below_atomic_number_is_rejected_without_sync() {
        let mut form = valid_detailed_carbon();
        form.set_neutron_count_text("6");
        form.set_mass_number_text("5");

        assert_eq!(
            form.neutron_count_text(),
            "6",
            "a mass number below Z cannot synchronize a negative neutron count"
        );
        let errors = form.validation_errors(0);
        assert_eq!(
            errors.mass_number(),
            Some(&IsotopeInputError::Selection(
                IsotopeSelectionError::MassNumberBelowAtomicNumber {
                    atomic_number: 6,
                    mass_number: 5,
                }
            ))
        );
    }

    #[test]
    fn untabulated_isotope_is_rejected_with_table_error() {
        let mut form = valid_detailed_carbon();
        form.set_mass_number_text("7"); // arithmetic valid (N = 1) but no AME2020 row

        assert_eq!(
            form.neutron_count_text(),
            "1",
            "arithmetic sync still applies"
        );
        let errors = form.validation_errors(0);
        assert_eq!(
            errors.mass_number(),
            Some(&IsotopeInputError::Selection(
                IsotopeSelectionError::IsotopeNotInTable {
                    atomic_number: 6,
                    mass_number: 7,
                }
            ))
        );
        assert!(
            errors.neutron_count().is_some(),
            "the synchronized neutron input identifies the same untabulated isotope"
        );
    }

    #[test]
    fn neutron_count_overflow_is_rejected_without_sync() {
        let mut form = valid_detailed_carbon();
        form.set_mass_number_text("12");
        form.set_neutron_count_text("65535");

        assert_eq!(
            form.mass_number_text(),
            "12",
            "an overflowing neutron count cannot synchronize a mass number"
        );
        let errors = form.validation_errors(0);
        assert_eq!(
            errors.neutron_count(),
            Some(&IsotopeInputError::Selection(
                IsotopeSelectionError::NeutronCountOverflow {
                    atomic_number: 6,
                    neutron_count: 65535,
                }
            ))
        );
    }

    #[test]
    fn electron_count_rejects_non_whole_numbers_and_negatives() {
        for bad in ["-1", "2.5", "1e3", "six", "+", "4_2"] {
            let mut form = valid_detailed_carbon();
            form.set_electron_count_text(bad);
            let errors = form.validation_errors(0);
            assert_eq!(
                errors.electron_count(),
                Some(&ElectronCountInputError::NotAWholeNumber),
                "input {bad:?} must be rejected"
            );
        }
        let mut form = valid_detailed_carbon();
        form.set_electron_count_text("");
        assert_eq!(
            form.validation_errors(0).electron_count(),
            Some(&ElectronCountInputError::Empty)
        );
    }

    #[test]
    fn electron_count_u32_boundaries_are_respected() {
        let mut form = valid_detailed_carbon();
        form.set_electron_count_text("4294967295"); // u32::MAX
        assert!(
            form.validation_errors(0).electron_count().is_none(),
            "the data layer imposes no upper bound beyond u32"
        );

        let mut form = valid_detailed_carbon();
        form.set_electron_count_text("4294967296"); // u32::MAX + 1
        assert_eq!(
            form.validation_errors(0).electron_count(),
            Some(&ElectronCountInputError::NotAWholeNumber)
        );
    }

    #[test]
    fn electron_count_reset_restores_neutral_input() {
        let mut form = valid_detailed_carbon();
        form.set_electron_count_text("9");
        form.reset_electron_count_to_neutral();
        assert_eq!(form.electron_count_text(), "6");
    }

    // ---- Schematic Bohr-style diagram model -------------------------------

    fn shell_tuples(electron_count: u32) -> Vec<(u32, u64, u32)> {
        educational_bohr_shell_filling(electron_count)
            .into_iter()
            .map(|shell| {
                (
                    shell.shell_number(),
                    shell.capacity(),
                    shell.electron_count(),
                )
            })
            .collect()
    }

    #[test]
    fn bohr_shell_filling_is_sequential_2n_squared_and_exact() {
        assert!(
            educational_bohr_shell_filling(0).is_empty(),
            "zero electrons occupy no shell in the model"
        );
        assert_eq!(shell_tuples(1), vec![(1, 2, 1)]);
        assert_eq!(shell_tuples(2), vec![(1, 2, 2)]);
        assert_eq!(shell_tuples(6), vec![(1, 2, 2), (2, 8, 4)]);
        assert_eq!(shell_tuples(10), vec![(1, 2, 2), (2, 8, 8)]);
        assert_eq!(shell_tuples(11), vec![(1, 2, 2), (2, 8, 8), (3, 18, 1)]);
        // Twenty electrons demonstrate the deliberately simple sequential
        // educational fill (2, 8, 10); this is not calcium's quantum electron
        // configuration and must never be labeled as one.
        assert_eq!(shell_tuples(20), vec![(1, 2, 2), (2, 8, 8), (3, 18, 10)]);

        for electron_count in [1_u32, 2, 6, 10, 11, 20, 118, 1_000] {
            let shells = educational_bohr_shell_filling(electron_count);
            assert_eq!(
                shells
                    .iter()
                    .map(|shell| u64::from(shell.electron_count()))
                    .sum::<u64>(),
                u64::from(electron_count),
                "the schematic fill must preserve the exact input count"
            );
            assert!(
                shells
                    .iter()
                    .all(|shell| u64::from(shell.electron_count()) <= shell.capacity()),
                "no shell may exceed its simplified capacity"
            );
        }
    }

    #[test]
    fn bohr_shell_filling_handles_u32_max_deterministically() {
        let shells = educational_bohr_shell_filling(u32::MAX);
        assert_eq!(
            shells
                .iter()
                .map(|shell| u64::from(shell.electron_count()))
                .sum::<u64>(),
            u64::from(u32::MAX)
        );
        assert!(
            shells.len() < 20_000,
            "the exact distribution remains bounded even for the largest input representation"
        );
        assert!(
            shells.windows(2).all(|pair| {
                pair[0].shell_number() + 1 == pair[1].shell_number()
                    && u64::from(pair[0].electron_count()) == pair[0].capacity()
            }),
            "every shell before the last is filled sequentially in shell-number order"
        );
    }

    #[test]
    fn bohr_nucleus_model_switches_strictly_at_mass_number_40() {
        let potassium_39 = isotope_by_mass_number(19, 39).expect("K-39 is tabulated");
        assert_eq!(
            BohrNucleusRenderingModel::for_isotope(potassium_39),
            BohrNucleusRenderingModel::IndividualNucleons {
                proton_count: 19,
                neutron_count: 20,
            },
            "A=39 is strictly below the individual-nucleon cutoff"
        );

        let calcium_40 = isotope_by_mass_number(20, 40).expect("Ca-40 is tabulated");
        assert_eq!(
            BohrNucleusRenderingModel::for_isotope(calcium_40),
            BohrNucleusRenderingModel::SimplifiedNucleus {
                proton_count: 20,
                neutron_count: 20,
            },
            "A=40 is already at the simplified-nucleus threshold"
        );
        assert!(
            !BohrNucleusRenderingModel::for_isotope(calcium_40).is_individual(),
            "the threshold is not an off-by-one individual rendering case"
        );
    }

    #[test]
    fn bohr_diagram_model_carries_exact_label_values() {
        let carbon_13 = isotope_by_mass_number(6, 13).expect("C-13 is tabulated");
        let model = BohrAtomDiagramModel::new(carbon_13, 5);
        assert_eq!(model.atomic_number(), 6);
        assert_eq!(model.proton_count(), 6);
        assert_eq!(model.mass_number(), 13);
        assert_eq!(model.neutron_count(), 7);
        assert_eq!(model.electron_count(), 5);
        assert_eq!(model.input_charge_e(), 1, "Z - E = 6 - 5");
        assert_eq!(
            model.neutral_atomic_mass_u(),
            carbon_13.atomic_mass.mass_u,
            "the mass in u is copied from the tabulated neutral atomic mass"
        );
        assert_ne!(
            f64::from(model.mass_number()),
            model.neutral_atomic_mass_u(),
            "integer mass number A and neutral atomic mass in u are distinct quantities"
        );
        assert_eq!(
            model
                .shell_filling()
                .iter()
                .map(|shell| shell.electron_count())
                .sum::<u32>(),
            5
        );
    }

    #[test]
    fn bohr_diagram_model_zero_electrons_is_exact_bare_nucleus_input() {
        let carbon_12 = isotope_by_mass_number(6, 12).expect("C-12 is tabulated");
        let model = BohrAtomDiagramModel::new(carbon_12, 0);
        assert!(model.shell_filling().is_empty());
        assert_eq!(model.electron_count(), 0);
        assert_eq!(model.input_charge_e(), 6);
    }

    #[test]
    fn bohr_quick_preview_uses_natural_default_and_neutral_input() {
        let form = AddAtomForm::quick_add(element(5));
        let preview = form
            .bohr_atom_preview()
            .expect("boron has a representative natural default");
        assert_eq!(
            preview.value_source(),
            BohrAtomValueSource::RepresentativeNaturalDefaultNeutralInput
        );
        assert_eq!(preview.model().mass_number(), 11);
        assert_eq!(preview.model().neutron_count(), 6);
        assert_eq!(preview.model().electron_count(), 5);
        assert_eq!(preview.model().input_charge_e(), 0);
    }

    #[test]
    fn bohr_detailed_preview_follows_current_isotope_and_electron_input() {
        let mut form = valid_detailed_carbon();
        form.set_mass_number_text("13");
        form.set_electron_count_text("5");

        let preview = form
            .bohr_atom_preview()
            .expect("consistent detailed input produces a schematic model");
        assert_eq!(
            preview.value_source(),
            BohrAtomValueSource::DetailedFormCurrentInput
        );
        assert_eq!(preview.model().mass_number(), 13);
        assert_eq!(preview.model().neutron_count(), 7);
        assert_eq!(preview.model().electron_count(), 5);
        assert_eq!(preview.model().input_charge_e(), 1);
    }

    #[test]
    fn bohr_detailed_preview_requires_consistent_isotope_inputs() {
        let mut form = valid_detailed_carbon();
        form.set_neutron_count_text("not a number");
        assert_eq!(
            form.bohr_atom_preview(),
            Err(BohrAtomPreviewUnavailable::IsotopeInputUnavailable),
            "the still-valid mass field must not silently override an inconsistent neutron input"
        );

        form.set_neutron_count_text("6");
        assert!(
            form.bohr_atom_preview().is_ok(),
            "correcting the companion input restores the same tabulated isotope"
        );
    }

    #[test]
    fn bohr_detailed_preview_does_not_substitute_neutral_count_for_invalid_input() {
        let mut form = valid_detailed_carbon();
        form.set_electron_count_text("not a whole number");
        assert_eq!(
            form.bohr_atom_preview(),
            Err(BohrAtomPreviewUnavailable::ElectronCountInputUnavailable),
            "invalid detailed input is explicit rather than silently replaced by E = Z"
        );
    }

    #[test]
    fn bohr_detailed_preview_reports_isotope_and_electron_unavailability_together() {
        let mut form = valid_detailed_carbon();
        form.set_mass_number_text("");
        form.set_neutron_count_text("");
        form.set_electron_count_text("");
        assert_eq!(
            form.bohr_atom_preview(),
            Err(BohrAtomPreviewUnavailable::IsotopeAndElectronCountInputUnavailable)
        );
    }

    #[test]
    fn bohr_preview_is_unavailable_until_explicit_isotope_for_technetium() {
        let quick = AddAtomForm::quick_add(element(43));
        match quick
            .bohr_atom_preview()
            .expect_err("Tc has no representative natural default")
        {
            BohrAtomPreviewUnavailable::NaturalDefault { error } => {
                assert!(matches!(
                    error,
                    QuickAddError::Unavailable {
                        atomic_number: 43,
                        ..
                    }
                ));
            }
            other => panic!("unexpected quick-preview availability case: {other:?}"),
        }

        let mut detailed = AddAtomForm::detailed_add(element(43));
        assert_eq!(
            detailed.bohr_atom_preview(),
            Err(BohrAtomPreviewUnavailable::IsotopeInputUnavailable),
            "no substitute isotope is invented for the empty initial detailed input"
        );

        detailed.set_neutron_count_text("55");
        let preview = detailed
            .bohr_atom_preview()
            .expect("explicit tabulated Tc-98 input is available");
        assert_eq!(preview.model().mass_number(), 98);
        assert_eq!(preview.model().neutron_count(), 55);
        assert_eq!(preview.model().electron_count(), 43);
        assert!(matches!(
            preview.model().nucleus_rendering(),
            BohrNucleusRenderingModel::SimplifiedNucleus {
                proton_count: 43,
                neutron_count: 55,
            }
        ));
    }

    // ---- Natural-default isotope shortcut --------------------------------

    #[test]
    fn natural_default_isotope_matches_quick_add_availability_for_every_element() {
        for z in 1..=118_u8 {
            let form = AddAtomForm::detailed_add(element(z));
            match form.natural_default_isotope() {
                Ok(isotope) => {
                    assert_eq!(
                        Some(isotope.mass_number),
                        form.quick_add_availability().default_mass_number(),
                        "the inspectable default must be the quick-add default for Z={z}"
                    );
                    assert_eq!(isotope.atomic_number, z);
                    assert!(
                        isotope.natural_abundance.is_some(),
                        "the natural default of Z={z} must be in representative natural composition"
                    );
                }
                Err(QuickAddError::Unavailable {
                    atomic_number,
                    reason,
                    ..
                }) => {
                    assert_eq!(atomic_number, z);
                    assert!(!form.quick_add_availability().is_available());
                    assert_eq!(
                        Some(reason),
                        form.quick_add_availability().unavailable_reason(),
                        "the refusal reason must be the carried reference-data reason for Z={z}"
                    );
                }
                Err(other) => panic!("unexpected natural-default error for Z={z}: {other}"),
            }
        }
    }

    #[test]
    fn natural_default_selection_restores_prefilled_isotope_after_edits() {
        let mut form = valid_detailed_carbon();
        form.set_mass_number_text("13");
        assert_eq!(form.neutron_count_text(), "7");

        let isotope = form
            .select_natural_default_isotope()
            .expect("carbon has a natural default");
        assert_eq!(isotope.mass_number, 12);
        assert_eq!(isotope.neutron_count, 6);
        assert_eq!(form.mass_number_text(), "12");
        assert_eq!(
            form.neutron_count_text(),
            "6",
            "the neutron input synchronizes as the direct visible consequence"
        );
        assert!(
            !form.validation_errors(0).has_errors(),
            "the shortcut output passes ordinary detailed validation"
        );
        let addition = form.finish(context(0)).expect("valid after the shortcut");
        assert_eq!(addition.atom_spec().species().mass_number(), 12);
        assert_eq!(addition.atom_spec().species().neutron_count(), 6);
    }

    #[test]
    fn natural_default_selection_uses_most_abundant_representative_isotope() {
        // Boron-11 (about 80%) is more abundant than boron-10 (about 20%).
        let mut boron = AddAtomForm::detailed_add(element(5));
        boron.set_mass_number_text("10");
        boron
            .select_natural_default_isotope()
            .expect("boron has a natural default");
        assert_eq!(boron.mass_number_text(), "11");
        assert_eq!(boron.neutron_count_text(), "6");

        // Chlorine-35 (about 76%) is more abundant than chlorine-37 (about 24%).
        let mut chlorine = AddAtomForm::detailed_add(element(17));
        chlorine.set_mass_number_text("37");
        chlorine
            .select_natural_default_isotope()
            .expect("chlorine has a natural default");
        assert_eq!(chlorine.mass_number_text(), "35");
        assert_eq!(chlorine.neutron_count_text(), "18");
    }

    #[test]
    fn natural_default_selection_overwrites_invalid_companion_text_through_sync() {
        let mut form = valid_detailed_carbon();
        form.set_mass_number_text("garbage");
        form.set_neutron_count_text("also garbage");

        form.select_natural_default_isotope()
            .expect("carbon has a natural default");
        assert_eq!(form.mass_number_text(), "12");
        assert_eq!(form.neutron_count_text(), "6");
        assert!(
            !form.validation_errors(0).has_errors(),
            "the synchronized rewrite validates like typed input"
        );
    }

    #[test]
    fn natural_default_selection_is_refused_with_reason_for_technetium() {
        let mut form = AddAtomForm::detailed_add(element(43));
        let error = form
            .select_natural_default_isotope()
            .expect_err("technetium has no defensible natural default");
        match error {
            QuickAddError::Unavailable {
                atomic_number,
                reason,
                ..
            } => {
                assert_eq!(atomic_number, 43);
                assert_eq!(reason, NO_NATURAL_ABUNDANCE_REASON);
            }
            other => panic!("unexpected error: {other}"),
        }
        assert_eq!(
            form.mass_number_text(),
            "",
            "no substitute isotope is invented"
        );
        assert_eq!(form.neutron_count_text(), "");

        // A refusal never destroys explicit input the user already validated.
        form.set_neutron_count_text("55");
        assert_eq!(form.mass_number_text(), "98");
        let error = form
            .select_natural_default_isotope()
            .expect_err("technetium still has no natural default");
        assert!(matches!(error, QuickAddError::Unavailable { .. }));
        assert_eq!(
            form.mass_number_text(),
            "98",
            "the refusal leaves validated explicit input untouched"
        );
        assert_eq!(form.neutron_count_text(), "55");
        assert!(
            !form.validation_errors(0).has_errors(),
            "the explicit Tc-98 selection remains valid reference input"
        );
    }

    #[test]
    fn natural_default_selection_refusal_covers_every_element_without_a_default() {
        let mut checked = 0_u32;
        for z in 1..=118_u8 {
            let availability = crate::data::quick_add_availability_by_number(z).expect("in table");
            if availability.is_available() {
                continue;
            }
            checked += 1;
            let mut form = AddAtomForm::detailed_add(element(z));
            let before_mass = form.mass_number_text().to_owned();
            let before_neutron = form.neutron_count_text().to_owned();
            assert!(
                form.natural_default_isotope().is_err(),
                "inspection must report unavailability for Z={z}"
            );
            assert!(
                form.select_natural_default_isotope().is_err(),
                "the shortcut must refuse for Z={z}"
            );
            assert_eq!(form.mass_number_text(), before_mass);
            assert_eq!(form.neutron_count_text(), before_neutron);
        }
        assert!(checked > 0, "some elements have no natural default");
    }

    #[test]
    fn natural_default_selection_reaches_quick_add_species_through_normal_validation() {
        // The shortcut is not a validation bypass: finishing afterwards runs
        // the same detailed validation as typed input and lands on the same
        // species quick add would use.
        for z in [1_u8, 6, 8, 17, 26, 79, 92] {
            let mut detailed = AddAtomForm::detailed_add(element(z));
            detailed
                .select_natural_default_isotope()
                .expect("these elements have natural defaults");
            let detailed_addition = detailed.finish(context(0)).unwrap_or_else(|errors| {
                panic!("Z={z} must validate after the shortcut: {errors}")
            });
            let quick_addition = AddAtomForm::quick_add(element(z))
                .finish(context(0))
                .expect("quick add is valid for these elements");
            assert_eq!(
                detailed_addition.atom_spec().species(),
                quick_addition.atom_spec().species(),
                "Z={z}: the detailed shortcut species matches the quick-add natural default"
            );
            assert_eq!(detailed_addition.isotope(), quick_addition.isotope());
        }
    }

    #[test]
    fn fragment_multiplicity_zero_is_non_positive() {
        let mut form = valid_detailed_carbon();
        form.set_fragment_multiplicity_mode(MultiplicityInputMode::Manual);
        form.set_fragment_multiplicity_text("0");
        assert_eq!(
            form.validation_errors(0).fragment_multiplicity(),
            Some(&MultiplicityInputError::Invalid(
                DomainError::NonPositiveMultiplicity
            ))
        );
    }

    #[test]
    fn fragment_multiplicity_parity_is_enforced() {
        let mut form = valid_detailed_carbon(); // 6 electrons, even
        form.set_fragment_multiplicity_mode(MultiplicityInputMode::Manual);
        form.set_fragment_multiplicity_text("2"); // even multiplicity: wrong parity
        assert_eq!(
            form.validation_errors(0).fragment_multiplicity(),
            Some(&MultiplicityInputError::Invalid(
                DomainError::MultiplicityParityMismatch {
                    multiplicity: 2,
                    electron_count: 6,
                }
            ))
        );
    }

    #[test]
    fn fragment_multiplicity_bound_is_electron_count_plus_one() {
        let mut form = valid_detailed_carbon(); // 6 electrons: maximum odd M is 7
        form.set_fragment_multiplicity_mode(MultiplicityInputMode::Manual);

        form.set_fragment_multiplicity_text("7");
        assert!(
            form.validation_errors(0).fragment_multiplicity().is_none(),
            "M = E + 1 is the inclusive maximum"
        );

        form.set_fragment_multiplicity_text("9");
        assert_eq!(
            form.validation_errors(0).fragment_multiplicity(),
            Some(&MultiplicityInputError::Invalid(
                DomainError::MultiplicityExceedsElectronCount {
                    multiplicity: 9,
                    electron_count: 6,
                }
            ))
        );
    }

    #[test]
    fn fragment_multiplicity_parity_follows_the_configured_electron_count() {
        let mut form = valid_detailed_carbon();
        form.set_electron_count_text("5"); // odd fragment count
        form.set_fragment_multiplicity_mode(MultiplicityInputMode::Manual);

        form.set_fragment_multiplicity_text("3"); // odd M: wrong parity for odd count
        assert!(matches!(
            form.validation_errors(0).fragment_multiplicity(),
            Some(MultiplicityInputError::Invalid(
                DomainError::MultiplicityParityMismatch { .. }
            ))
        ));

        form.set_fragment_multiplicity_text("2"); // even M: doublet input is compatible
        assert!(form.validation_errors(0).fragment_multiplicity().is_none());
    }

    #[test]
    fn manual_multiplicity_empty_and_non_numeric_are_reported() {
        let mut form = valid_detailed_carbon();
        form.set_fragment_multiplicity_mode(MultiplicityInputMode::Manual);
        form.set_total_multiplicity_mode(MultiplicityInputMode::Manual);

        let errors = form.validation_errors(0);
        assert_eq!(
            errors.fragment_multiplicity(),
            Some(&MultiplicityInputError::Empty)
        );
        assert_eq!(
            errors.total_multiplicity(),
            Some(&MultiplicityInputError::Empty)
        );

        form.set_fragment_multiplicity_text("1.5");
        form.set_total_multiplicity_text("two");
        let errors = form.validation_errors(0);
        assert_eq!(
            errors.fragment_multiplicity(),
            Some(&MultiplicityInputError::NotAWholeNumber)
        );
        assert_eq!(
            errors.total_multiplicity(),
            Some(&MultiplicityInputError::NotAWholeNumber)
        );
    }

    #[test]
    fn automatic_mode_ignores_manual_text_but_retains_it() {
        let mut form = valid_detailed_carbon();
        form.set_fragment_multiplicity_mode(MultiplicityInputMode::Manual);
        form.set_fragment_multiplicity_text("garbage");
        form.set_fragment_multiplicity_mode(MultiplicityInputMode::AutomaticLowestValid);

        assert!(
            form.validation_errors(0).fragment_multiplicity().is_none(),
            "automatic mode never validates the manual text"
        );
        assert_eq!(
            form.fragment_multiplicity_text(),
            "garbage",
            "text is retained across toggle round-trips"
        );
    }

    #[test]
    fn total_multiplicity_bound_uses_resulting_total_not_fragment_count() {
        let mut form = valid_detailed_carbon(); // 6 electrons added
        form.set_total_multiplicity_mode(MultiplicityInputMode::Manual);

        // Empty scene: resulting total is 6, so M = 9 exceeds 6 + 1 = 7.
        form.set_total_multiplicity_text("9");
        assert!(matches!(
            form.validation_errors(0).total_multiplicity(),
            Some(MultiplicityInputError::Invalid(
                DomainError::MultiplicityExceedsElectronCount { .. }
            ))
        ));

        // Scene with 10 electrons already: resulting total is 16, so M = 9 is
        // within the bound — but even/odd parity still applies (16 is even, 9 odd).
        assert!(
            form.validation_errors(10).total_multiplicity().is_none(),
            "the same input validates against the resulting total of the larger system"
        );
    }

    #[test]
    fn multiplicity_parse_errors_are_reported_even_when_electron_count_is_invalid() {
        let mut form = valid_detailed_carbon();
        form.set_electron_count_text("bad");
        form.set_fragment_multiplicity_mode(MultiplicityInputMode::Manual);
        form.set_fragment_multiplicity_text("also bad");

        let errors = form.validation_errors(0);
        assert_eq!(
            errors.electron_count(),
            Some(&ElectronCountInputError::NotAWholeNumber)
        );
        assert_eq!(
            errors.fragment_multiplicity(),
            Some(&MultiplicityInputError::NotAWholeNumber),
            "parse-level errors do not depend on the electron count"
        );
    }

    #[test]
    fn multiplicity_bounds_are_skipped_when_electron_count_is_invalid() {
        let mut form = valid_detailed_carbon();
        form.set_electron_count_text("bad");
        form.set_fragment_multiplicity_mode(MultiplicityInputMode::Manual);
        form.set_fragment_multiplicity_text("2"); // parses, but there is no count to validate against
        form.set_total_multiplicity_mode(MultiplicityInputMode::Manual);
        form.set_total_multiplicity_text("2");

        let errors = form.validation_errors(0);
        assert!(errors.electron_count().is_some());
        assert!(
            errors.fragment_multiplicity().is_none(),
            "the dependent parity/bound check cannot run without a valid count"
        );
        assert!(errors.total_multiplicity().is_none());
        assert!(
            form.finish(context(0)).is_err(),
            "the invalid electron count still blocks output"
        );
    }

    #[test]
    fn resulting_total_overflow_is_a_structured_error_not_a_panic() {
        let form = valid_detailed_carbon();
        let errors = form.validation_errors(u64::MAX);
        assert_eq!(
            errors.electron_count(),
            Some(&ElectronCountInputError::ResultingTotalOverflow)
        );
    }

    // ---- State machine behavior ------------------------------------------

    #[test]
    fn synchronization_never_rewrites_the_field_being_edited() {
        let mut form = valid_detailed_carbon();
        form.set_mass_number_text("013");
        assert_eq!(form.mass_number_text(), "013", "verbatim text is retained");
        assert_eq!(
            form.neutron_count_text(),
            "7",
            "companions synchronize arithmetically"
        );
        assert!(
            !form.validation_errors(0).has_errors(),
            "leading zeros still parse as the same whole number"
        );
    }

    #[test]
    fn whitespace_padded_input_validates_but_is_retained_verbatim() {
        let mut form = valid_detailed_carbon();
        form.set_mass_number_text(" 13 ");
        assert_eq!(form.mass_number_text(), " 13 ");
        assert!(
            form.finish(context(0)).is_ok(),
            "surrounding ASCII whitespace is ignored when parsing"
        );
    }

    #[test]
    fn mode_switching_retains_detailed_input() {
        let mut form = AddAtomForm::detailed_add(element(6));
        form.set_mass_number_text("14");
        form.set_electron_count_text("5");
        form.set_mode(AddAtomMode::Quick);
        form.set_mode(AddAtomMode::Detailed);

        assert_eq!(form.mass_number_text(), "14");
        assert_eq!(form.electron_count_text(), "5");
    }

    #[test]
    fn validation_errors_and_finish_are_consistent() {
        let mut form = valid_detailed_carbon();
        form.set_mass_number_text("x");
        form.set_electron_count_text("y");

        let live = form.validation_errors(0);
        let finish = form
            .finish(context(0))
            .expect_err("invalid input must fail");
        assert_eq!(
            live, finish,
            "live validation and finishing share one validation core"
        );
    }

    #[test]
    fn finish_does_not_mutate_the_form() {
        let mut form = valid_detailed_carbon();
        form.set_mass_number_text("13");
        let before_mass = form.mass_number_text().to_owned();
        let before_neutron = form.neutron_count_text().to_owned();

        let first = form.finish(context(0)).expect("valid");
        let second = form.finish(context(0)).expect("finishing is repeatable");
        assert_eq!(first.atom_spec(), second.atom_spec());
        assert_eq!(form.mass_number_text(), before_mass);
        assert_eq!(form.neutron_count_text(), before_neutron);
    }

    #[test]
    fn invalid_input_can_be_corrected_and_resubmitted() {
        let mut form = valid_detailed_carbon();
        form.set_electron_count_text("-3");
        assert!(form.finish(context(0)).is_err());

        form.set_electron_count_text("-3".replace('-', "")); // user deletes the minus sign
        let addition = form.finish(context(0)).expect("corrected input validates");
        assert_eq!(addition.atom_spec().input_electron_count(), 3);
    }

    // ---- Honesty boundaries ----------------------------------------------

    #[test]
    fn backend_support_is_never_implied_for_any_element() {
        for z in 1..=118_u8 {
            let form = AddAtomForm::quick_add(element(z));
            assert!(
                matches!(form.backend_support(), BackendSupport::NotEvaluated { .. }),
                "backend support must remain NotEvaluated for Z={z}"
            );
        }
    }

    #[test]
    fn validated_output_carries_unevaluated_backend_support() {
        let quick = AddAtomForm::quick_add(element(6))
            .finish(context(0))
            .expect("quick carbon");
        assert!(matches!(
            quick.backend_support(),
            BackendSupport::NotEvaluated { .. }
        ));

        let detailed = valid_detailed_carbon()
            .finish(context(0))
            .expect("detailed carbon");
        assert!(matches!(
            detailed.backend_support(),
            BackendSupport::NotEvaluated { .. }
        ));
    }

    #[test]
    fn automatic_multiplicity_resolution_is_lowest_valid_not_a_ground_state() {
        // Even fragment count: singlet input intent. Odd: doublet.
        for (z, expected) in [(6_u8, 1_u32), (7, 2), (8, 1), (1, 2)] {
            let addition = AddAtomForm::quick_add(element(z))
                .finish(context(0))
                .expect("quick add valid");
            assert_eq!(addition.atom_spec().input_multiplicity().get(), expected);
        }

        // The automatic total selection resolves to singlet/doublet purely by
        // electron-count parity, with no energetic evaluation anywhere.
        let addition = AddAtomForm::quick_add(element(6))
            .finish(context(0))
            .expect("quick carbon");
        let selection = addition.resulting_multiplicity();
        assert_eq!(selection.resolve(6).map(|m| m.get()), Ok(1));
        assert_eq!(selection.resolve(11).map(|m| m.get()), Ok(2));
    }

    #[test]
    fn fragment_intent_never_leaks_into_the_total_selection() {
        let mut form = valid_detailed_carbon();
        form.set_fragment_multiplicity_mode(MultiplicityInputMode::Manual);
        form.set_fragment_multiplicity_text("5"); // quintet fragment intent, valid for 6 electrons

        let addition = form.finish(context(0)).expect("valid input");
        assert_eq!(addition.atom_spec().input_multiplicity().get(), 5);
        assert_eq!(
            addition.resulting_multiplicity(),
            MultiplicitySelection::AutomaticLowestValid,
            "the authoritative total selection is unaffected by fragment intent"
        );
        assert_eq!(
            addition
                .resulting_multiplicity()
                .resolve(6)
                .map(|m| m.get()),
            Ok(1),
            "the total system resolves to its own automatic input value"
        );
    }

    // ---- Domain integration ------------------------------------------------

    #[test]
    fn detailed_output_integrates_with_domain_scene_command() {
        let mut form = valid_detailed_carbon();
        form.set_mass_number_text("13");
        form.set_fragment_multiplicity_mode(MultiplicityInputMode::Manual);
        form.set_fragment_multiplicity_text("3");

        let addition = form.finish(context(0)).expect("valid detailed input");
        let mut scene = ChemicalScene::new();
        let outcome = scene
            .apply_command(addition.to_domain_command())
            .expect("the domain accepts form output without further errors");

        assert!(matches!(
            outcome.effect(),
            crate::domain::CommandEffect::AtomAdded { .. }
        ));
        assert_eq!(scene.atom_count(), 1);
        assert_eq!(scene.electronic_state().total_electron_count(), 6);
        assert_eq!(
            scene.electronic_state().multiplicity().get(),
            1,
            "automatic selection resolves to the lowest valid total input"
        );
        let record = scene.atoms().next().expect("one atom exists");
        assert_eq!(record.species().mass_number(), 13);
        assert_eq!(record.input_multiplicity().get(), 3);
        assert!(scene.validate().is_ok());
    }

    #[test]
    fn quick_add_output_integrates_with_domain_scene_command() {
        let addition = AddAtomForm::quick_add(element(1))
            .finish(context(0))
            .expect("quick hydrogen");
        let mut scene = ChemicalScene::new();
        scene
            .apply_command(addition.to_domain_command())
            .expect("domain accepts quick-add output");
        assert_eq!(scene.electronic_state().total_electron_count(), 1);
        assert_eq!(scene.electronic_state().multiplicity().get(), 2);
    }

    #[test]
    fn to_domain_command_carries_spec_and_selection() {
        let addition = valid_detailed_carbon().finish(context(0)).expect("valid");
        match addition.to_domain_command() {
            DomainCommand::AddAtom {
                atom,
                resulting_multiplicity,
            } => {
                assert_eq!(atom, addition.atom_spec());
                assert_eq!(resulting_multiplicity, addition.resulting_multiplicity());
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    // ---- Tabulated isotope access ------------------------------------------

    #[test]
    fn tabulated_isotopes_are_exposed_for_detailed_selection() {
        let form = valid_detailed_carbon();
        let isotopes = form.tabulated_isotopes();
        assert!(!isotopes.is_empty());
        assert!(isotopes.iter().all(|isotope| isotope.atomic_number == 6));
        assert!(
            isotopes.iter().any(|isotope| isotope.mass_number == 12),
            "the natural default is part of the detailed selection set"
        );
        assert!(
            isotopes
                .windows(2)
                .all(|pair| pair[0].mass_number < pair[1].mass_number),
            "rows are sorted by mass number"
        );
    }

    #[test]
    fn symbol_lookup_constructs_equivalent_forms() {
        let oxygen = element_by_symbol("O").expect("oxygen exists");
        let form = AddAtomForm::quick_add(oxygen);
        let addition = form.finish(context(0)).expect("quick oxygen");
        assert_eq!(addition.atom_spec().species().mass_number(), 16);
        assert_eq!(addition.atom_spec().input_electron_count(), 8);
    }
}
