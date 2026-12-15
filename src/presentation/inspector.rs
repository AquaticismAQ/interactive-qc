//! Selection inspector model and egui rendering.
//!
//! The inspector is deliberately built in two steps. [`build_inspector_model`]
//! converts authoritative scene state, input bookkeeping, reference data,
//! derived connectivity and explicit scientific gaps into a UI-independent
//! model. [`show_inspector_panel`] renders that model without changing its
//! meaning. This separation makes it difficult for a calculated-looking label
//! to sneak into the wrong authority category.
//!
//! Important boundaries reflected in every row:
//!
//! * positions, velocities, nuclear identities and total electronic state are
//!   authoritative input state;
//! * per-atom electron counts, `Z − E` input charges and fragment
//!   multiplicities are exact configured input bookkeeping, never calculated
//!   populations;
//! * bonds, components, formulas and aggregate masses are derived from the
//!   current atoms plus reference data/cache and are labeled with freshness;
//! * backend-dependent populations, forces, energies and exact bond types are
//!   unavailable until a real validated backend supplies them.

use std::collections::BTreeSet;

use bevy_egui::egui::{self, Color32};
use egui_extras::{Column, TableBuilder};

use crate::data::{
    BackendSupport, CovalentRadiusEvidence, MassDetermination, ReferenceDataLookup,
    element_by_number, isotope_by_mass_number,
};
use crate::domain::{
    AtomId, AtomRecord, BondAnalysisMode, BondId, ChemicalScene, mass_inventory_for_species,
    molecular_formula_for_species,
};
use crate::i18n::{tr, tr_args};
use crate::interaction::{AtomId as InteractionAtomId, BondId as InteractionBondId, Focus};
use crate::presentation::ui_common::{
    analysis_confidence_text, analysis_provenance_text, backend_support_detail,
    bond_analysis_mode_explanation, bond_analysis_mode_name, connectivity_is_not_current,
    connectivity_status_text, format_count, format_input_charge_e,
};

/// Coarse kind of focus represented by an inspector model.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum InspectorFocusKind {
    /// Explicit empty-inspector state.
    Empty,
    /// One authoritative atom.
    Atom,
    /// One derived connected component.
    Molecule,
    /// One derived bond-cache record.
    Bond,
    /// Focus refers to an object unavailable in the current scene/cache.
    Missing,
    /// The focused kind exists only as derived state which is not current for
    /// the active analysis mode/settings, so details are deliberately withheld.
    Unavailable,
}

/// Authority category of a row. This text is rendered next to the row so
/// authority is not conveyed by color or position alone.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum InspectorValueStatus {
    /// Authoritative input state of the scene.
    Authoritative,
    /// Exact configured input bookkeeping or sourced reference input data.
    InputBookkeeping,
    /// Derived/cache/reference-data aggregation, never authoritative chemistry.
    Derived,
    /// Scientifically or operationally unavailable in the current build.
    Unavailable,
}

impl InspectorValueStatus {
    /// User-visible category label.
    pub fn label(self) -> String {
        match self {
            Self::Authoritative => tr("inspector-status-authoritative"),
            Self::InputBookkeeping => tr("inspector-status-input-bookkeeping"),
            Self::Derived => tr("inspector-status-derived-cache"),
            Self::Unavailable => tr("inspector-status-unavailable"),
        }
    }
}

/// One inspector row with explicit units/provenance in its value or note.
#[derive(Clone, Debug, PartialEq)]
pub struct InspectorRow {
    /// Short row label.
    pub label: String,
    /// User-visible value, already including units where applicable.
    pub value: String,
    /// Optional caveat/provenance explanation.
    pub note: Option<String>,
    /// Authority category.
    pub status: InspectorValueStatus,
}

impl InspectorRow {
    fn new(
        status: InspectorValueStatus,
        label: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
        Self {
            label: label.into(),
            value: value.into(),
            note: None,
            status,
        }
    }

    fn noted(
        status: InspectorValueStatus,
        label: impl Into<String>,
        value: impl Into<String>,
        note: impl Into<String>,
    ) -> Self {
        Self {
            label: label.into(),
            value: value.into(),
            note: Some(note.into()),
            status,
        }
    }
}

/// A collapsible group of rows. Empty sections retain an explanation so the
/// authority boundary remains visible instead of silently disappearing.
#[derive(Clone, Debug, PartialEq)]
pub struct InspectorSection {
    /// Section title.
    pub title: String,
    /// Rows in display order.
    pub rows: Vec<InspectorRow>,
    /// Explanation rendered when the section has no rows.
    pub empty_explanation: Option<String>,
}

impl InspectorSection {
    fn new(title: impl Into<String>, rows: Vec<InspectorRow>) -> Self {
        Self {
            title: title.into(),
            rows,
            empty_explanation: None,
        }
    }

    fn with_empty_explanation(mut self, explanation: impl Into<String>) -> Self {
        self.empty_explanation = Some(explanation.into());
        self
    }
}

/// UI-independent inspector content.
#[derive(Clone, Debug, PartialEq)]
pub struct InspectorModel {
    /// Focus kind.
    pub kind: InspectorFocusKind,
    /// Main title.
    pub title: String,
    /// Secondary explanatory line.
    pub subtitle: String,
    /// True only for the explicit no-selection state.
    pub empty_state: bool,
    /// Separated content sections.
    pub sections: Vec<InspectorSection>,
    /// Non-fatal caveats shown before the sections.
    pub warnings: Vec<String>,
}

impl InspectorModel {
    /// Rows of sections with an exact title. Used by tests to assert on model
    /// content without depending on section ordering.
    #[cfg(test)]
    fn section_rows<'a>(
        &'a self,
        section_title: &'a str,
    ) -> impl Iterator<Item = &'a InspectorRow> + 'a {
        self.sections
            .iter()
            .filter(move |section| section.title == section_title)
            .flat_map(|section| section.rows.iter())
    }
}

fn to_domain_atom_id(id: InteractionAtomId) -> Option<AtomId> {
    AtomId::new(id.raw()).ok()
}

fn to_domain_bond_id(id: InteractionBondId) -> Option<BondId> {
    BondId::new(id.raw()).ok()
}

fn species_text(species: crate::domain::NuclearSpecies) -> String {
    let z = species.z();
    let mass_number = species.mass_number();
    if let Ok(z_u8) = u8::try_from(z)
        && let Some(element) = element_by_number(z_u8)
    {
        tr_args(
            "inspector-species-in-table",
            &crate::i18n_args!(
                "symbol" => element.symbol,
                "mass-number" => mass_number.to_string(),
                "z" => z.to_string(),
                "neutron-count" => species.neutron_count().to_string(),
            ),
        )
    } else {
        tr_args(
            "inspector-species-outside-table",
            &crate::i18n_args!(
                "z" => z.to_string(),
                "neutron-count" => species.neutron_count().to_string(),
                "mass-number" => mass_number.to_string(),
            ),
        )
    }
}

fn atom_element(atom: &AtomRecord) -> Option<&'static crate::data::Element> {
    let z = u8::try_from(atom.species().z()).ok()?;
    element_by_number(z)
}

fn atom_title(atom: &AtomRecord) -> String {
    if let Some(element) = atom_element(atom) {
        tr_args(
            "inspector-atom-title-with-element",
            &crate::i18n_args!(
                "atom-id" => atom.id().to_string(),
                "element-name" => element.name,
                "element-symbol" => element.symbol,
            ),
        )
    } else {
        tr_args(
            "inspector-atom-title-element-unavailable",
            &crate::i18n_args!("atom-id" => atom.id().to_string()),
        )
    }
}

fn format_xyz(position: crate::domain::Position) -> String {
    format!(
        "({:.6}, {:.6}, {:.6}) Å",
        position.x().value(),
        position.y().value(),
        position.z().value()
    )
}

fn format_velocity(velocity: crate::domain::Velocity) -> String {
    format!(
        "({:.6}, {:.6}, {:.6}) Å/fs",
        velocity.x().value(),
        velocity.y().value(),
        velocity.z().value()
    )
}

fn scene_overview_section(
    scene: &ChemicalScene,
    connectivity_current_for_active_mode: bool,
) -> InspectorSection {
    let connectivity_row = if connectivity_current_for_active_mode {
        InspectorRow::noted(
            InspectorValueStatus::Derived,
            tr("inspector-label-derived-connectivity"),
            connectivity_status_text(scene.connectivity_status()),
            tr("inspector-note-connectivity-invalidatable"),
        )
    } else {
        InspectorRow::noted(
            InspectorValueStatus::Unavailable,
            tr("inspector-label-derived-connectivity"),
            tr_args(
                "inspector-connectivity-not-current-value",
                &crate::i18n_args!(
                    "status" => connectivity_status_text(scene.connectivity_status()),
                ),
            ),
            tr("inspector-note-connectivity-not-current-withheld"),
        )
    };
    InspectorSection::new(
        tr("inspector-section-scene-overview"),
        vec![
            InspectorRow::new(
                InspectorValueStatus::Authoritative,
                tr("inspector-row-atom-count"),
                format_count(
                    scene.atom_count(),
                    tr("inspector-noun-atom-singular"),
                    tr("inspector-noun-atom-plural"),
                ),
            ),
            InspectorRow::new(
                InspectorValueStatus::Authoritative,
                tr("inspector-row-total-electron-count"),
                scene.electronic_state().total_electron_count().to_string(),
            ),
            InspectorRow::new(
                InspectorValueStatus::Authoritative,
                tr("inspector-row-total-multiplicity"),
                scene.electronic_state().multiplicity().to_string(),
            ),
            InspectorRow::new(
                InspectorValueStatus::Authoritative,
                tr("inspector-row-structure-revision"),
                scene.structure_revision().to_string(),
            ),
            connectivity_row,
        ],
    )
}

fn empty_inspector_model(
    scene: &ChemicalScene,
    connectivity_current_for_active_mode: bool,
) -> InspectorModel {
    InspectorModel {
        kind: InspectorFocusKind::Empty,
        title: tr("inspector-title-nothing-selected"),
        subtitle: tr("inspector-empty-selection-subtitle"),
        empty_state: true,
        sections: vec![scene_overview_section(
            scene,
            connectivity_current_for_active_mode,
        )],
        warnings: Vec::new(),
    }
}

fn missing_inspector_model(title: impl Into<String>, reason: impl Into<String>) -> InspectorModel {
    let reason = reason.into();
    InspectorModel {
        kind: InspectorFocusKind::Missing,
        title: title.into(),
        subtitle: reason.clone(),
        empty_state: false,
        sections: vec![
            InspectorSection::new(
                tr("inspector-section-unavailable-focus"),
                vec![InspectorRow::new(
                    InspectorValueStatus::Unavailable,
                    tr("inspector-row-focused-object"),
                    tr("inspector-value-unavailable-current-scene-cache"),
                )],
            )
            .with_empty_explanation(reason.clone()),
        ],
        warnings: vec![reason],
    }
}

fn connectivity_unavailable_inspector_model(
    scene: &ChemicalScene,
    title: impl Into<String>,
    focused_kind: String,
) -> InspectorModel {
    let reason = tr_args(
        "inspector-connectivity-unavailable-focus-reason",
        &crate::i18n_args!("focused-kind" => focused_kind.clone()),
    );
    InspectorModel {
        kind: InspectorFocusKind::Unavailable,
        title: title.into(),
        subtitle: reason.clone(),
        empty_state: false,
        sections: vec![
            scene_overview_section(scene, false),
            InspectorSection::new(
                tr("inspector-section-unavailable-derived-focus"),
                vec![InspectorRow::noted(
                    InspectorValueStatus::Unavailable,
                    focused_kind,
                    tr("inspector-value-details-withheld"),
                    tr("inspector-note-derived-focus-not-current"),
                )],
            )
            .with_empty_explanation(reason.clone()),
        ],
        warnings: vec![reason],
    }
}

fn atom_reference_rows(atom: &AtomRecord) -> Vec<InspectorRow> {
    let mut rows = Vec::new();
    let species = atom.species();
    if let Some(element) = atom_element(atom) {
        rows.push(InspectorRow::noted(
            InspectorValueStatus::InputBookkeeping,
            tr("inspector-row-reference-element"),
            format!("{} ({})", element.name, element.symbol),
            tr("inspector-note-reference-element"),
        ));
        let backend_row_status = match element.backend_support {
            BackendSupport::Supported { .. } => InspectorValueStatus::InputBookkeeping,
            BackendSupport::NotEvaluated { .. } | BackendSupport::Unsupported { .. } => {
                InspectorValueStatus::Unavailable
            }
        };
        rows.push(InspectorRow::new(
            backend_row_status,
            tr("inspector-row-backend-support"),
            backend_support_detail(element.backend_support),
        ));
        if let Some(radius) = element.covalent_radius {
            let evidence = match radius.evidence {
                CovalentRadiusEvidence::EvaluatedFromMeasurements => {
                    tr("inspector-covalent-radius-evaluated")
                }
                CovalentRadiusEvidence::FewOrNoDirectMeasurements => {
                    tr("inspector-covalent-radius-sparse")
                }
            };
            rows.push(InspectorRow::noted(
                InspectorValueStatus::InputBookkeeping,
                tr("inspector-row-covalent-radius"),
                format!(
                    "{:.3} ± {:.3} Å",
                    radius.radius_angstrom, radius.uncertainty_angstrom
                ),
                tr_args(
                    "inspector-covalent-radius-note",
                    &crate::i18n_args!("evidence" => evidence),
                ),
            ));
        } else {
            rows.push(InspectorRow::new(
                InspectorValueStatus::Unavailable,
                tr("inspector-row-covalent-radius"),
                tr("inspector-value-covalent-radius-unavailable"),
            ));
        }
    } else {
        rows.push(InspectorRow::new(
            InspectorValueStatus::Unavailable,
            tr("inspector-row-reference-element"),
            tr("inspector-value-atomic-number-outside-table"),
        ));
    }

    if let Ok(mass_number) = u16::try_from(species.mass_number())
        && let Ok(z) = u8::try_from(species.z())
        && let Some(isotope) = isotope_by_mass_number(z, mass_number)
    {
        let determination = match isotope.atomic_mass.determination {
            MassDetermination::Evaluated => tr("inspector-mass-determination-evaluated"),
            MassDetermination::IncludesNonExperimental => {
                tr("inspector-mass-determination-includes-nonexperimental")
            }
        };
        let uncertainty = isotope
            .atomic_mass
            .uncertainty_u
            .map(|value| format!(" ± {:.9}", value))
            .unwrap_or_else(|| format!(" {}", tr("inspector-mass-uncertainty-unavailable")));
        rows.push(InspectorRow::noted(
            InspectorValueStatus::InputBookkeeping,
            tr("inspector-row-isotope-mass"),
            format!("{:.9}{} u", isotope.atomic_mass.mass_u, uncertainty),
            tr_args(
                "inspector-isotope-mass-note",
                &crate::i18n_args!("determination" => determination),
            ),
        ));
        let natural = isotope
            .natural_abundance
            .map(|abundance| format!("{:.6}", abundance.atom_fraction))
            .unwrap_or_else(|| tr("inspector-value-not-in-natural-composition").to_owned());
        rows.push(InspectorRow::new(
            InspectorValueStatus::InputBookkeeping,
            tr("inspector-row-representative-natural-abundance"),
            natural,
        ));
    } else {
        rows.push(InspectorRow::new(
            InspectorValueStatus::Unavailable,
            tr("inspector-row-isotope-mass"),
            tr("inspector-value-isotope-mass-unavailable"),
        ));
    }
    rows
}

fn atom_inspector_model(
    scene: &ChemicalScene,
    atom: &AtomRecord,
    connectivity_current_for_active_mode: bool,
) -> InspectorModel {
    let species = atom.species();
    let incident_bonds = if connectivity_current_for_active_mode {
        scene
            .derived_connectivity()
            .bonds()
            .filter(|bond| bond.endpoints().contains(atom.id()))
            .map(|bond| bond.id().to_string())
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };

    let authoritative = InspectorSection::new(
        tr("inspector-section-authoritative-atom-input"),
        vec![
            InspectorRow::new(
                InspectorValueStatus::Authoritative,
                tr("inspector-row-stable-atom-id"),
                atom.id().to_string(),
            ),
            InspectorRow::new(
                InspectorValueStatus::Authoritative,
                tr("inspector-row-nuclear-species"),
                species_text(species),
            ),
            InspectorRow::new(
                InspectorValueStatus::Authoritative,
                tr("inspector-row-protons-z"),
                species.z().to_string(),
            ),
            InspectorRow::new(
                InspectorValueStatus::Authoritative,
                tr("inspector-row-neutrons-n"),
                species.neutron_count().to_string(),
            ),
            InspectorRow::noted(
                InspectorValueStatus::Authoritative,
                tr("inspector-row-mass-number-a"),
                species.mass_number().to_string(),
                tr("inspector-note-mass-number-a"),
            ),
            InspectorRow::new(
                InspectorValueStatus::Authoritative,
                tr("inspector-row-position"),
                format_xyz(atom.position()),
            ),
            InspectorRow::new(
                InspectorValueStatus::Authoritative,
                tr("inspector-row-velocity"),
                format_velocity(atom.velocity()),
            ),
        ],
    );

    let mut input_rows = vec![
        InspectorRow::new(
            InspectorValueStatus::InputBookkeeping,
            tr("inspector-row-configured-atom-input-electrons"),
            atom.input_electron_count().to_string(),
        ),
        InspectorRow::noted(
            InspectorValueStatus::InputBookkeeping,
            tr("inspector-row-input-fragment-charge"),
            format_input_charge_e(i128::from(atom.input_charge_e())),
            tr("inspector-note-input-fragment-charge"),
        ),
        InspectorRow::noted(
            InspectorValueStatus::InputBookkeeping,
            tr("inspector-row-fragment-multiplicity-intent"),
            atom.input_multiplicity().to_string(),
            tr("inspector-note-fragment-multiplicity-intent"),
        ),
    ];
    input_rows.extend(atom_reference_rows(atom));

    let connectivity_status = scene.connectivity_status();
    let derived_rows = if connectivity_current_for_active_mode {
        vec![
            InspectorRow::new(
                InspectorValueStatus::Derived,
                tr("inspector-row-incident-derived-bond-count"),
                format_count(
                    incident_bonds.len(),
                    tr("inspector-noun-bond-singular"),
                    tr("inspector-noun-bond-plural"),
                ),
            ),
            InspectorRow::new(
                InspectorValueStatus::Derived,
                tr("inspector-row-incident-derived-bond-ids"),
                if incident_bonds.is_empty() {
                    tr("inspector-value-no-incident-bonds-current-cache").to_owned()
                } else {
                    incident_bonds.join(", ")
                },
            ),
            InspectorRow::new(
                InspectorValueStatus::Derived,
                tr("inspector-row-connectivity-freshness"),
                connectivity_status_text(connectivity_status),
            ),
            InspectorRow::new(
                InspectorValueStatus::Derived,
                tr("inspector-row-connectivity-authority"),
                tr("inspector-value-connectivity-authority-derived"),
            ),
        ]
    } else {
        vec![
            InspectorRow::noted(
                InspectorValueStatus::Unavailable,
                tr("inspector-row-incident-derived-bond-count"),
                tr("inspector-value-withheld"),
                tr("inspector-note-connectivity-cache-not-current"),
            ),
            InspectorRow::noted(
                InspectorValueStatus::Unavailable,
                tr("inspector-row-incident-derived-bond-ids"),
                tr("inspector-value-withheld"),
                tr("inspector-note-cache-identities-withheld"),
            ),
            InspectorRow::new(
                InspectorValueStatus::Derived,
                tr("inspector-row-connectivity-cache-metadata"),
                connectivity_status_text(connectivity_status),
            ),
            InspectorRow::noted(
                InspectorValueStatus::Unavailable,
                tr("inspector-row-connectivity-authority"),
                tr("inspector-value-no-current-derived-connectivity"),
                tr("inspector-note-no-current-connectivity-authority"),
            ),
        ]
    };

    let unavailable = InspectorSection::new(
        tr("inspector-section-backend-dependent-unavailable"),
        vec![
            InspectorRow::noted(
                InspectorValueStatus::Unavailable,
                tr("inspector-row-calculated-atomic-population"),
                tr("inspector-value-unavailable"),
                tr("inspector-note-no-population-analysis"),
            ),
            InspectorRow::new(
                InspectorValueStatus::Unavailable,
                tr("inspector-row-quantum-force-on-atom"),
                tr("inspector-value-unavailable-no-backend-calculation"),
            ),
            InspectorRow::new(
                InspectorValueStatus::Unavailable,
                tr("inspector-row-per-atom-quantum-energy"),
                tr("inspector-value-energy-decomposition-unavailable"),
            ),
        ],
    );

    let mut warnings = Vec::new();
    if !connectivity_current_for_active_mode {
        warnings.push(tr("inspector-warning-connectivity-details-withheld").to_owned());
    }
    if connectivity_is_not_current(connectivity_status) {
        warnings.push(connectivity_status_text(connectivity_status));
    }

    InspectorModel {
        kind: InspectorFocusKind::Atom,
        title: atom_title(atom),
        subtitle: tr("inspector-atom-subtitle"),
        empty_state: false,
        sections: vec![
            authoritative,
            InspectorSection::new(
                tr("inspector-section-input-bookkeeping-reference-data"),
                input_rows,
            ),
            InspectorSection::new(
                tr("inspector-section-derived-connectivity-cache"),
                derived_rows,
            ),
            unavailable,
        ],
        warnings,
    }
}

fn component_containing(scene: &ChemicalScene, anchor: AtomId) -> Option<Vec<AtomId>> {
    scene
        .connected_components()
        .into_iter()
        .find(|component| component.contains(&anchor))
}

fn molecule_inspector_model(
    scene: &ChemicalScene,
    anchor: AtomId,
    focus_members: &BTreeSet<InteractionAtomId>,
) -> InspectorModel {
    let Some(component) = component_containing(scene, anchor) else {
        return missing_inspector_model(
            tr_args(
                "inspector-molecule-anchored-title",
                &crate::i18n_args!("anchor" => anchor.to_string()),
            ),
            tr("presentation-the-anchor-atom-no-longer-exists-in-the-authoritative-scene"),
        );
    };
    let lookup = ReferenceDataLookup;
    let component_set: BTreeSet<AtomId> = component.iter().copied().collect();
    let atoms = component
        .iter()
        .filter_map(|id| scene.atom(*id))
        .collect::<Vec<_>>();
    let species = atoms.iter().map(|atom| atom.species()).collect::<Vec<_>>();

    let mut warnings = Vec::new();
    let focus_member_ids = focus_members
        .iter()
        .map(|id| id.raw())
        .collect::<BTreeSet<_>>();
    let current_member_ids = component.iter().map(|id| id.get()).collect::<BTreeSet<_>>();
    if focus_member_ids != current_member_ids {
        warnings.push(tr(
            "presentation-the-focus-member-snapshot-differs-from-the-current-derived-component",
        ));
    }

    let input_electron_sum = atoms
        .iter()
        .map(|atom| u128::from(atom.input_electron_count()))
        .sum::<u128>();
    let input_charge_sum = atoms
        .iter()
        .map(|atom| i128::from(atom.input_charge_e()))
        .sum::<i128>();
    let atom_id_list = component
        .iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let bond_ids = scene
        .derived_connectivity()
        .bonds()
        .filter(|bond| {
            component_set.contains(&bond.endpoints().first())
                && component_set.contains(&bond.endpoints().second())
        })
        .map(|bond| bond.id())
        .collect::<Vec<_>>();

    let mut derived_rows = vec![
        InspectorRow::noted(
            InspectorValueStatus::Derived,
            tr("presentation-component-membership"),
            atom_id_list,
            tr("presentation-derived-from-the-connectivity-cache-isolated-atoms-are-one-member"),
        ),
        InspectorRow::new(
            InspectorValueStatus::Derived,
            tr("presentation-derived-internal-bond-count"),
            format_count(
                bond_ids.len(),
                tr("inspector-noun-bond-singular"),
                tr("inspector-noun-bond-plural"),
            ),
        ),
        InspectorRow::new(
            InspectorValueStatus::Derived,
            tr("inspector-row-connectivity-freshness"),
            connectivity_status_text(scene.connectivity_status()),
        ),
    ];

    let formula = match molecular_formula_for_species(species.iter().copied(), &lookup) {
        Ok(formula) => formula,
        Err(error) => {
            warnings.push(tr_args(
                "inspector-molecular-formula-unavailable-warning",
                &crate::i18n_args!("error" => error.to_string()),
            ));
            tr("presentation-unavailable-missing-sourced-element-symbols")
        }
    };
    derived_rows.push(InspectorRow::new(
        InspectorValueStatus::Derived,
        tr("presentation-hill-formula"),
        formula.clone(),
    ));

    match mass_inventory_for_species(species.iter().copied(), &lookup) {
        Ok(inventory) => {
            if let Some(total) = inventory.total_mass_u() {
                derived_rows.push(InspectorRow::new(
                    InspectorValueStatus::Derived,
                    tr("presentation-isotope-mass-total"),
                    format!("{:.9} u", total.value()),
                ));
            } else {
                derived_rows.push(InspectorRow::noted(
                    InspectorValueStatus::Derived,
                    tr("presentation-known-isotope-mass-subtotal"),
                    format!("{:.9} u", inventory.known_mass_u().value()),
                    tr("presentation-partial-subtotal-only-at-least-one-species-mass-is-missing"),
                ));
                derived_rows.push(InspectorRow::new(
                    InspectorValueStatus::Unavailable,
                    tr("presentation-complete-isotope-mass-total"),
                    tr("presentation-unavailable-because-the-mass-inventory-is-incomplete"),
                ));
            }
            for gap in inventory.missing_species() {
                derived_rows.push(InspectorRow::new(
                    InspectorValueStatus::Unavailable,
                    tr("presentation-missing-isotope-mass"),
                    tr_args(
                        "inspector-species-count-value",
                        &crate::i18n_args!(
                            "species" => species_text(gap.species()),
                            "count" => format_count(
                                usize::try_from(gap.atom_count()).unwrap_or(usize::MAX),
                                tr("inspector-noun-atom-singular"),
                                tr("inspector-noun-atom-plural")
                            ),
                        ),
                    ),
                ));
            }
            for gap in inventory.invalid_species() {
                derived_rows.push(InspectorRow::new(
                    InspectorValueStatus::Unavailable,
                    tr("presentation-invalid-isotope-mass-data"),
                    tr_args(
                        "inspector-species-count-value",
                        &crate::i18n_args!(
                            "species" => species_text(gap.species()),
                            "count" => format_count(
                                usize::try_from(gap.atom_count()).unwrap_or(usize::MAX),
                                tr("inspector-noun-atom-singular"),
                                tr("inspector-noun-atom-plural")
                            ),
                        ),
                    ),
                ));
            }
        }
        Err(error) => {
            derived_rows.push(InspectorRow::new(
                InspectorValueStatus::Unavailable,
                tr("presentation-isotope-mass-inventory"),
                tr_args(
                    "inspector-unavailable-with-error",
                    &crate::i18n_args!("error" => error.to_string()),
                ),
            ));
        }
    }

    if connectivity_is_not_current(scene.connectivity_status()) {
        warnings.push(connectivity_status_text(scene.connectivity_status()));
    }

    let authoritative = InspectorSection::new(
        tr("presentation-authoritative-whole-scene-input-relevant-to-this-component"),
        vec![
            InspectorRow::new(
                InspectorValueStatus::Authoritative,
                tr("presentation-scene-total-electron-count"),
                scene.electronic_state().total_electron_count().to_string(),
            ),
            InspectorRow::noted(
                InspectorValueStatus::Authoritative,
                tr("presentation-scene-total-multiplicity"),
                scene.electronic_state().multiplicity().to_string(),
                tr("presentation-the-combined-calculation-has-a-total-state-there-is-no"),
            ),
        ],
    );

    let input = InspectorSection::new(
        tr("presentation-configured-input-bookkeeping"),
        vec![
            InspectorRow::new(
                InspectorValueStatus::InputBookkeeping,
                tr("presentation-sum-of-configured-atom-input-electrons"),
                input_electron_sum.to_string(),
            ),
            InspectorRow::noted(
                InspectorValueStatus::InputBookkeeping,
                tr("presentation-sum-of-input-fragment-charges"),
                format_input_charge_e(input_charge_sum),
                tr(
                    "presentation-exact-configured-input-bookkeeping-not-a-calculated-molecular-charge-distrib",
                ),
            ),
        ],
    );

    let unavailable = InspectorSection::new(
        tr("inspector-section-backend-dependent-unavailable"),
        vec![
            InspectorRow::new(
                InspectorValueStatus::Unavailable,
                tr("presentation-calculated-molecular-energy"),
                tr("inspector-value-unavailable-no-backend-calculation"),
            ),
            InspectorRow::new(
                InspectorValueStatus::Unavailable,
                tr("presentation-calculated-atomic-charge-distribution"),
                tr("presentation-unavailable-population-analysis-requires-a-real-backend"),
            ),
            InspectorRow::new(
                InspectorValueStatus::Unavailable,
                tr("presentation-molecule-specific-electronic-state"),
                tr(
                    "presentation-not-represented-as-authoritative-state-the-calculation-state-is-whole",
                ),
            ),
        ],
    );

    InspectorModel {
        kind: InspectorFocusKind::Molecule,
        title: tr_args(
            "inspector-molecule-component-title",
            &crate::i18n_args!("formula" => formula),
        ),
        subtitle: tr("presentation-a-molecule-here-is-a-derived-connected-component-of-the"),
        empty_state: false,
        sections: vec![
            authoritative,
            input,
            InspectorSection::new(
                tr("presentation-derived-component-and-reference-data-aggregation"),
                derived_rows,
            ),
            unavailable,
        ],
        warnings,
    }
}

fn endpoint_label(scene: &ChemicalScene, atom_id: AtomId) -> String {
    if let Some(atom) = scene.atom(atom_id) {
        if let Some(element) = atom_element(atom) {
            tr_args(
                "inspector-endpoint-label-with-element",
                &crate::i18n_args!(
                    "atom-id" => atom.id().to_string(),
                    "symbol" => element.symbol,
                    "name" => element.name,
                ),
            )
        } else {
            tr_args(
                "inspector-endpoint-label-element-unavailable",
                &crate::i18n_args!("atom-id" => atom.id().to_string()),
            )
        }
    } else {
        tr_args(
            "inspector-endpoint-label-missing-atom",
            &crate::i18n_args!("atom-id" => atom_id.to_string()),
        )
    }
}

fn bond_inspector_model(scene: &ChemicalScene, bond_id: BondId) -> InspectorModel {
    let Some(bond) = scene.derived_connectivity().bond(bond_id) else {
        return missing_inspector_model(
            tr_args(
                "inspector-bond-title",
                &crate::i18n_args!("bond-id" => bond_id.to_string()),
            ),
            tr("presentation-the-focused-derived-bond-is-absent-from-the-current-connectivity"),
        );
    };

    let first = bond.endpoints().first();
    let second = bond.endpoints().second();
    let mut authoritative_rows = Vec::new();
    for endpoint in [first, second] {
        if let Some(atom) = scene.atom(endpoint) {
            authoritative_rows.push(InspectorRow::new(
                InspectorValueStatus::Authoritative,
                tr_args(
                    "inspector-endpoint-position-label",
                    &crate::i18n_args!("endpoint" => endpoint.to_string()),
                ),
                format_xyz(atom.position()),
            ));
            authoritative_rows.push(InspectorRow::new(
                InspectorValueStatus::Authoritative,
                tr_args(
                    "inspector-endpoint-velocity-label",
                    &crate::i18n_args!("endpoint" => endpoint.to_string()),
                ),
                format_velocity(atom.velocity()),
            ));
        } else {
            authoritative_rows.push(InspectorRow::new(
                InspectorValueStatus::Unavailable,
                tr_args(
                    "inspector-endpoint-label",
                    &crate::i18n_args!("endpoint" => endpoint.to_string()),
                ),
                tr("presentation-missing-authoritative-atom"),
            ));
        }
    }

    let length = match scene.bond_length(bond_id) {
        Ok(length) => format!("{:.6} Å", length.value()),
        Err(error) => tr_args(
            "inspector-unavailable-with-error",
            &crate::i18n_args!("error" => error.to_string()),
        ),
    };
    let order_row = match bond.order() {
        Some(order) => InspectorRow::noted(
            InspectorValueStatus::Derived,
            tr("presentation-quantum-bond-order"),
            crate::presentation::ui_common::format_bond_order_value(order),
            tr(
                "presentation-backend-analysis-output-with-hysteresis-not-an-authoritative-integer-bond",
            ),
        ),
        None => InspectorRow::new(
            InspectorValueStatus::Unavailable,
            tr("presentation-quantum-bond-order"),
            tr("presentation-unavailable-in-the-distance-threshold-fallback"),
        ),
    };
    let mode = bond.mode();
    let derived_rows = vec![
        InspectorRow::noted(
            InspectorValueStatus::Derived,
            tr("presentation-derived-bond-cache-id"),
            bond.id().to_string(),
            tr("presentation-stable-while-this-derived-connection-remains-present-not-proof-of"),
        ),
        InspectorRow::new(
            InspectorValueStatus::Derived,
            tr("presentation-canonical-endpoints"),
            tr_args(
                "inspector-canonical-endpoints-value",
                &crate::i18n_args!(
                    "first" => endpoint_label(scene, first),
                    "second" => endpoint_label(scene, second),
                ),
            ),
        ),
        order_row,
        InspectorRow::noted(
            InspectorValueStatus::Derived,
            tr("presentation-analysis-mode"),
            bond_analysis_mode_name(mode),
            bond_analysis_mode_explanation(mode),
        ),
        InspectorRow::new(
            InspectorValueStatus::Derived,
            tr("presentation-analysis-provenance"),
            analysis_provenance_text(bond.provenance()),
        ),
        InspectorRow::new(
            InspectorValueStatus::Derived,
            tr("presentation-analysis-generation"),
            bond.generation().0.to_string(),
        ),
        InspectorRow::new(
            InspectorValueStatus::Derived,
            tr("presentation-source-reported-confidence"),
            analysis_confidence_text(bond.confidence()),
        ),
        InspectorRow::new(
            InspectorValueStatus::Derived,
            tr("presentation-current-geometric-length"),
            length,
        ),
        InspectorRow::new(
            InspectorValueStatus::Derived,
            tr("inspector-row-connectivity-freshness"),
            connectivity_status_text(scene.connectivity_status()),
        ),
    ];

    let input = InspectorSection::new(
        tr("presentation-input-bookkeeping"),
        vec![InspectorRow::noted(
            InspectorValueStatus::Unavailable,
            tr("presentation-bond-specific-electron-pair-allocation"),
            tr("presentation-not-authoritative-input-state"),
            tr(
                "presentation-manual-cleavage-allocations-are-intervention-intent-metadata-only-this-cache",
            ),
        )],
    );

    let unavailable = InspectorSection::new(
        tr("presentation-unavailable-exact-backend-dependent-values"),
        vec![
            InspectorRow::new(
                InspectorValueStatus::Unavailable,
                tr("presentation-exact-chemical-bond-type"),
                tr(
                    "presentation-unavailable-derived-connectivity-is-approximate-and-mode-dependent",
                ),
            ),
            InspectorRow::new(
                InspectorValueStatus::Unavailable,
                tr("presentation-model-bond-energy-decomposition"),
                tr("presentation-unavailable-no-validated-backend-result"),
            ),
            InspectorRow::new(
                InspectorValueStatus::Unavailable,
                tr("presentation-reaction-prediction"),
                tr("presentation-this-bond-record-does-not-predict-formation-or-cleavage-outcomes"),
            ),
        ],
    );

    let mut warnings = vec![tr(
        "presentation-this-is-a-derived-approximate-bond-cache-record-not-authoritative",
    )];
    if connectivity_is_not_current(scene.connectivity_status()) {
        warnings.push(connectivity_status_text(scene.connectivity_status()));
    }
    if mode == BondAnalysisMode::DistanceFallback {
        warnings.push(
            tr("presentation-distance-fallback-is-especially-approximate-and-supplies-no-quantum-bond")
                .to_owned(),
        );
    }

    InspectorModel {
        kind: InspectorFocusKind::Bond,
        title: tr_args(
            "inspector-derived-bond-title",
            &crate::i18n_args!("bond-id" => bond.id().to_string()),
        ),
        subtitle: tr(
            "presentation-all-bonding-information-here-is-analysis-output-endpoint-positions-and",
        ),
        empty_state: false,
        sections: vec![
            InspectorSection::new(
                tr("presentation-authoritative-endpoint-input"),
                authoritative_rows,
            ),
            input,
            InspectorSection::new(tr("presentation-derived-bond-analysis-cache"), derived_rows),
            unavailable,
        ],
        warnings,
    }
}

fn diagrams_display_section() -> InspectorSection {
    InspectorSection::new(
        tr("presentation-diagrams-and-display-availability"),
        vec![
            InspectorRow::noted(
                InspectorValueStatus::Unavailable,
                tr("presentation-orbital-diagram"),
                tr("inspector-value-unimplemented-unavailable"),
                tr(
                    "presentation-no-validated-orbital-coefficients-energies-or-occupation-analysis-are-availa",
                ),
            ),
            InspectorRow::noted(
                InspectorValueStatus::Unavailable,
                tr("presentation-charge-or-population-map"),
                tr("inspector-value-unimplemented-unavailable"),
                tr(
                    "presentation-backend-validated-atomic-populations-are-unavailable-configured-input-charge",
                ),
            ),
            InspectorRow::noted(
                InspectorValueStatus::Unavailable,
                tr("presentation-energy-level-or-reaction-diagram"),
                tr("inspector-value-unimplemented-unavailable"),
                tr("presentation-no-validated-energy-surface-reaction-path-or-diagram-data-exists"),
            ),
            InspectorRow::noted(
                InspectorValueStatus::InputBookkeeping,
                tr("presentation-element-identity-display-cue"),
                tr("presentation-element-colors-and-optional-atom-symbol-labels"),
                tr(
                    "presentation-presentation-only-identification-of-the-configured-nuclear-element-the-cue",
                ),
            ),
            InspectorRow::noted(
                InspectorValueStatus::Derived,
                tr("presentation-connectivity-cylinders"),
                tr("presentation-derived-cache-display-when-current"),
                tr(
                    "presentation-approximate-analysis-geometry-only-never-authoritative-bonds-or-a-bond",
                ),
            ),
        ],
    )
}

/// Build the UI-independent inspector model for the current focus.
///
/// The interaction layer uses raw-ID adapter types. Invalid zero IDs or IDs
/// absent from the scene are reported as unavailable rather than panicking.
/// `connectivity_current_for_active_mode` is integration-owned truth: it must
/// already account for structure revision, calculation generation, active
/// analysis mode, and any threshold/settings equality that this presentation
/// model cannot infer from [`ChemicalScene`] alone. When it is false,
/// molecule/bond details and atom incident-connectivity details are withheld
/// instead of being displayed as if they were current analysis.
pub fn build_inspector_model(
    scene: &ChemicalScene,
    focus: &Focus,
    connectivity_current_for_active_mode: bool,
) -> InspectorModel {
    let mut model = match focus {
        Focus::Empty => empty_inspector_model(scene, connectivity_current_for_active_mode),
        Focus::Atom(interaction_id) => {
            let Some(atom_id) = to_domain_atom_id(*interaction_id) else {
                return missing_inspector_model(
                    tr_args(
                        "inspector-atom-focus-title",
                        &crate::i18n_args!("atom-id" => interaction_id.to_string()),
                    ),
                    tr("presentation-the-focused-atom-id-is-not-a-valid-nonzero-domain"),
                );
            };
            scene.atom(atom_id).map_or_else(
                || {
                    missing_inspector_model(
                        tr_args(
                            "inspector-atom-focus-title",
                            &crate::i18n_args!("atom-id" => atom_id.to_string()),
                        ),
                        tr("presentation-the-focused-atom-no-longer-exists-in-the-authoritative-scene"),
                    )
                },
                |atom| atom_inspector_model(scene, atom, connectivity_current_for_active_mode),
            )
        }
        Focus::Molecule { anchor, members } => {
            let Some(anchor) = to_domain_atom_id(*anchor) else {
                return missing_inspector_model(
                    tr("presentation-molecule-component"),
                    tr("presentation-the-focused-molecule-anchor-id-is-not-a-valid-nonzero"),
                );
            };
            if connectivity_current_for_active_mode {
                molecule_inspector_model(scene, anchor, members)
            } else {
                connectivity_unavailable_inspector_model(
                    scene,
                    tr_args(
                        "inspector-molecule-component-anchored-title",
                        &crate::i18n_args!("anchor" => anchor.to_string()),
                    ),
                    tr("presentation-molecule-component-2"),
                )
            }
        }
        Focus::Bond(interaction_id) => {
            let Some(bond_id) = to_domain_bond_id(*interaction_id) else {
                return missing_inspector_model(
                    tr_args(
                        "inspector-bond-focus-title",
                        &crate::i18n_args!("bond-id" => interaction_id.to_string()),
                    ),
                    tr("presentation-the-focused-bond-id-is-not-a-valid-nonzero-domain"),
                );
            };
            if connectivity_current_for_active_mode {
                bond_inspector_model(scene, bond_id)
            } else {
                connectivity_unavailable_inspector_model(
                    scene,
                    tr_args(
                        "inspector-derived-bond-focus-title",
                        &crate::i18n_args!("bond-id" => bond_id.to_string()),
                    ),
                    tr("presentation-derived-bond"),
                )
            }
        }
    };
    model.sections.push(diagrams_display_section());
    model
}

/// Render an inspector model inside an egui panel/window.
///
/// The renderer does not query chemistry state directly; all scientific labels
/// were fixed when the model was built. Diagrams are explicitly unavailable
/// rather than replaced by decorative pseudo-science.
pub fn show_inspector_panel(ui: &mut egui::Ui, model: &InspectorModel) {
    ui.heading(&model.title);
    ui.label(&model.subtitle);

    if model.empty_state {
        ui.group(|ui| {
            ui.label(tr(
                "presentation-empty-inspector-state-no-atom-molecule-component-or-derived-bond",
            ));
        });
    }

    for warning in &model.warnings {
        ui.colored_label(
            Color32::LIGHT_RED,
            tr_args(
                "presentation-warning-with-message",
                &crate::i18n_args!("warning" => warning.clone()),
            ),
        );
    }

    ui.separator();
    for (index, section) in model.sections.iter().enumerate() {
        // `egui::CollapsingHeader` intentionally lays its title out in Extend
        // mode. In a narrow resizable panel that makes every long localized
        // section title an additional minimum container width. Use the lower-
        // level collapsing state so the same controls remain available, but
        // truncate the title to the actually available width instead. Truncated
        // labels still expose their full text in egui's hover tooltip.
        let header_id = ui.make_persistent_id(("inspector_section", index));
        let mut title_clicked = false;
        let mut header_response = egui::collapsing_header::CollapsingState::load_with_default_open(
            ui.ctx(),
            header_id,
            true,
        )
        .show_header(ui, |ui| {
            let response = ui.add(
                egui::Label::new(
                    egui::RichText::new(section.title.as_str()).text_style(egui::TextStyle::Button),
                )
                .truncate()
                .sense(egui::Sense::click()),
            );
            title_clicked = response.clicked();
        });
        if title_clicked {
            header_response.toggle();
        }
        header_response.body(|ui| {
            if section.rows.is_empty() {
                if let Some(explanation) = &section.empty_explanation {
                    ui.small(explanation);
                } else {
                    ui.small(tr("presentation-no-rows-in-this-authority-category"));
                }
            } else {
                // Keep intrinsic and user-resized table width local to the
                // table. Without this horizontal scroll viewport, overflow
                // contributes to the parent panel/window content rect; egui
                // stores that inflated rect as the panel size, so a smaller
                // resize snaps back on the next frame.
                egui::ScrollArea::horizontal()
                    .id_salt(("inspector_rows_horizontal_scroll", index))
                    .auto_shrink([false, true])
                    // The surrounding side panel already has a usable
                    // minimum width. Do not let egui's nested-scroll-area
                    // fallback width become an additional container minimum;
                    // the table's own column minimums remain intact and are
                    // reached by horizontal scrolling.
                    .min_scrolled_width(0.0)
                    .show(ui, |ui| {
                        TableBuilder::new(ui)
                            .id_salt(("inspector_rows", index))
                            .striped(false)
                            .resizable(true)
                            .vscroll(false)
                            .auto_shrink([false, true])
                            .column(Column::initial(58.0).at_least(36.0).clip(true))
                            .column(Column::initial(128.0).at_least(64.0))
                            .column(Column::initial(132.0).at_least(64.0))
                            .column(Column::remainder().at_least(80.0))
                            .header(20.0, |mut header| {
                                header.col(|ui| {
                                    ui.weak(tr("presentation-status"));
                                });
                                header.col(|ui| {
                                    ui.weak(tr("presentation-property"));
                                });
                                header.col(|ui| {
                                    ui.weak(tr("presentation-value"));
                                });
                                header.col(|ui| {
                                    ui.weak(tr("presentation-note-units-provenance"));
                                });
                            })
                            .body(|mut body| {
                                for row in &section.rows {
                                    body.row(52.0, |mut table_row| {
                                        table_row.col(|ui| {
                                            ui.weak(row.status.label());
                                        });
                                        table_row.col(|ui| {
                                            ui.label(&row.label);
                                        });
                                        table_row.col(|ui| {
                                            ui.label(&row.value);
                                        });
                                        table_row.col(|ui| {
                                            if let Some(note) = &row.note {
                                                ui.small(note);
                                            }
                                        });
                                    });
                                }
                            });
                    });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{
        AtomSpec, CommandEffect, DomainCommand, MultiplicitySelection, NuclearSpecies, Position,
        Velocity,
    };

    fn add_carbon(scene: &mut ChemicalScene) -> AtomId {
        let species = NuclearSpecies::new(6, 6).expect("valid carbon-12 species");
        let spec = AtomSpec::neutral(species, Position::origin(), Velocity::zero());
        let outcome = scene
            .apply_command(DomainCommand::add_atom(
                spec,
                MultiplicitySelection::AutomaticLowestValid,
            ))
            .expect("adding carbon is valid");
        match outcome.effect() {
            CommandEffect::AtomAdded { atom_id } => *atom_id,
            other => panic!("unexpected command effect: {other:?}"),
        }
    }

    fn resize_probe_model() -> InspectorModel {
        InspectorModel {
            kind: InspectorFocusKind::Atom,
            title: "Inspector resize probe".to_owned(),
            subtitle: "fixed-width table content for resize regression tests".to_owned(),
            empty_state: false,
            sections: vec![InspectorSection::new(
                "Resize probe section",
                vec![InspectorRow::new(
                    InspectorValueStatus::Authoritative,
                    "position",
                    "(1.000000, 2.000000, 3.000000) Å",
                )],
            )],
            warnings: Vec::new(),
        }
    }

    fn resize_probe_input(events: Vec<egui::Event>) -> egui::RawInput {
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1024.0, 768.0),
            )),
            focused: true,
            events,
            ..Default::default()
        }
    }

    fn run_resize_probe_frame(
        ctx: &egui::Context,
        events: Vec<egui::Event>,
        render: fn(&egui::Context) -> egui::Rect,
    ) -> egui::Rect {
        let mut rect = egui::Rect::NOTHING;
        let _ = ctx.run(resize_probe_input(events), |ctx| {
            rect = render(ctx);
        });
        rect
    }

    fn pointer_button(pos: egui::Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::default(),
        }
    }

    fn render_side_panel_probe(ctx: &egui::Context) -> egui::Rect {
        let model = resize_probe_model();
        egui::SidePanel::right("inspector_resize_probe_panel")
            .resizable(true)
            .default_width(300.0)
            .show(ctx, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                egui::ScrollArea::vertical()
                    .id_salt("inspector_resize_probe_panel_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| show_inspector_panel(ui, &model));
            })
            .response
            .rect
    }

    fn render_floating_window_probe(ctx: &egui::Context) -> egui::Rect {
        let model = resize_probe_model();
        let mut open = true;
        // Match the shell's floating inspector title. Window titles do not
        // wrap, so using a longer probe-only title here would test egui's
        // title-bar minimum instead of inspector content sizing.
        egui::Window::new("Inspector")
            .resizable(true)
            .default_width(300.0)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                ui.heading("Inspector");
                ui.small("rows explicitly labeled by authority");
                ui.separator();
                egui::ScrollArea::vertical()
                    .id_salt("inspector_resize_probe_window_scroll")
                    .auto_shrink([false, false])
                    .max_height(700.0)
                    .show(ui, |ui| show_inspector_panel(ui, &model));
            })
            .expect("probe window is open")
            .response
            .rect
    }

    #[test]
    fn empty_inspector_is_explicit_and_contains_scene_overview() {
        let scene = ChemicalScene::new();
        let model = build_inspector_model(&scene, &Focus::Empty, true);
        assert_eq!(model.kind, InspectorFocusKind::Empty);
        assert!(model.empty_state);
        assert_eq!(model.title, "Nothing selected");
        assert!(
            model
                .section_rows("Scene overview")
                .any(|row| row.label == "atom count" && row.value == "0 atoms")
        );
    }

    #[test]
    fn atom_rows_do_not_mislabel_input_charge_as_calculated_population() {
        let mut scene = ChemicalScene::new();
        let atom_id = add_carbon(&mut scene);
        let focus = Focus::Atom(InteractionAtomId::new(atom_id.get()));
        let model = build_inspector_model(&scene, &focus, true);
        assert_eq!(model.kind, InspectorFocusKind::Atom);

        let input_rows = model
            .section_rows("Input bookkeeping and reference data")
            .collect::<Vec<_>>();
        assert!(input_rows.iter().any(|row| {
            row.status == InspectorValueStatus::InputBookkeeping
                && row.label.contains("input fragment charge")
                && row.value == "0 e"
        }));
        assert!(
            input_rows
                .iter()
                .all(|row| !row.value.contains("calculated partial"))
        );

        let unavailable_rows = model
            .section_rows("Backend-dependent unavailable values")
            .collect::<Vec<_>>();
        assert!(unavailable_rows.iter().any(|row| {
            row.status == InspectorValueStatus::Unavailable
                && row.label.contains("calculated atomic population")
        }));
    }

    #[test]
    fn molecule_is_marked_derived_not_authoritative() {
        let mut scene = ChemicalScene::new();
        let atom_id = add_carbon(&mut scene);
        let interaction_atom = InteractionAtomId::new(atom_id.get());
        let focus = Focus::Molecule {
            anchor: interaction_atom,
            members: BTreeSet::from([interaction_atom]),
        };
        let model = build_inspector_model(&scene, &focus, true);
        assert_eq!(model.kind, InspectorFocusKind::Molecule);
        assert!(model.subtitle.contains("derived connected component"));
        assert!(
            model
                .section_rows("Derived component and reference-data aggregation")
                .any(|row| row.label == "Hill formula" && row.value == "C")
        );
    }

    #[test]
    fn diagrams_section_is_explicitly_unavailable_without_substitute_data() {
        let scene = ChemicalScene::new();
        let model = build_inspector_model(&scene, &Focus::Empty, true);
        let rows = model
            .section_rows("Diagrams and display availability")
            .collect::<Vec<_>>();

        for required_label in [
            "orbital diagram",
            "charge or population map",
            "energy-level or reaction diagram",
        ] {
            assert!(rows.iter().any(|row| {
                row.label == required_label
                    && row.status == InspectorValueStatus::Unavailable
                    && row.value.contains("unavailable")
            }));
        }
        assert!(rows.iter().any(|row| {
            row.label == "element identity display cue"
                && row.status == InspectorValueStatus::InputBookkeeping
                && row
                    .note
                    .as_deref()
                    .is_some_and(|note| note.contains("does not encode calculated charge"))
        }));
    }

    #[test]
    fn noncurrent_connectivity_withholds_derived_molecule_details() {
        let mut scene = ChemicalScene::new();
        let atom_id = add_carbon(&mut scene);
        let interaction_atom = InteractionAtomId::new(atom_id.get());
        let focus = Focus::Molecule {
            anchor: interaction_atom,
            members: BTreeSet::from([interaction_atom]),
        };

        let model = build_inspector_model(&scene, &focus, false);

        assert_eq!(model.kind, InspectorFocusKind::Unavailable);
        assert!(
            model
                .section_rows("Derived component and reference-data aggregation")
                .next()
                .is_none(),
            "stale/mismatched component details must not be rendered as current analysis"
        );
        assert!(
            model
                .warnings
                .iter()
                .any(|warning| { warning.contains("withheld") || warning.contains("unavailable") })
        );
    }

    #[test]
    fn missing_focus_is_explicit() {
        let scene = ChemicalScene::new();
        let focus = Focus::Atom(InteractionAtomId::new(99));
        let model = build_inspector_model(&scene, &focus, true);
        assert_eq!(model.kind, InspectorFocusKind::Missing);
        assert!(model.subtitle.contains("no longer exists"));
    }

    #[test]
    fn shrinking_side_panel_width_persists_after_pointer_release() {
        let ctx = egui::Context::default();
        // The first frame seeds egui's persisted panel state. The second frame
        // is the stable pre-drag rectangle used to find the resize edge.
        let _ = run_resize_probe_frame(&ctx, Vec::new(), render_side_panel_probe);
        let initial = run_resize_probe_frame(&ctx, Vec::new(), render_side_panel_probe);
        assert!(
            initial.width() <= 302.0,
            "inspector table overflow must not inflate the default 300 pt panel: {initial:?}"
        );

        let edge = egui::pos2(initial.left(), 100.0);
        // Drag all the way to egui's built-in side-panel minimum. This also
        // guards against nested content adding even a few points of extra
        // minimum width of its own.
        let drag_distance = initial.width() - 96.0;
        let halfway = egui::pos2(edge.x + drag_distance * 0.5, edge.y);
        let target_pointer = egui::pos2(edge.x + drag_distance, edge.y);
        let target_width = 96.0;
        assert!(
            drag_distance > 0.0,
            "test drag must shrink the initial panel width"
        );

        let _ = run_resize_probe_frame(
            &ctx,
            vec![egui::Event::PointerMoved(edge)],
            render_side_panel_probe,
        );
        let _ = run_resize_probe_frame(
            &ctx,
            vec![egui::Event::PointerMoved(edge), pointer_button(edge, true)],
            render_side_panel_probe,
        );
        let _ = run_resize_probe_frame(
            &ctx,
            vec![egui::Event::PointerMoved(halfway)],
            render_side_panel_probe,
        );
        let _ = run_resize_probe_frame(
            &ctx,
            vec![egui::Event::PointerMoved(target_pointer)],
            render_side_panel_probe,
        );
        let _ = run_resize_probe_frame(
            &ctx,
            vec![
                egui::Event::PointerMoved(target_pointer),
                pointer_button(target_pointer, false),
            ],
            render_side_panel_probe,
        );

        let settled = run_resize_probe_frame(&ctx, Vec::new(), render_side_panel_probe);
        assert!(
            (settled.width() - target_width).abs() <= 2.0,
            "shrunk panel width must persist after release; target {target_width}, settled {settled:?}"
        );
    }

    #[test]
    fn shrinking_floating_window_size_persists_after_pointer_release() {
        let ctx = egui::Context::default();
        let _ = run_resize_probe_frame(&ctx, Vec::new(), render_floating_window_probe);
        let initial = run_resize_probe_frame(&ctx, Vec::new(), render_floating_window_probe);
        assert!(
            initial.width() <= 330.0,
            "inspector table overflow must not inflate the default 300 pt window content: {initial:?}"
        );

        let corner = initial.right_bottom();
        let halfway = egui::pos2(corner.x - 50.0, corner.y - 80.0);
        let target_pointer = egui::pos2(corner.x - 100.0, corner.y - 160.0);
        let target_width = initial.width() - 100.0;
        let target_height = initial.height() - 160.0;

        let _ = run_resize_probe_frame(
            &ctx,
            vec![egui::Event::PointerMoved(corner)],
            render_floating_window_probe,
        );
        let _ = run_resize_probe_frame(
            &ctx,
            vec![
                egui::Event::PointerMoved(corner),
                pointer_button(corner, true),
            ],
            render_floating_window_probe,
        );
        let _ = run_resize_probe_frame(
            &ctx,
            vec![egui::Event::PointerMoved(halfway)],
            render_floating_window_probe,
        );
        let _ = run_resize_probe_frame(
            &ctx,
            vec![egui::Event::PointerMoved(target_pointer)],
            render_floating_window_probe,
        );
        let _ = run_resize_probe_frame(
            &ctx,
            vec![
                egui::Event::PointerMoved(target_pointer),
                pointer_button(target_pointer, false),
            ],
            render_floating_window_probe,
        );

        let settled = run_resize_probe_frame(&ctx, Vec::new(), render_floating_window_probe);
        assert!(
            (settled.width() - target_width).abs() <= 2.0,
            "shrunk window width must persist after release; target {target_width}, settled {settled:?}"
        );
        assert!(
            (settled.height() - target_height).abs() <= 2.0,
            "shrunk window height must persist after release; target {target_height}, settled {settled:?}"
        );
    }

    #[test]
    fn domain_conversion_rejects_zero() {
        assert!(to_domain_atom_id(InteractionAtomId::new(0)).is_none());
        assert!(to_domain_bond_id(InteractionBondId::new(0)).is_none());
    }
}
