//! Unit tests for generated scientific data and its public API.

use std::collections::HashSet;

use super::*;

fn assert_close(actual: f64, expected: f64, tolerance: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: expected {expected}, got {actual}, tolerance {tolerance}"
    );
}

#[test]
fn element_table_has_118_elements_in_atomic_number_order() {
    assert_eq!(ELEMENT_COUNT, 118);
    assert_eq!(elements().len(), 118);
    assert_eq!(elements()[0].symbol, "H");
    assert_eq!(elements()[117].symbol, "Og");

    let mut symbols = HashSet::new();
    let mut names = HashSet::new();
    for (index, element) in elements().iter().enumerate() {
        assert_eq!(usize::from(element.atomic_number), index + 1);
        assert!(!element.symbol.is_empty());
        assert!(!element.name.is_empty());
        assert!(symbols.insert(element.symbol), "duplicate symbol");
        assert!(names.insert(element.name), "duplicate name");
        if let Some(weight) = element.standard_atomic_weight {
            assert!(weight.abridged_value_dimensionless.is_finite());
            assert!(weight.abridged_value_dimensionless > 0.0);
            if let Some(uncertainty) = weight.uncertainty_dimensionless {
                assert!(uncertainty.is_finite());
                assert!(uncertainty >= 0.0);
            }
            if let Some([low, high]) = weight.conventional_interval_dimensionless {
                assert!(low.is_finite() && high.is_finite());
                assert!(low <= high);
            }
        }
        if let Some(radius) = element.covalent_radius {
            assert!(radius.radius_angstrom.is_finite());
            assert!(radius.radius_angstrom > 0.0);
            assert!(radius.uncertainty_angstrom.is_finite());
            assert!(radius.uncertainty_angstrom >= 0.0);
        }
    }
}

#[test]
fn lookup_by_atomic_number_and_symbol() {
    assert_eq!(element_by_number(1).unwrap().symbol, "H");
    assert_eq!(element_by_number(8).unwrap().name, "oxygen");
    assert_eq!(element_by_number(118).unwrap().symbol, "Og");
    assert!(element_by_number(0).is_none());
    assert!(element_by_number(119).is_none());

    assert_eq!(element_by_symbol("C").unwrap().atomic_number, 6);
    assert_eq!(element_by_symbol(" o ").unwrap().atomic_number, 8);
    assert_eq!(element_by_symbol("fE").unwrap().atomic_number, 26);
    assert!(element_by_symbol("").is_none());
    assert!(element_by_symbol("Xx").is_none());
}

#[test]
fn periodic_table_layout_positions_are_unique_and_valid() {
    let layout = periodic_table_layout();
    assert_eq!(layout.id, "split-f-block-18-column-v1");
    assert_eq!(layout.rows, 9);
    assert_eq!(layout.columns, 18);

    let mut occupied = HashSet::new();
    for element in elements() {
        let position = element.position;
        assert!((1..=7).contains(&position.period));
        assert!((1..=layout.rows).contains(&position.display_row));
        assert!((1..=layout.columns).contains(&position.display_column));
        if let Some(group) = position.group {
            assert!((1..=18).contains(&group));
        }
        assert!(
            occupied.insert((position.display_row, position.display_column)),
            "duplicate display cell for {}",
            element.symbol
        );
    }
    assert_eq!(occupied.len(), 118);

    assert_eq!(element_by_symbol("H").unwrap().position.display_row, 1);
    assert_eq!(element_by_symbol("H").unwrap().position.display_column, 1);
    assert_eq!(element_by_symbol("He").unwrap().position.display_column, 18);
    assert_eq!(element_by_symbol("O").unwrap().position.group, Some(16));
    assert_eq!(element_by_symbol("Fe").unwrap().position.group, Some(8));
    assert_eq!(element_by_symbol("La").unwrap().position.group, Some(3));
    assert_eq!(element_by_symbol("Ce").unwrap().position.group, None);
    assert_eq!(element_by_symbol("U").unwrap().position.group, None);
    assert_eq!(element_by_symbol("Og").unwrap().position.group, Some(18));

    assert_eq!(element_at_layout_position(2, 16).unwrap().symbol, "O");
    assert_eq!(element_at_layout_position(8, 3).unwrap().symbol, "La");
    assert_eq!(element_at_layout_position(8, 4).unwrap().symbol, "Ce");
    assert_eq!(element_at_layout_position(9, 3).unwrap().symbol, "Ac");
    assert!(element_at_layout_position(6, 3).is_none());
    assert!(element_at_layout_position(7, 3).is_none());
    assert_eq!(layout_placeholder_at(6, 3).unwrap().label, "La-Lu");
    assert_eq!(layout_placeholder_at(7, 3).unwrap().label, "Ac-Lr");
}

#[test]
fn isotope_table_is_sorted_and_arithmetic_is_consistent() {
    assert_eq!(ISOTOPE_COUNT, 2_939);
    assert_eq!(isotopes().len(), ISOTOPE_COUNT);

    for pair in isotopes().windows(2) {
        let left = pair[0];
        let right = pair[1];
        assert!(
            (left.atomic_number, left.mass_number) < (right.atomic_number, right.mass_number),
            "isotopes are not strictly sorted at Z={}, A={}",
            right.atomic_number,
            right.mass_number
        );
    }

    for isotope in isotopes() {
        assert!(is_valid_atomic_number(isotope.atomic_number));
        assert!(isotope.mass_number >= u16::from(isotope.atomic_number));
        assert_eq!(
            isotope.neutron_count,
            isotope.mass_number - u16::from(isotope.atomic_number),
            "A=Z+N failed for Z={}, A={}",
            isotope.atomic_number,
            isotope.mass_number
        );
        assert!(isotope.atomic_mass.mass_u.is_finite());
        assert!(isotope.atomic_mass.mass_u > 0.0);
        if let Some(uncertainty) = isotope.atomic_mass.uncertainty_u {
            assert!(uncertainty.is_finite());
            assert!(uncertainty >= 0.0);
        }
        if let Some(abundance) = isotope.natural_abundance {
            assert_eq!(
                isotope.atomic_mass.determination,
                MassDetermination::Evaluated,
                "naturally abundant isotope Z={}, A={} uses a non-experimental mass",
                isotope.atomic_number,
                isotope.mass_number
            );
            assert!(abundance.atom_fraction.is_finite());
            assert!(abundance.atom_fraction > 0.0);
            assert!(abundance.atom_fraction <= 1.0);
            if let Some(uncertainty) = abundance.uncertainty_atom_fraction {
                assert!(uncertainty.is_finite());
                assert!(uncertainty >= 0.0);
            }
        }

        let round_tripped = validate_neutron_count(isotope.atomic_number, isotope.neutron_count)
            .expect("every generated isotope should validate from its neutron count");
        assert_eq!(round_tripped.mass_number, isotope.mass_number);
        assert_eq!(
            neutron_count_from_mass_number(isotope.atomic_number, isotope.mass_number),
            Some(isotope.neutron_count)
        );
    }
}

#[test]
fn natural_abundance_coverage_and_normalization_are_exactly_as_generated() {
    let natural_isotope_count = isotopes()
        .iter()
        .filter(|isotope| isotope.natural_abundance.is_some())
        .count();
    assert_eq!(natural_isotope_count, 289);
    assert_eq!(natural_isotope_count, NATURAL_REPRESENTED_ISOTOPE_COUNT);

    let mut elements_with_natural_composition = 0;
    let mut standard_weight_count = 0;
    for element in elements() {
        if element.standard_atomic_weight.is_some() {
            standard_weight_count += 1;
        }
        let natural: Vec<_> = natural_isotopes_for_element(element.atomic_number).collect();
        if element.quick_add.is_available() {
            elements_with_natural_composition += 1;
            assert!(
                !natural.is_empty(),
                "{} lacks natural isotopes",
                element.symbol
            );
            let sum: f64 = natural
                .iter()
                .map(|isotope| isotope.natural_abundance.unwrap().atom_fraction)
                .sum();
            assert_close(sum, 1.0, 1e-12, "normalized natural abundance sum");
        } else {
            assert!(
                natural.is_empty(),
                "{} unexpectedly has natural isotopes",
                element.symbol
            );
        }
    }
    assert_eq!(elements_with_natural_composition, 84);
    assert_eq!(
        elements_with_natural_composition,
        NATURAL_COMPOSITION_ELEMENT_COUNT
    );
    assert_eq!(standard_weight_count, 84);
}

#[test]
fn natural_defaults_are_most_abundant_and_unavailable_reasons_are_explicit() {
    assert_eq!(
        quick_add_default_isotope_by_number(2).unwrap().mass_number,
        4
    );
    assert_eq!(
        quick_add_default_isotope_by_number(19).unwrap().mass_number,
        39
    );
    assert_eq!(
        quick_add_default_isotope_by_number(26).unwrap().mass_number,
        56
    );
    assert_eq!(
        quick_add_default_isotope_by_number(82).unwrap().mass_number,
        208
    );
    assert_eq!(
        quick_add_default_isotope_by_number(90).unwrap().mass_number,
        232
    );
    assert_eq!(
        quick_add_default_isotope_by_number(92).unwrap().mass_number,
        238
    );

    for element in elements() {
        match element.quick_add {
            QuickAddAvailability::Available {
                default_mass_number,
            } => {
                let default = isotope_by_mass_number(element.atomic_number, default_mass_number)
                    .expect("quick-add default must exist");
                assert!(default.natural_abundance.is_some());
                assert_eq!(
                    most_abundant_natural_isotope(element.atomic_number)
                        .unwrap()
                        .mass_number,
                    default_mass_number,
                    "quick-add default is not the most abundant natural isotope for {}",
                    element.symbol
                );
                let quick_add = quick_add_default_isotope_by_number(element.atomic_number)
                    .expect("available quick-add entry must resolve");
                assert_eq!(quick_add.mass_number, default_mass_number);
            }
            QuickAddAvailability::Unavailable { reason } => {
                assert!(!reason.is_empty());
                assert!(
                    reason.contains("no defensible representative natural isotopic composition")
                );
                assert!(most_abundant_natural_isotope(element.atomic_number).is_none());
                let error = quick_add_default_isotope_by_number(element.atomic_number)
                    .expect_err("unavailable quick-add entry must not resolve");
                match error {
                    QuickAddError::Unavailable {
                        atomic_number,
                        symbol,
                        reason: error_reason,
                    } => {
                        assert_eq!(atomic_number, element.atomic_number);
                        assert_eq!(symbol, element.symbol);
                        assert_eq!(error_reason, reason);
                    }
                    other => panic!(
                        "unexpected quick-add error for {}: {other:?}",
                        element.symbol
                    ),
                }
            }
        }
    }
}

#[test]
fn hydrogen_spot_checks() {
    let hydrogen = element_by_symbol("H").unwrap();
    assert_eq!(hydrogen.position.period, 1);
    assert_eq!(hydrogen.position.group, Some(1));
    assert_close(
        hydrogen
            .standard_atomic_weight
            .unwrap()
            .abridged_value_dimensionless,
        1.0080,
        1e-12,
        "hydrogen standard atomic weight",
    );
    assert_close(
        hydrogen.covalent_radius.unwrap().radius_angstrom,
        0.31,
        1e-12,
        "hydrogen covalent radius",
    );

    let h1 = isotope_by_mass_number(1, 1).unwrap();
    assert_eq!(h1.neutron_count, 0);
    assert_close(h1.atomic_mass.mass_u, 1.0078250319, 1e-12, "H-1 mass");
    assert_close(
        h1.natural_abundance.unwrap().atom_fraction,
        0.999855,
        1e-12,
        "H-1 abundance",
    );
    assert_eq!(
        quick_add_default_isotope_by_number(1).unwrap().mass_number,
        1
    );

    let h2 = isotope_by_mass_number(1, 2).unwrap();
    assert_eq!(h2.neutron_count, 1);
    assert_close(h2.atomic_mass.mass_u, 2.01410177784, 1e-12, "H-2 mass");
    assert_close(
        h2.natural_abundance.unwrap().atom_fraction,
        0.000145,
        1e-12,
        "H-2 abundance",
    );

    let h3 = isotope_by_mass_number(1, 3).unwrap();
    assert_eq!(h3.neutron_count, 2);
    assert!(h3.natural_abundance.is_none());
}

#[test]
fn carbon_spot_checks() {
    let carbon = element_by_symbol("C").unwrap();
    assert_eq!(carbon.position.period, 2);
    assert_eq!(carbon.position.group, Some(14));
    assert_close(
        carbon
            .standard_atomic_weight
            .unwrap()
            .abridged_value_dimensionless,
        12.011,
        1e-12,
        "carbon standard atomic weight",
    );
    assert_eq!(
        carbon
            .standard_atomic_weight
            .unwrap()
            .conventional_interval_dimensionless,
        Some([12.0096, 12.0116])
    );
    assert_close(
        carbon.covalent_radius.unwrap().radius_angstrom,
        0.76,
        1e-12,
        "carbon covalent radius",
    );
    assert!(
        carbon
            .covalent_radius
            .unwrap()
            .selection_note
            .unwrap()
            .contains("sp3")
    );

    let c12 = isotope_by_mass_number(6, 12).unwrap();
    assert_eq!(c12.neutron_count, 6);
    assert_close(c12.atomic_mass.mass_u, 12.0, 0.0, "C-12 mass");
    assert_close(
        c12.natural_abundance.unwrap().atom_fraction,
        0.9894,
        1e-12,
        "C-12 abundance",
    );
    assert_eq!(
        quick_add_default_isotope_by_number(6).unwrap().mass_number,
        12
    );

    let c13 = isotope_by_mass_number(6, 13).unwrap();
    assert_eq!(c13.neutron_count, 7);
    assert_close(
        c13.natural_abundance.unwrap().atom_fraction,
        0.0106,
        1e-12,
        "C-13 abundance",
    );
    assert!(
        isotope_by_mass_number(6, 14)
            .unwrap()
            .natural_abundance
            .is_none()
    );
}

#[test]
fn nitrogen_spot_checks() {
    let nitrogen = element_by_symbol("N").unwrap();
    assert_eq!(nitrogen.position.period, 2);
    assert_eq!(nitrogen.position.group, Some(15));
    assert_close(
        nitrogen
            .standard_atomic_weight
            .unwrap()
            .abridged_value_dimensionless,
        14.007,
        1e-12,
        "nitrogen standard atomic weight",
    );
    assert_close(
        nitrogen.covalent_radius.unwrap().radius_angstrom,
        0.71,
        1e-12,
        "nitrogen covalent radius",
    );

    let n14 = isotope_by_mass_number(7, 14).unwrap();
    assert_eq!(n14.neutron_count, 7);
    assert_close(n14.atomic_mass.mass_u, 14.00307400425, 1e-12, "N-14 mass");
    assert_close(
        n14.natural_abundance.unwrap().atom_fraction,
        0.996337,
        1e-12,
        "N-14 abundance",
    );
    assert_eq!(
        quick_add_default_isotope_by_number(7).unwrap().mass_number,
        14
    );

    let n15 = isotope_by_mass_number(7, 15).unwrap();
    assert_eq!(n15.neutron_count, 8);
    assert_close(n15.atomic_mass.mass_u, 15.0001088983, 1e-12, "N-15 mass");
    assert_close(
        n15.natural_abundance.unwrap().atom_fraction,
        0.003663,
        1e-12,
        "N-15 abundance",
    );
}

#[test]
fn oxygen_spot_checks() {
    let oxygen = element_by_symbol("O").unwrap();
    assert_eq!(oxygen.position.period, 2);
    assert_eq!(oxygen.position.group, Some(16));
    assert_close(
        oxygen
            .standard_atomic_weight
            .unwrap()
            .abridged_value_dimensionless,
        15.999,
        1e-12,
        "oxygen standard atomic weight",
    );
    assert_close(
        oxygen.covalent_radius.unwrap().radius_angstrom,
        0.66,
        1e-12,
        "oxygen covalent radius",
    );

    let o16 = isotope_by_mass_number(8, 16).unwrap();
    assert_eq!(o16.neutron_count, 8);
    assert_close(o16.atomic_mass.mass_u, 15.9949146193, 1e-12, "O-16 mass");
    assert_close(
        o16.natural_abundance.unwrap().atom_fraction,
        0.9975714963572446,
        1e-12,
        "O-16 normalized abundance",
    );
    assert_eq!(
        quick_add_default_isotope_by_number(8).unwrap().mass_number,
        16
    );

    let o17 = isotope_by_mass_number(8, 17).unwrap();
    assert_eq!(o17.neutron_count, 9);
    assert_close(o17.atomic_mass.mass_u, 16.999131756, 1e-12, "O-17 mass");
    assert!(o17.natural_abundance.unwrap().atom_fraction > 0.0);

    let o18 = isotope_by_mass_number(8, 18).unwrap();
    assert_eq!(o18.neutron_count, 10);
    assert_close(o18.atomic_mass.mass_u, 17.9991596121, 1e-12, "O-18 mass");
    assert!(
        o18.natural_abundance.unwrap().atom_fraction > o17.natural_abundance.unwrap().atom_fraction
    );
}

#[test]
fn synthetic_and_unavailable_elements_are_not_given_fake_defaults() {
    let technetium = element_by_symbol("Tc").unwrap();
    assert_eq!(technetium.atomic_number, 43);
    assert!(technetium.standard_atomic_weight.is_none());
    assert!(technetium.covalent_radius.is_some());
    assert!(!technetium.quick_add.is_available());
    assert!(most_abundant_natural_isotope(43).is_none());
    assert!(natural_isotopes_for_element(43).next().is_none());
    assert!(
        isotope_by_mass_number(43, 97).is_some(),
        "detailed AME isotope data should remain available"
    );
    let tc_error = quick_add_default_isotope_by_number(43).unwrap_err();
    assert!(
        tc_error
            .to_string()
            .contains("no defensible representative natural isotopic composition")
    );

    let oganesson = element_by_symbol("Og").unwrap();
    assert_eq!(oganesson.atomic_number, 118);
    assert!(oganesson.standard_atomic_weight.is_none());
    assert!(oganesson.covalent_radius.is_none());
    assert!(!oganesson.quick_add.is_available());
    assert!(most_abundant_natural_isotope(118).is_none());
    let og294 = isotope_by_mass_number(118, 294).unwrap();
    assert_eq!(og294.neutron_count, 176);
    assert_eq!(
        og294.atomic_mass.determination,
        MassDetermination::IncludesNonExperimental
    );
    let og_error = quick_add_default_isotope_by_number(118).unwrap_err();
    assert!(matches!(og_error, QuickAddError::Unavailable { .. }));
}

#[test]
fn validation_helpers_cover_arithmetic_bounds_and_charge() {
    assert_eq!(mass_number_from_neutron_count(6, 6), Some(12));
    assert_eq!(neutron_count_from_mass_number(6, 12), Some(6));
    assert_eq!(mass_number_from_neutron_count(118, u16::MAX), None);
    assert_eq!(neutron_count_from_mass_number(6, 5), None);
    assert_eq!(mass_number_from_neutron_count(0, 0), None);

    assert_eq!(
        validate_isotope_mass_number(6, 12).unwrap().neutron_count,
        6
    );
    assert!(matches!(
        validate_isotope_mass_number(6, 5),
        Err(IsotopeSelectionError::MassNumberBelowAtomicNumber { .. })
    ));
    assert!(matches!(
        validate_isotope_mass_number(6, 999),
        Err(IsotopeSelectionError::IsotopeNotInTable { .. })
    ));
    assert!(matches!(
        validate_isotope_mass_number(119, 300),
        Err(IsotopeSelectionError::UnknownElement { .. })
    ));
    assert!(matches!(
        validate_neutron_count(118, u16::MAX),
        Err(IsotopeSelectionError::NeutronCountOverflow { .. })
    ));
    assert_eq!(validate_neutron_count(8, 10).unwrap().mass_number, 18);

    assert_eq!(neutral_electron_count(8), Some(8));
    assert_eq!(neutral_electron_count(119), None);
    assert_eq!(input_ion_charge(6, 6), Some(0));
    assert_eq!(input_ion_charge(6, 5), Some(1));
    assert_eq!(input_ion_charge(6, 7), Some(-1));
    assert_eq!(input_ion_charge(119, 1), None);

    let neutral = validate_input_electron_count(8, 8).unwrap();
    assert!(neutral.is_neutral);
    assert_eq!(neutral.charge_in_units_of_elementary_charge, 0);
    let cation = validate_input_electron_count(8, 7).unwrap();
    assert!(!cation.is_neutral);
    assert_eq!(cation.charge_in_units_of_elementary_charge, 1);
    assert!(matches!(
        validate_input_electron_count(0, 0),
        Err(InputElectronCountError::UnknownElement { .. })
    ));
}

#[test]
fn support_statuses_never_overclaim_backend_or_scientific_availability() {
    for element in elements() {
        assert!(matches!(
            element.backend_support,
            BackendSupport::NotEvaluated { reason } if !reason.is_empty()
        ));
        match element.scientific_data_support {
            ScientificDataSupport::NaturalCompositionAvailable => {
                assert!(element.quick_add.is_available());
            }
            ScientificDataSupport::NoRepresentativeNaturalComposition => {
                assert!(!element.quick_add.is_available());
            }
        }
    }
}

#[test]
fn covalent_radius_coverage_matches_cordero_source_scope() {
    assert_eq!(
        element_by_number(1)
            .unwrap()
            .covalent_radius
            .unwrap()
            .evidence,
        CovalentRadiusEvidence::EvaluatedFromMeasurements
    );
    assert_eq!(
        element_by_number(2)
            .unwrap()
            .covalent_radius
            .unwrap()
            .evidence,
        CovalentRadiusEvidence::FewOrNoDirectMeasurements
    );
    assert_eq!(
        element_by_number(89)
            .unwrap()
            .covalent_radius
            .unwrap()
            .evidence,
        CovalentRadiusEvidence::FewOrNoDirectMeasurements
    );

    for atomic_number in 1..=96 {
        assert!(
            element_by_number(atomic_number)
                .unwrap()
                .covalent_radius
                .is_some(),
            "missing covalent radius for Z={atomic_number}"
        );
    }
    for atomic_number in 97..=118 {
        assert!(
            element_by_number(atomic_number)
                .unwrap()
                .covalent_radius
                .is_none(),
            "unexpected fabricated covalent radius for Z={atomic_number}"
        );
    }
}

#[test]
fn provenance_version_license_and_units_are_machine_readable() {
    assert_eq!(DATA_VERSION.schema_major, 1);
    assert_eq!(DATA_VERSION.dataset_release, "1.0.0");
    assert_eq!(DATA_VERSION.upstream_compilation, "python-periodictable");
    assert_eq!(DATA_VERSION.upstream_release, "v2.1.0");
    let serialized_version = serde_json::to_value(DATA_VERSION).unwrap();
    assert_eq!(serialized_version["upstream_release"], "v2.1.0");
    let serialized_provenance = serde_json::to_value(DATA_PROVENANCE).unwrap();
    assert_eq!(serialized_provenance["isotope_masses"]["id"], "AME2020");
    assert_eq!(
        serialized_provenance["upstream_file_pins"][1]["sha256"],
        "ba06f9340ab1f77c27a21749d749cc28dbdf15c0b030e14076f6a073417f1bed"
    );

    assert_eq!(DATA_PROVENANCE.isotope_masses.id, "AME2020");
    assert_eq!(
        DATA_PROVENANCE.isotope_masses.doi,
        Some("10.1088/1674-1137/abddaf")
    );
    assert_eq!(
        DATA_PROVENANCE.atomic_weights_and_abundances.id,
        "CIAAW-2021"
    );
    assert_eq!(DATA_PROVENANCE.covalent_radii.doi, Some("10.1039/B801115J"));
    assert!(DATA_PROVENANCE.license_notes.contains("public domain"));
    assert!(
        DATA_PROVENANCE
            .retrieval_limitations
            .contains("does not imply stability")
    );
    assert!(DATA_PROVENANCE.adaptation_notes.contains("normalized"));

    assert!(UNIT_SEMANTICS.isotope_mass.contains("neutral atom"));
    assert!(
        UNIT_SEMANTICS
            .isotope_mass
            .contains("unified atomic mass unit")
    );
    assert!(UNIT_SEMANTICS.natural_abundance.contains("amount fraction"));
    assert!(UNIT_SEMANTICS.covalent_radius.contains("angstrom"));
    assert!(UNIT_SEMANTICS.color.contains("visualization"));
    assert!(
        UNIT_SEMANTICS
            .input_electron_count_and_charge
            .contains("Z-E")
    );
}

#[test]
fn localized_data_validation_errors_preserve_exact_default_english_wording() {
    assert_eq!(
        QuickAddError::UnknownElement { atomic_number: 119 }.to_string(),
        "unknown atomic number 119"
    );
    assert_eq!(
        QuickAddError::Unavailable {
            atomic_number: 43,
            symbol: "Tc",
            reason: NO_NATURAL_ABUNDANCE_REASON,
        }
        .to_string(),
        format!("quick add is unavailable for Tc (Z=43): {NO_NATURAL_ABUNDANCE_REASON}")
    );
    assert_eq!(
        QuickAddError::MissingDefaultIsotopeData {
            atomic_number: 1,
            mass_number: 1,
        }
        .to_string(),
        "internal data error: default isotope Z=1, A=1 is missing"
    );
    assert_eq!(
        IsotopeSelectionError::MassNumberBelowAtomicNumber {
            atomic_number: 8,
            mass_number: 7,
        }
        .to_string(),
        "mass number A=7 is below atomic number Z=8"
    );
    assert_eq!(
        IsotopeSelectionError::NeutronCountOverflow {
            atomic_number: 118,
            neutron_count: u16::MAX,
        }
        .to_string(),
        "neutron count N=65535 overflows A=Z+N for Z=118"
    );
    assert_eq!(
        IsotopeSelectionError::IsotopeNotInTable {
            atomic_number: 8,
            mass_number: 999,
        }
        .to_string(),
        "no tabulated AME2020 isotope mass for Z=8, A=999"
    );
    assert_eq!(
        InputElectronCountError::UnknownElement { atomic_number: 119 }.to_string(),
        "unknown atomic number 119"
    );
}

#[test]
fn display_colors_are_present_and_common_elements_are_distinguishable() {
    let hydrogen = element_by_symbol("H").unwrap().color;
    let carbon = element_by_symbol("C").unwrap().color;
    let nitrogen = element_by_symbol("N").unwrap().color;
    let oxygen = element_by_symbol("O").unwrap().color;
    let colors = [hydrogen, carbon, nitrogen, oxygen];
    let unique: HashSet<_> = colors.iter().map(|color| color.as_array()).collect();
    assert_eq!(unique.len(), colors.len());
}
