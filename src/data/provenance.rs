//! Machine-readable version, provenance, license and unit metadata.

use super::model::{DataProvenance, DataVersion, SourceCitation, UnitSemantics, UpstreamFilePin};

/// Version identity for the packaged periodic-table/isotope dataset.
pub const DATA_VERSION: DataVersion = DataVersion {
    schema_major: 1,
    schema_minor: 0,
    schema_patch: 0,
    dataset_release: "1.0.0",
    upstream_compilation: "python-periodictable",
    upstream_release: "v2.1.0",
};

/// Unit and representation semantics applying to every generated row.
pub const UNIT_SEMANTICS: UnitSemantics = UnitSemantics {
    isotope_mass: "unified atomic mass unit (u); AME2020 mass of a neutral atom, not a bare nucleus and not the integer mass number",
    standard_atomic_weight: "dimensionless relative atomic mass; the numerical value is equivalent to mean atomic mass in u for one atom; CIAAW abridged value, with any conventional terrestrial interval retained separately",
    natural_abundance: "amount fraction (atom fraction) in the inclusive range 0-1; representative values normalized to sum to 1 for each element",
    covalent_radius: "angstrom (1 angstrom = 1e-10 metre); single-bond covalent-radius averages from Cordero et al. 2008",
    color: "8-bit sRGB red/green/blue components; visualization-only values, not scientific measurements",
    periodic_table_position: "period is chemical period 1-7; group is conventional display group 1-18 only where defensible; display_row/display_column use split-f-block-18-column-v1",
    input_electron_count_and_charge: "electron count E is a nonnegative integer count; input-ion charge is the dimensionless signed integer Z-E in units of elementary charge, positive for cations and negative for anions",
};

/// Full provenance and license notes for the packaged data.
pub const DATA_PROVENANCE: DataProvenance = DataProvenance {
    upstream_compilation: SourceCitation {
        id: "python-periodictable",
        title: "Extensible periodic table of the elements",
        authors_or_organization: "Paul Kienzle and python-periodictable contributors",
        year: 2026,
        version_or_release: "v2.1.0",
        url: "https://github.com/python-periodictable/periodictable",
        doi: None,
        accessed: "2026-11-30",
        license: "The upstream source files state: 'This program is public domain'.",
    },
    upstream_file_pins: [
        UpstreamFilePin {
            path: "periodictable/core.py",
            sha256: "30c53e0b5757181144cbf6472c72c9d3de19188991bf4c64681458c6fc9d3da0",
        },
        UpstreamFilePin {
            path: "periodictable/mass.py",
            sha256: "ba06f9340ab1f77c27a21749d749cc28dbdf15c0b030e14076f6a073417f1bed",
        },
        UpstreamFilePin {
            path: "periodictable/covalent_radius.py",
            sha256: "b75aad7bdfd7bc1e980fda925c8c79f0294d334621fbc7e3e91536e7490c4c87",
        },
    ],
    isotope_masses: SourceCitation {
        id: "AME2020",
        title: "The AME 2020 atomic mass evaluation (II). Tables, graphs and references",
        authors_or_organization: "Meng Wang et al.",
        year: 2021,
        version_or_release: "AME2020 massround.mas20.txt as incorporated by python-periodictable v2.1.0",
        url: "https://www-nds.iaea.org/amdc/ame2020/massround.mas20.txt",
        doi: Some("10.1088/1674-1137/abddaf"),
        accessed: "2026-11-30",
        license: "Underlying scientific values are republished in the public-domain python-periodictable compilation; consult AME/IAEA for primary-source terms.",
    },
    atomic_weights_and_abundances: SourceCitation {
        id: "CIAAW-2021",
        title: "Isotopic compositions of the elements 2021 and Standard atomic weights of the elements 2021",
        authors_or_organization: "IUPAC Commission on Isotopic Abundances and Atomic Weights (CIAAW); T. Prohaska et al. for abridged weights",
        year: 2021,
        version_or_release: "CIAAW 2021 tables as adapted by python-periodictable v2.1.0",
        url: "https://www.ciaaw.org/",
        doi: Some("10.1515/pac-2019-0603"),
        accessed: "2026-11-30",
        license: "Underlying scientific values are republished in the public-domain python-periodictable compilation; consult CIAAW/IUPAC for primary-source terms.",
    },
    covalent_radii: SourceCitation {
        id: "Cordero-2008",
        title: "Covalent radii revisited",
        authors_or_organization: "Beatriz Cordero, Veronica Gomez, Ana E. Platero-Prats, Marc Reves, Jorge Echeverria, Eduard Cremades, Flavia Barragan and Santiago Alvarez",
        year: 2008,
        version_or_release: "Dalton Transactions 2008, 2832-2838 table as incorporated by python-periodictable v2.1.0",
        url: "https://doi.org/10.1039/B801115J",
        doi: Some("10.1039/B801115J"),
        accessed: "2026-11-30",
        license: "Underlying scientific values are republished in the public-domain python-periodictable compilation; consult the publisher for article terms.",
    },
    colors: SourceCitation {
        id: "interactive-qc-original-display-palette",
        title: "interactive-qc generated element display palette",
        authors_or_organization: "interactive-qc data generator",
        year: 2026,
        version_or_release: "palette-v1",
        url: "local:src/data/generate_periodic_data.py",
        doi: None,
        accessed: "2026-11-30",
        license: "Original presentation constants in this repository; not copied from a scientific reference and not scientific data.",
    },
    license_notes: "Element identity, isotope mass, abundance, atomic-weight and covalent-radius values are adapted from python-periodictable v2.1.0, whose source files state that the program is public domain. This note does not purport to change rights in the underlying publications or databases; cite AME2020, CIAAW/IUPAC and Cordero et al. in scientific outputs. Display colors are original visualization choices.",
    adaptation_notes: "The immediate machine source was python-periodictable v2.1.0 rather than independent reparsing of primary tables. AME2020 central isotope masses and uncertainties were transcribed, with AME '#' values marked IncludesNonExperimental. CIAAW representative abundances use range midpoints where required and are normalized to sum exactly to one per element, matching python-periodictable; abundance uncertainties for interval-only values are rectangular-equivalent one-sigma values after normalization. Following that upstream adaptation, Pb uses representative abundances from Meija et al. because CIAAW terrestrial ranges are too broad for a single composition, Ar and N use atmospheric values, and U uses values for a Namibian ore. Standard atomic weights use the abridged values selected by python-periodictable, while conventional intervals are retained in a separate field. Bracketed nominal mass numbers for elements without a CIAAW standard atomic weight are deliberately not mislabeled as standard atomic weights. Covalent radii use carbon sp3 and low-spin Mn/Fe/Co rows as python-periodictable does, with zero/one-measurement rows explicitly marked as sparse-data estimates.",
    retrieval_limitations: "No nuclear half-life, decay mode, nuclear-spin, electron-binding-energy correction, or bare-nuclear-mass table is included. Presence of an AME2020 isotope mass does not imply stability, natural occurrence, or backend support. Natural abundance is sample-dependent for many elements; the stored fractions are representative terrestrial values, not universal constants. Elements without CIAAW representative composition have no default quick-add isotope even if trace natural occurrence exists. Elements above Z=96 have no Cordero radius in the upstream compilation. The exact membership of group 3 is debated; display positions use the common La/Ac split-f-block convention without claiming to settle that debate. Values were generated programmatically and spot-checked, but the primary publications were not independently retranscribed.",
};
