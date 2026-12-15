//! Typed solvation environment input.
//!
//! Solvation is authoritative chemistry input, not display state or a backend
//! preference. The domain represents it as closed types so a user/interface
//! string can never become authoritative state without passing through an
//! explicit serialization or adapter boundary.
//!
//! The canonical solvent inventory deliberately covers the complete xTB
//! 6.8-family ALPB solvent set. That inventory is a **namespace**, not a
//! support claim: GBSA is parameterized only for a subset, and support also
//! depends on the backend, Hamiltonian/method and backend version. Backend
//! adapters must reject unsupported model/solvent/method combinations
//! explicitly rather than normalize them or treat this enum as evidence of
//! support.

use serde::{Deserialize, Serialize};

/// Implicit continuum solvation model identifier.
///
/// These are the two xTB-family model choices in the initial implementation
/// scope. The domain does not select either one implicitly and does not claim
/// that a particular backend exposes both.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImplicitSolvationModel {
    /// Analytical linearized Poisson–Boltzmann implicit solvation.
    Alpb,
    /// Generalized Born model with solvent-accessible surface-area terms.
    Gbsa,
}

impl ImplicitSolvationModel {
    /// Stable lowercase machine identifier used in serialization and canonical
    /// fingerprint encodings.
    pub const fn identifier(self) -> &'static str {
        match self {
            Self::Alpb => "alpb",
            Self::Gbsa => "gbsa",
        }
    }
}

impl core::fmt::Display for ImplicitSolvationModel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.identifier())
    }
}

/// Closed canonical solvent inventory for implicit-solvation input.
///
/// The variants use chemically recognizable Rust names, while
/// [`Self::identifier`] returns the stable lowercase machine identifier. The
/// identifiers intentionally match xTB's normalized solvent tokens so backend
/// adapters do not need to invent or normalize spellings. Two historically
/// confusing cases are explicit:
///
/// * [`Self::Furan`] uses xTB's normalized parameter key `furane`; xTB also
///   accepts `furan` as an input alias, but aliases are not canonical state.
/// * [`Self::WetOctanol`] uses xTB's `woctanol` key for water-saturated
///   octanol.
///
/// Inclusion in this enum is not a backend-support assertion. In particular,
/// the full ALPB inventory is represented even where GBSA or a particular
/// Hamiltonian lacks parameters.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum CanonicalSolvent {
    /// Acetone (propanone), machine identifier `acetone`.
    #[serde(rename = "acetone")]
    Acetone,
    /// Acetonitrile, machine identifier `acetonitrile`.
    #[serde(rename = "acetonitrile")]
    Acetonitrile,
    /// Aniline, machine identifier `aniline`.
    #[serde(rename = "aniline")]
    Aniline,
    /// Benzaldehyde, machine identifier `benzaldehyde`.
    #[serde(rename = "benzaldehyde")]
    Benzaldehyde,
    /// Benzene, machine identifier `benzene`.
    #[serde(rename = "benzene")]
    Benzene,
    /// Dichloromethane, machine identifier `ch2cl2`.
    #[serde(rename = "ch2cl2")]
    Dichloromethane,
    /// Chloroform/trichloromethane, machine identifier `chcl3`.
    #[serde(rename = "chcl3")]
    Chloroform,
    /// Carbon disulfide, machine identifier `cs2`.
    #[serde(rename = "cs2")]
    CarbonDisulfide,
    /// Dioxane, machine identifier `dioxane`.
    #[serde(rename = "dioxane")]
    Dioxane,
    /// N,N-dimethylformamide, machine identifier `dmf`.
    #[serde(rename = "dmf")]
    Dimethylformamide,
    /// Dimethyl sulfoxide, machine identifier `dmso`.
    #[serde(rename = "dmso")]
    Dimethylsulfoxide,
    /// Ethanol, machine identifier `ethanol`.
    #[serde(rename = "ethanol")]
    Ethanol,
    /// Diethyl ether, machine identifier `ether`.
    #[serde(rename = "ether")]
    DiethylEther,
    /// Ethyl acetate, machine identifier `ethylacetate`.
    #[serde(rename = "ethylacetate")]
    EthylAcetate,
    /// Furan, machine identifier `furane` (xTB's normalized parameter key).
    #[serde(rename = "furane")]
    Furan,
    /// Hexadecane, machine identifier `hexadecane`.
    #[serde(rename = "hexadecane")]
    Hexadecane,
    /// n-hexane, machine identifier `hexane`.
    #[serde(rename = "hexane")]
    Hexane,
    /// Methanol, machine identifier `methanol`.
    #[serde(rename = "methanol")]
    Methanol,
    /// Nitromethane, machine identifier `nitromethane`.
    #[serde(rename = "nitromethane")]
    Nitromethane,
    /// Octanol, machine identifier `octanol`.
    #[serde(rename = "octanol")]
    Octanol,
    /// Water-saturated (wet) octanol, machine identifier `woctanol`.
    #[serde(rename = "woctanol")]
    WetOctanol,
    /// Phenol, machine identifier `phenol`.
    #[serde(rename = "phenol")]
    Phenol,
    /// Toluene, machine identifier `toluene`.
    #[serde(rename = "toluene")]
    Toluene,
    /// Tetrahydrofuran, machine identifier `thf`.
    #[serde(rename = "thf")]
    Tetrahydrofuran,
    /// Water, machine identifier `water`.
    #[serde(rename = "water")]
    Water,
}

impl CanonicalSolvent {
    /// Every canonical solvent in stable inventory order.
    ///
    /// This is the complete xTB 6.8-family ALPB solvent namespace. It is not
    /// a GBSA support list and not a backend capability probe.
    pub const ALL: [Self; 25] = [
        Self::Acetone,
        Self::Acetonitrile,
        Self::Aniline,
        Self::Benzaldehyde,
        Self::Benzene,
        Self::Dichloromethane,
        Self::Chloroform,
        Self::CarbonDisulfide,
        Self::Dioxane,
        Self::Dimethylformamide,
        Self::Dimethylsulfoxide,
        Self::Ethanol,
        Self::DiethylEther,
        Self::EthylAcetate,
        Self::Furan,
        Self::Hexadecane,
        Self::Hexane,
        Self::Methanol,
        Self::Nitromethane,
        Self::Octanol,
        Self::WetOctanol,
        Self::Phenol,
        Self::Toluene,
        Self::Tetrahydrofuran,
        Self::Water,
    ];

    /// Stable lowercase machine identifier used in serialization, canonical
    /// fingerprint encodings and backend adapters.
    pub const fn identifier(self) -> &'static str {
        match self {
            Self::Acetone => "acetone",
            Self::Acetonitrile => "acetonitrile",
            Self::Aniline => "aniline",
            Self::Benzaldehyde => "benzaldehyde",
            Self::Benzene => "benzene",
            Self::Dichloromethane => "ch2cl2",
            Self::Chloroform => "chcl3",
            Self::CarbonDisulfide => "cs2",
            Self::Dioxane => "dioxane",
            Self::Dimethylformamide => "dmf",
            Self::Dimethylsulfoxide => "dmso",
            Self::Ethanol => "ethanol",
            Self::DiethylEther => "ether",
            Self::EthylAcetate => "ethylacetate",
            Self::Furan => "furane",
            Self::Hexadecane => "hexadecane",
            Self::Hexane => "hexane",
            Self::Methanol => "methanol",
            Self::Nitromethane => "nitromethane",
            Self::Octanol => "octanol",
            Self::WetOctanol => "woctanol",
            Self::Phenol => "phenol",
            Self::Toluene => "toluene",
            Self::Tetrahydrofuran => "thf",
            Self::Water => "water",
        }
    }
}

impl core::fmt::Display for CanonicalSolvent {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.identifier())
    }
}

/// Typed implicit-solvation input: one continuum model and one canonical
/// solvent identity.
///
/// This type deliberately performs no backend-support validation. A backend
/// or method adapter must make the support decision for its exact capability
/// surface and reject unsupported combinations explicitly.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImplicitSolvation {
    model: ImplicitSolvationModel,
    solvent: CanonicalSolvent,
}

impl ImplicitSolvation {
    /// Creates typed implicit-solvation input. Construction is infallible
    /// because both fields are closed enums.
    pub const fn new(model: ImplicitSolvationModel, solvent: CanonicalSolvent) -> Self {
        Self { model, solvent }
    }

    /// Continuum solvation model.
    pub const fn model(self) -> ImplicitSolvationModel {
        self.model
    }

    /// Canonical solvent identity.
    pub const fn solvent(self) -> CanonicalSolvent {
        self.solvent
    }
}

/// Authoritative solvation environment of the whole chemical scene.
///
/// `GasPhase` means the absence of an implicit continuum environment. It is
/// explicit state rather than a missing-value convention. `Implicit` carries
/// a closed model/solvent pair. Explicit solvent molecules, if ever added,
/// will instead be ordinary authoritative atom composition and are outside
/// this enum's scope.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolvationEnvironment {
    /// No implicit solvent environment.
    GasPhase,
    /// Implicit continuum solvation input.
    Implicit(ImplicitSolvation),
}

impl SolvationEnvironment {
    /// Convenience constructor for typed implicit-solvation input.
    pub const fn implicit(model: ImplicitSolvationModel, solvent: CanonicalSolvent) -> Self {
        Self::Implicit(ImplicitSolvation::new(model, solvent))
    }

    /// Whether this environment is explicitly gas-phase.
    pub const fn is_gas_phase(self) -> bool {
        matches!(self, Self::GasPhase)
    }

    /// The typed implicit input, or `None` for gas phase.
    pub const fn implicit_solvation(self) -> Option<ImplicitSolvation> {
        match self {
            Self::GasPhase => None,
            Self::Implicit(solvation) => Some(solvation),
        }
    }
}

impl Default for SolvationEnvironment {
    /// New scenes start in explicit gas phase, matching the historical
    /// behavior before solvation input existed.
    fn default() -> Self {
        Self::GasPhase
    }
}
