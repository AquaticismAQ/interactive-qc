//! Versioned scene data-transfer objects (DTOs) for the readable JSON scene
//! format.
//!
//! These types deliberately mirror the *file format*, not the domain model.
//! They use permissive representations (signed integers, bare `f64`s) so that
//! malformed or corrupt content can be deserialized and then rejected with
//! precise, actionable validation errors instead of opaque type-mismatch
//! failures. Conversion adapters (owned outside this module) translate
//! between these DTOs and authoritative domain types.
//!
//! # Units
//!
//! All quantities use the units embedded in their field names, so the JSON is
//! self-describing:
//!
//! - positions: ångströms (`position_angstrom`)
//! - velocities: ångströms per femtosecond (`velocity_angstrom_per_fs`)
//! - simulation time and timestep: femtoseconds (`*_fs`)
//! - Langevin friction: inverse picoseconds (`friction_inverse_ps`)
//! - thermostat bath temperature: kelvin (`temperature_kelvin`)
//! - thresholds and factors: dimensionless
//!
//! # Versioning discipline
//!
//! `SCENE_SCHEMA_VERSION` is the only version this build writes. Version 2
//! documents are read through one explicit, exact-shape migration to version 3;
//! every other version is rejected rather than silently reinterpreted. *Any*
//! change to the shape or meaning of the format — including adding a field —
//! must bump the schema version. Unknown fields are also rejected so that
//! corruption and typos surface as errors instead of silent data loss.

use std::fmt;
use std::marker::PhantomData;

use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

/// Value of the top-level `format` field identifying a scene document.
pub const SCENE_FORMAT_TAG: &str = "interactive-qc-scene";

/// The scene schema version this build writes.
///
/// Version 2 added the required per-atom input electron-count and input
/// fragment-multiplicity metadata fields. Version 3 adds the required typed
/// `solvation` field. Version 2 documents are migrated explicitly to gas phase
/// because no solvation input existed when they were written. Version 1
/// documents remain rejected rather than migrated because reconstructing the
/// per-atom input metadata added in version 2 would fabricate user input.
pub const SCENE_SCHEMA_VERSION: i64 = 3;

/// Scene schema version 2, accepted on load only for the explicit migration
/// documented on [`SCENE_SCHEMA_VERSION`]. It is never written.
pub(crate) const SCENE_SCHEMA_VERSION_V2: i64 = 2;

/// Default simulation timestep in femtoseconds, per the binding implementation
/// decisions (0.5 fs, editable).
pub const DEFAULT_TIMESTEP_FS: f64 = 0.5;

/// Default Langevin friction in inverse picoseconds when the Langevin
/// thermostat is enabled (1 ps⁻¹, editable). The default thermostat is *off*.
pub const DEFAULT_LANGEVIN_FRICTION_INVERSE_PS: f64 = 1.0;

/// Default bath temperature for Langevin dynamics, matching the temperature
/// used for Maxwell–Boltzmann initialization of added atoms (298.15 K).
pub const DEFAULT_LANGEVIN_TEMPERATURE_KELVIN: f64 = 298.15;

/// Default quantum bond-order formation threshold (order >= 0.30 forms).
pub const DEFAULT_QUANTUM_FORMATION_THRESHOLD: f64 = 0.30;

/// Default quantum bond-order removal threshold (order < 0.25 removes).
pub const DEFAULT_QUANTUM_REMOVAL_THRESHOLD: f64 = 0.25;

/// Default distance-mode formation factor: a bond forms at distance <= 1.20
/// times the summed covalent radii.
pub const DEFAULT_DISTANCE_FORMATION_FACTOR: f64 = 1.20;

/// Default distance-mode removal factor: a bond is removed above 1.30 times
/// the summed covalent radii.
pub const DEFAULT_DISTANCE_REMOVAL_FACTOR: f64 = 1.30;

// Serde's derived externally tagged enum representation accepts a unit
// variant written as a one-key object with a null payload (for example
// `{"off":null}`) as well as the canonical string form. The scene format
// documents only the string spelling for unit variants, so these helpers
// implement that JSON shape exactly. Serialization remains derived and
// therefore unchanged.
struct ExactUnitVariantVisitor<T, F> {
    expecting: &'static str,
    parse: F,
    _value: PhantomData<fn() -> T>,
}

impl<'de, T, F> Visitor<'de> for ExactUnitVariantVisitor<T, F>
where
    F: Fn(&str) -> Option<T>,
{
    type Value = T;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.expecting)
    }

    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        (self.parse)(value).ok_or_else(|| {
            de::Error::custom(format!(
                "unknown variant {value:?}; expected {}",
                self.expecting
            ))
        })
    }
}

fn deserialize_exact_unit_variant<'de, D, T, F>(
    deserializer: D,
    expecting: &'static str,
    parse: F,
) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    F: Fn(&str) -> Option<T>,
{
    deserializer.deserialize_str(ExactUnitVariantVisitor {
        expecting,
        parse,
        _value: PhantomData,
    })
}

struct ExactExternallyTaggedVisitor<T, P, F> {
    expecting: &'static str,
    unit_tag: &'static str,
    payload_tag: &'static str,
    unit_value: T,
    payload_variant: F,
    _types: PhantomData<fn() -> (T, P)>,
}

impl<'de, T, P, F> Visitor<'de> for ExactExternallyTaggedVisitor<T, P, F>
where
    T: Copy,
    P: Deserialize<'de>,
    F: Fn(P) -> T,
{
    type Value = T;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.expecting)
    }

    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        if value == self.unit_tag {
            Ok(self.unit_value)
        } else if value == self.payload_tag {
            Err(de::Error::custom(format!(
                "payload variant {value:?} must be written as a single-key object keyed {:?}, not as a string",
                self.payload_tag
            )))
        } else {
            Err(de::Error::custom(format!(
                "unknown variant {value:?}; expected the exact unit string {:?} or a single-key object keyed {:?}",
                self.unit_tag, self.payload_tag
            )))
        }
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let Some(key) = map.next_key::<String>()? else {
            return Err(de::Error::invalid_length(0, &self));
        };
        if key == self.unit_tag {
            return Err(de::Error::custom(format!(
                "unit variant {key:?} must be written as the exact string {:?}, not as an object",
                self.unit_tag
            )));
        }
        if key != self.payload_tag {
            return Err(de::Error::custom(format!(
                "unknown variant {key:?}; expected the exact unit string {:?} or a single-key object keyed {:?}",
                self.unit_tag, self.payload_tag
            )));
        }

        let payload = map.next_value::<P>()?;
        if let Some(additional_key) = map.next_key::<String>()? {
            return Err(de::Error::custom(format!(
                "externally tagged variant objects must contain exactly one key; found additional key {additional_key:?}"
            )));
        }
        Ok((self.payload_variant)(payload))
    }
}

fn deserialize_exact_externally_tagged<'de, D, T, P, F>(
    deserializer: D,
    expecting: &'static str,
    unit_tag: &'static str,
    payload_tag: &'static str,
    unit_value: T,
    payload_variant: F,
) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Copy,
    P: Deserialize<'de>,
    F: Fn(P) -> T,
{
    deserializer.deserialize_any(ExactExternallyTaggedVisitor {
        expecting,
        unit_tag,
        payload_tag,
        unit_value,
        payload_variant,
        _types: PhantomData,
    })
}

/// A 3D vector of finite-or-invalid `f64` components, units determined by the
/// field that embeds it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Vec3Dto {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3Dto {
    pub const ZERO: Vec3Dto = Vec3Dto {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    /// True when every component is finite (not NaN or infinite).
    pub fn all_finite(&self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
}

/// One atom record: stable identity, nuclear identity, configured input
/// metadata, position and velocity.
///
/// The nuclear identity is the proton count `Z` and neutron count `N`; the
/// mass number `A = Z + N` is derived and therefore deliberately *not*
/// stored. Nuclei are authoritative physical identity. By contrast,
/// `input_electron_count` and `input_multiplicity` are **configured input
/// metadata only**: they record what the user/input pipeline configured for
/// this atom fragment so edits and delete-after-load charge bookkeeping can
/// be reproduced exactly. They are not calculated partial electron
/// populations, not a conserved post-relaxation distribution, and not imposed
/// fragment spins. The electronic state that controls the combined system is
/// exclusively the total electron count and total multiplicity stored once in
/// [`ElectronicStateDto`].
///
/// These input fields are required in schema version 2. Deterministically
/// inventing them when loading an older file would fabricate user intent and
/// could corrupt deletion charge bookkeeping, so schema version 1 is rejected
/// rather than migrated. Validation requires the input electron counts to sum
/// exactly to the authoritative total electron count; this consistency makes
/// total input-charge bookkeeping agree with total charge without making the
/// per-atom values physically authoritative.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AtomDto {
    /// Stable atom identifier. Must be a positive integer; zero is reserved
    /// as a "no atom" sentinel for consumers and never valid in a file.
    pub id: i64,
    /// Proton count (atomic number Z). Must be at least 1. Whether a given
    /// element is *supported* by the data tables or backend is a domain and
    /// backend concern that this layer deliberately does not adjudicate.
    pub proton_count: i64,
    /// Neutron count N. Must be at least 0. Together with `proton_count`
    /// this fixes the isotope; mass number A = Z + N is derived.
    pub neutron_count: i64,
    /// Configured input electron count `E` for this atom fragment. Must be
    /// zero or positive, and the sum of this field over all atoms must equal
    /// [`ElectronicStateDto::total_electron_count`]. The input fragment charge
    /// `Z - E` may be derived for bookkeeping, but neither that charge nor
    /// this electron count is a calculated partial atomic population or a
    /// conserved post-relaxation electron distribution.
    pub input_electron_count: i64,
    /// Configured input fragment multiplicity `2S + 1` for this atom fragment.
    /// Must be positive and satisfy the same `M <= E + 1` and parity rules as
    /// a multiplicity for `input_electron_count` electrons. This records input
    /// intent only: it is not an imposed spin of the combined system, not a
    /// calculated or relaxed fragment spin, and not a claim about any ground
    /// state. [`ElectronicStateDto::total_multiplicity`] is the sole
    /// authoritative multiplicity.
    pub input_multiplicity: i64,
    /// Cartesian position in ångströms.
    pub position_angstrom: Vec3Dto,
    /// Cartesian velocity in ångströms per femtosecond.
    pub velocity_angstrom_per_fs: Vec3Dto,
}

/// Authoritative electronic state of the whole simulated system.
///
/// This total state is the only electronic state that controls the combined
/// calculation. Per-atom input electron counts and fragment multiplicities in
/// [`AtomDto`] are reproducibility/bookkeeping metadata and never constitute
/// a second authoritative electronic state.
///
/// Multiplicity `M = 2S + 1` must be a positive integer compatible with the
/// total electron count `E`: `M` may not exceed `E + 1`, and `E - (M - 1)`
/// must be non-negative and even (paired electrons come in pairs). Neither
/// this layer nor the format claims that the lowest compatible multiplicity
/// is the ground state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ElectronicStateDto {
    /// Total electron count of the combined system. Must be non-negative.
    /// System charge in elementary units is (sum of Z) − (electron count);
    /// no bound is imposed here because supported charge ranges are a
    /// backend concern.
    pub total_electron_count: i64,
    /// Total spin multiplicity 2S + 1 of the combined system.
    pub total_multiplicity: i64,
}

/// Implicit continuum solvation model in the scene file.
///
/// Deserialization is intentionally exact: only the canonical lowercase model
/// strings are valid. Any other string, capitalization, whitespace or object
/// spelling is malformed JSON, not a value to normalize. Backend support for a
/// model is a separate runtime concern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ImplicitSolvationModelDto {
    /// Analytical linearized Poisson–Boltzmann model, identifier `alpb`.
    Alpb,
    /// Generalized Born/solvent-accessible surface-area model, identifier
    /// `gbsa`.
    Gbsa,
}

impl ImplicitSolvationModelDto {
    const ALL: [Self; 2] = [Self::Alpb, Self::Gbsa];

    /// Stable lowercase machine identifier written in JSON and fingerprinted.
    pub const fn identifier(self) -> &'static str {
        match self {
            Self::Alpb => "alpb",
            Self::Gbsa => "gbsa",
        }
    }

    fn from_identifier(identifier: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|candidate| candidate.identifier() == identifier)
    }
}

impl<'de> Deserialize<'de> for ImplicitSolvationModelDto {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_exact_unit_variant(
            deserializer,
            "the exact strings \"alpb\" or \"gbsa\"",
            Self::from_identifier,
        )
    }
}

/// Closed canonical solvent inventory in the scene file.
///
/// This is the complete xTB 6.8-family ALPB solvent namespace. It is not a
/// GBSA support list, not a backend capability probe and not permission to
/// normalize aliases. The persisted spellings are stable lowercase machine
/// identifiers. In particular `furane` is xTB's normalized parameter key for
/// furan, and `woctanol` means water-saturated octanol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum CanonicalSolventDto {
    #[serde(rename = "acetone")]
    Acetone,
    #[serde(rename = "acetonitrile")]
    Acetonitrile,
    #[serde(rename = "aniline")]
    Aniline,
    #[serde(rename = "benzaldehyde")]
    Benzaldehyde,
    #[serde(rename = "benzene")]
    Benzene,
    #[serde(rename = "ch2cl2")]
    Dichloromethane,
    #[serde(rename = "chcl3")]
    Chloroform,
    #[serde(rename = "cs2")]
    CarbonDisulfide,
    #[serde(rename = "dioxane")]
    Dioxane,
    #[serde(rename = "dmf")]
    Dimethylformamide,
    #[serde(rename = "dmso")]
    Dimethylsulfoxide,
    #[serde(rename = "ethanol")]
    Ethanol,
    #[serde(rename = "ether")]
    DiethylEther,
    #[serde(rename = "ethylacetate")]
    EthylAcetate,
    #[serde(rename = "furane")]
    Furan,
    #[serde(rename = "hexadecane")]
    Hexadecane,
    #[serde(rename = "hexane")]
    Hexane,
    #[serde(rename = "methanol")]
    Methanol,
    #[serde(rename = "nitromethane")]
    Nitromethane,
    #[serde(rename = "octanol")]
    Octanol,
    #[serde(rename = "woctanol")]
    WetOctanol,
    #[serde(rename = "phenol")]
    Phenol,
    #[serde(rename = "toluene")]
    Toluene,
    #[serde(rename = "thf")]
    Tetrahydrofuran,
    #[serde(rename = "water")]
    Water,
}

impl CanonicalSolventDto {
    const ALL: [Self; 25] = [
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

    /// Stable lowercase machine identifier written in JSON and fingerprinted.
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

    fn from_identifier(identifier: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|candidate| candidate.identifier() == identifier)
    }
}

impl<'de> Deserialize<'de> for CanonicalSolventDto {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_exact_unit_variant(
            deserializer,
            "one of the exact canonical solvent identifier strings",
            Self::from_identifier,
        )
    }
}

/// Typed implicit-solvent settings in the scene file.
///
/// Both fields are required, unknown fields are rejected, and the closed enum
/// values make unsupported model or solvent spellings malformed. A file may
/// structurally represent any pair in the canonical namespace even when a
/// backend cannot calculate it; scientific supportability is deliberately not
/// adjudicated by persistence validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImplicitSolvationDto {
    pub model: ImplicitSolvationModelDto,
    pub solvent: CanonicalSolventDto,
}

/// Authoritative solvation environment in the scene file.
///
/// The externally tagged representation is explicit and strict: gas phase is
/// the JSON string `"gas_phase"`, while implicit solvation is an object of
/// the form `{"implicit":{"model":"alpb","solvent":"water"}}`. There is no
/// missing-or-null implicit-environment representation in schema version 3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SolvationEnvironmentDto {
    /// No implicit continuum environment.
    GasPhase,
    /// Implicit continuum environment input.
    Implicit(ImplicitSolvationDto),
}

impl<'de> Deserialize<'de> for SolvationEnvironmentDto {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_exact_externally_tagged(
            deserializer,
            "the exact string \"gas_phase\" or a single-key object keyed \"implicit\"",
            "gas_phase",
            "implicit",
            Self::GasPhase,
            Self::Implicit,
        )
    }
}

/// Opaque persisted state of the deterministic pseudo-random generator used
/// for Maxwell–Boltzmann velocity initialization and Langevin noise.
///
/// The generator *algorithm* is owned by the simulation module, not by this
/// format; the DTO stores an algorithm identifier plus the raw state words so
/// that saving and reloading continues the exact same random sequence. This
/// layer validates only structural presence (non-empty identifier and state);
/// consumers must verify the word count and invariants of the algorithm they
/// implement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneratorStateDto {
    /// Identifier of the generator algorithm, e.g. `"xoshiro256starstar"`.
    /// Must be non-empty. Unrecognized algorithms are a consumer error, not
    /// a format error.
    pub algorithm: String,
    /// Opaque generator state words in the algorithm's own order.
    /// Must be non-empty.
    pub state_words: Vec<u64>,
}

/// Randomness provenance: the original seed plus the explicit generator
/// state at save time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RandomStateDto {
    /// The seed originally used to initialize the generator. Retained for
    /// reproducibility reports; the generator *state*, not the seed,
    /// determines what comes next.
    pub seed: u64,
    /// Explicit generator state at save time.
    pub generator: GeneratorStateDto,
}

/// Versioning provenance for the scientific method and reference data in use
/// when the scene was saved.
///
/// These fields are optional because provenance may be absent or unknown in a
/// scene. Validation enforces only internal consistency (a version string
/// requires the thing it versions; present strings must be non-empty) — never
/// scientific validity.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MethodInfoDto {
    /// Compute backend identifier, e.g. `"xtb"`. `None` when backend
    /// provenance was not recorded or is unknown.
    pub backend: Option<String>,
    /// Backend version string. Invalid without `backend`.
    pub backend_version: Option<String>,
    /// Electronic-structure method identifier, e.g. `"gfn2-xtb"`.
    pub method_name: Option<String>,
    /// Method definition/parameter version. Invalid without `method_name`.
    pub method_version: Option<String>,
    /// Version of the periodic-table / isotope reference data used to
    /// interpret nuclear identities.
    pub periodic_table_data_version: Option<String>,
}

/// Thermostat selection. Default is [`ThermostatDto::Off`].
///
/// Serialized as an externally tagged enum for strictness: `"off"` or
/// `{"langevin": {...}}`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ThermostatDto {
    /// No thermostat: deterministic constant-energy integration. This is the
    /// documented default.
    Off,
    /// Langevin dynamics against a thermal bath. Friction must be positive
    /// and finite (a zero friction is physically identical to `Off` and is
    /// rejected so files stay canonical); temperature must be finite and
    /// non-negative. A zero temperature is degenerate pure damping but is
    /// representable and therefore accepted.
    Langevin(LangevinSettingsDto),
}

impl<'de> Deserialize<'de> for ThermostatDto {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_exact_externally_tagged(
            deserializer,
            "the exact string \"off\" or a single-key object keyed \"langevin\"",
            "off",
            "langevin",
            Self::Off,
            Self::Langevin,
        )
    }
}

/// Settings for Langevin dynamics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LangevinSettingsDto {
    /// Friction coefficient in inverse picoseconds (ps⁻¹). Default when
    /// enabling the thermostat: [`DEFAULT_LANGEVIN_FRICTION_INVERSE_PS`].
    pub friction_inverse_ps: f64,
    /// Bath temperature in kelvin. Default:
    /// [`DEFAULT_LANGEVIN_TEMPERATURE_KELVIN`].
    pub temperature_kelvin: f64,
}

/// Bond-analysis derivation mode. Both modes are *approximate*; neither is
/// authoritative chemistry. Quantum mode derives connectivity from the
/// calculated bond orders when the backend supplies a valid result; distance
/// mode is the explicitly labeled geometric fallback on summed covalent
/// radii.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BondAnalysisModeDto {
    Quantum,
    Distance,
}

impl<'de> Deserialize<'de> for BondAnalysisModeDto {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_exact_unit_variant(
            deserializer,
            "the exact strings \"quantum\" or \"distance\"",
            |identifier| match identifier {
                "quantum" => Some(Self::Quantum),
                "distance" => Some(Self::Distance),
                _ => None,
            },
        )
    }
}

/// User-editable hysteresis thresholds for derived bond analysis.
///
/// Invariants enforced by validation, per the binding decisions: quantum
/// thresholds are finite and non-negative, and quantum removal is strictly
/// less than quantum formation; distance factors are finite and positive, and
/// distance removal is strictly greater than distance formation. The analysis
/// state between the thresholds preserves its prior value and starts absent on
/// first analysis; that is analysis-runtime behavior documented here for
/// consumers, not a file invariant.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BondAnalysisSettingsDto {
    pub mode: BondAnalysisModeDto,
    /// Bond order at or above which a bond forms in quantum mode.
    pub quantum_formation_threshold: f64,
    /// Bond order below which an existing bond is removed in quantum mode.
    pub quantum_removal_threshold: f64,
    /// Multiple of summed covalent radii at or below which a bond forms in
    /// distance mode.
    pub distance_formation_factor: f64,
    /// Multiple of summed covalent radii above which an existing bond is
    /// removed in distance mode.
    pub distance_removal_factor: f64,
}

impl Default for BondAnalysisSettingsDto {
    /// Binding-decision defaults: quantum mode (with the distance fallback
    /// labeled when used), formation 0.30 / removal 0.25, distance factors
    /// 1.20 / 1.30.
    fn default() -> Self {
        Self {
            mode: BondAnalysisModeDto::Quantum,
            quantum_formation_threshold: DEFAULT_QUANTUM_FORMATION_THRESHOLD,
            quantum_removal_threshold: DEFAULT_QUANTUM_REMOVAL_THRESHOLD,
            distance_formation_factor: DEFAULT_DISTANCE_FORMATION_FACTOR,
            distance_removal_factor: DEFAULT_DISTANCE_REMOVAL_FACTOR,
        }
    }
}

/// Scene-specific settings (as opposed to application preferences, which are
/// stored separately in the preferences document).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneSettingsDto {
    /// Requested ratio of simulated time to wall-clock time. Independent of
    /// the integration timestep. Must be positive and finite.
    pub requested_speed: f64,
    pub bond_analysis: BondAnalysisSettingsDto,
}

/// One derived bond as recorded in the analysis cache.
///
/// Bonds are identified by their endpoint atom IDs; runtime bond IDs are
/// session state and are deliberately not persisted because bonds are derived
/// data, not authoritative entities.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CachedBondDto {
    /// Endpoint atom IDs. Either order is accepted on read; writers should
    /// use `atom_a < atom_b` for canonical output. They must reference
    /// distinct existing atoms.
    pub atom_a: i64,
    pub atom_b: i64,
    /// Analysis-produced bond order. Must be finite. The physical meaning of
    /// the magnitude depends on the analysis mode and backend; sign is not
    /// constrained by the format because some quantum bond-order analyses
    /// yield slightly negative values near dissociation.
    pub bond_order: f64,
}

/// An invalidatable cache of derived bond analysis.
///
/// # Design decision: cache, never authoritative
///
/// This project persists derived bond analysis **only as an invalidatable
/// cache** (the alternative — omitting it entirely — remains available to
/// writers by simply writing `null`, which is always valid). The cache exists
/// so that a reloaded scene can display prior connectivity immediately while
/// a fresh calculation is pending. It is never authoritative:
///
/// - connectivity and bond orders are *derived, approximate* data in both
///   analysis modes; consumers must label them as such and must never use
///   them as input to chemistry decisions;
/// - strict validity requires `generation` to equal the scene's
///   `calculation_generation` *and* `fingerprint` to match the fingerprint
///   recomputed from the authoritative scene content (atoms, electronic
///   state, method identity and analysis settings). Any mismatch makes the
///   document invalid to ordinary strict readers and to the writer, because a
///   well-behaved writer never persists a stale cache;
/// - even a valid cache must be treated as disposable: consumers may drop it
///   at any time and recompute. The explicit cache-recovering load API uses
///   that fact to discard a semantically defective cache with warnings while
///   keeping every authoritative invariant strict; recovery never makes the
///   defective cache valid and never repairs its content.
///
/// Writers that cannot construct a consistent cache should write `null`
/// rather than a best-effort cache.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BondAnalysisCacheDto {
    /// The calculation generation this analysis corresponds to. Must equal
    /// the scene's `calculation_generation` exactly.
    pub generation: u64,
    /// Identifier of the fingerprint algorithm. This build writes and
    /// accepts [`crate::persistence::fingerprint::FINGERPRINT_ALGORITHM`].
    pub fingerprint_algorithm: String,
    /// Hex-encoded fingerprint of the authoritative content the analysis
    /// was derived from; see
    /// [`crate::persistence::fingerprint::compute_scene_fingerprint`].
    pub fingerprint: String,
    pub bonds: Vec<CachedBondDto>,
}

/// The versioned scene document: the complete authoritative state needed to
/// reconstruct a paused simulation exactly, plus optional derived caches.
///
/// # Pause-on-load semantics
///
/// There is deliberately **no run/pause field** in this schema. Per the
/// binding design decision, loading a scene always yields a *paused*
/// simulation, regardless of whether the simulation was running when saved.
/// Run state is transient scheduling state, not scene content. See
/// [`crate::persistence::LOADED_SCENE_STARTS_PAUSED`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneDto {
    /// Must equal [`SCENE_FORMAT_TAG`].
    pub format: String,
    /// Must equal [`SCENE_SCHEMA_VERSION`] for this build.
    pub schema_version: i64,
    /// Next never-yet-issued atom ID. Must be positive and strictly greater
    /// than every existing atom ID so that future allocations cannot collide
    /// with reloaded stable IDs.
    pub next_atom_id: i64,
    /// Current calculation generation counter: the generation of the
    /// authoritative state being saved. Any edit invalidates in-flight
    /// calculations and increments this counter in the live application.
    pub calculation_generation: u64,
    pub atoms: Vec<AtomDto>,
    pub electronic_state: ElectronicStateDto,
    /// Typed authoritative solvation environment. This field is required in
    /// schema version 3; there is no implicit missing-value default.
    pub solvation: SolvationEnvironmentDto,
    pub random: RandomStateDto,
    pub method: MethodInfoDto,
    /// Elapsed simulation time in femtoseconds. Must be finite and
    /// non-negative. Loading never rewinds it implicitly: the persisted
    /// value *is* the resumed time.
    pub simulation_time_fs: f64,
    /// Fixed integration timestep in femtoseconds. Must be positive and
    /// finite. Default for new scenes: [`DEFAULT_TIMESTEP_FS`].
    pub timestep_fs: f64,
    pub thermostat: ThermostatDto,
    pub settings: SceneSettingsDto,
    /// Optional invalidatable cache of derived bond analysis. Absence is
    /// always valid and simply means connectivity must be recomputed before
    /// display. See [`BondAnalysisCacheDto`] for the cache contract.
    pub bond_analysis_cache: Option<BondAnalysisCacheDto>,
}
