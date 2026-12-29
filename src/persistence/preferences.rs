//! Application preferences DTO — stored separately from scenes.
//!
//! Per the design document, visualization, panel, backend-selection and xTB
//! execution preferences persist *separately from scene state*: they live in
//! their own versioned JSON document and never participate in scene validation,
//! scene fingerprinting, or the bond-analysis cache. Changing a preference must
//! never mutate chemistry, and nothing in this document describes chemistry.
//!
//! Preferences are non-critical application state: if the file is missing or
//! rejected, the application is expected to fall back to defaults and keep
//! running. That fallback is application policy implemented outside this
//! module; this module only provides the strict parse/validate/serialize
//! pipeline so corruption is never silently reinterpreted.

use serde::{Deserialize, Serialize};

/// Value of the top-level `format` field identifying a preferences document.
pub const PREFERENCES_FORMAT_TAG: &str = "interactive-qc-preferences";

/// The preferences schema version this build writes. Version 2 added the
/// `quantum_backend` field, version 3 added the explicit xTB electronic
/// temperature override, and version 4 adds the `show_bond_orders` display
/// toggle. Version 5 adds the startup notice preference. Versions 1 through 4
/// are still read and migrated on load
/// (see [`crate::persistence::io`]).
pub const PREFERENCES_SCHEMA_VERSION: i64 = 5;

pub(crate) const PREFERENCES_SCHEMA_VERSION_V4: i64 = 4;

/// The original preferences schema version. Version 1 predates backend
/// selection entirely and is accepted on load only so it can be migrated
/// honestly. It is never written.
pub(crate) const PREFERENCES_SCHEMA_VERSION_V1: i64 = 1;

/// Preferences schema version 2. Version 2 has the same shape as version 3
/// minus `xtb_electronic_temperature_override_kelvin` and is accepted on load
/// only so it can be migrated honestly. It is never written.
pub(crate) const PREFERENCES_SCHEMA_VERSION_V2: i64 = 2;

/// Preferences schema version 3. Version 3 has the same shape as version 4
/// minus the display `show_bond_orders` toggle and is accepted on load only so
/// it can be migrated honestly. It is never written.
pub(crate) const PREFERENCES_SCHEMA_VERSION_V3: i64 = 3;

/// Canonical lowercase identifier of the PySCF quantum backend. PySCF is the
/// initial default per the owner's decision to evaluate it first.
pub const QUANTUM_BACKEND_PYSCF: &str = "pyscf";

/// Canonical lowercase identifier of the xTB quantum backend.
pub const QUANTUM_BACKEND_XTB: &str = "xtb";

/// Canonical lowercase identifier of the in-process tblite backend.
/// Recognition is unconditional. Native-library availability and scientific
/// validation are separate probe/runtime concerns rather than persistence
/// normalization concerns.
pub const QUANTUM_BACKEND_TBLITE: &str = "tblite";

/// The backend recorded for a fresh install — and the only honest value a
/// version-1 document can migrate to, since version 1 could not record any
/// backend choice and PySCF is the documented initial default.
pub const DEFAULT_QUANTUM_BACKEND: &str = QUANTUM_BACKEND_PYSCF;

/// Every backend identifier this build recognizes in the `quantum_backend`
/// preference, in canonical lowercase. Anything else — including differently
/// cased or padded spellings — is validation-rejected rather than normalized,
/// because silently rewriting a hand-edited file would hide user mistakes.
pub const VALID_QUANTUM_BACKENDS: [&str; 3] = [
    QUANTUM_BACKEND_PYSCF,
    QUANTUM_BACKEND_XTB,
    QUANTUM_BACKEND_TBLITE,
];

/// Bottom-bar visualization toggles. These control rendering only; they
/// never change chemistry and never affect the derived bond analysis itself.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DisplayPreferencesDto {
    /// Whether derived bonds are drawn. Hidden bonds are not absent bonds;
    /// consumers must keep that distinction visible in the legend.
    pub show_bonds: bool,
    /// Whether current quantum-derived bonds use the fixed illustrative
    /// bond-order color ramp. Distance-fallback and order-less display cache
    /// geometry remains neutral; this is presentation-only and never changes
    /// analysis or authoritative chemistry.
    pub color_bonds: bool,
    /// Whether numeric bond-order labels are drawn at bond midpoints. Only
    /// current quantum-mode connectivity carries an order worth labeling;
    /// this is presentation-only and never changes analysis or authoritative
    /// chemistry.
    pub show_bond_orders: bool,
    /// Whether per-atom labels are drawn.
    pub show_atom_labels: bool,
    /// Whether charge labels are drawn.
    pub show_charge_labels: bool,
}

impl Default for DisplayPreferencesDto {
    fn default() -> Self {
        Self {
            show_bonds: true,
            color_bonds: false,
            show_bond_orders: false,
            show_atom_labels: false,
            show_charge_labels: false,
        }
    }
}

/// Versioned application preferences document.
///
/// Deserialization is custom for one strictness reason: serde treats a missing
/// `Option<T>` field as `None`, but since schema version 3 the xTB temperature
/// key itself is required. Only an explicit JSON `null` means "no `--etemp`
/// flag"; a missing key is structural corruption and must not silently acquire
/// that meaning.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AppPreferencesDto {
    /// Must equal [`PREFERENCES_FORMAT_TAG`].
    pub format: String,
    /// Must equal [`PREFERENCES_SCHEMA_VERSION`] for this build.
    pub schema_version: i64,
    /// Whether the periodic-table panel is open.
    pub periodic_table_panel_open: bool,
    /// Whether the inspector panel is open.
    pub inspector_panel_open: bool,
    /// Whether the dismissible empty-scene guidance has been dismissed.
    pub guidance_dismissed: bool,
    /// Whether the startup notice is hidden on subsequent launches.
    pub startup_notice_dismissed: bool,
    /// The quantum chemistry backend the user has selected, as a canonical
    /// lowercase identifier — one of [`VALID_QUANTUM_BACKENDS`]. This is a
    /// stored *preference* only: per the design decision, switching backends
    /// requires an application restart, and which backend the running process
    /// actually uses is runtime state owned by the integration layer. Nothing
    /// in this module constructs backends or interprets the value beyond
    /// validating it against the known identifiers.
    pub quantum_backend: String,
    /// Optional explicit xTB electronic temperature override in kelvin.
    ///
    /// `None` means the xTB adapter's historical invocation is preserved and
    /// no `--etemp` flag is supplied, so the pinned executable's documented
    /// 300 K default is the effective value without adapter-imposed explicit
    /// provenance. `Some(value)` means exactly that finite positive kelvin
    /// value is passed as `--etemp` when the native xTB backend is constructed
    /// at application startup. This is xTB-specific execution configuration,
    /// not scene chemistry; it is ignored by other backend families.
    pub xtb_electronic_temperature_override_kelvin: Option<f64>,
    pub display: DisplayPreferencesDto,
}

/// Strictly converts the raw JSON value of the required xTB temperature key
/// into its exact provenance meaning. `serde_json::Value` is not optional in
/// the deserializing struct, so serde itself enforces that the key exists;
/// conversion here then admits exactly null or a JSON number — strings,
/// booleans, arrays and objects remain malformed input. This conversion is
/// shared by the current schema and the version-3 legacy migration shape,
/// which carried the key with identical semantics.
pub(crate) fn xtb_temperature_from_json_value(
    raw: serde_json::Value,
) -> Result<Option<f64>, String> {
    match raw {
        serde_json::Value::Null => Ok(None),
        serde_json::Value::Number(number) => number.as_f64().map(Some).ok_or_else(|| {
            "xtb_electronic_temperature_override_kelvin is not representable as a finite f64"
                .to_owned()
        }),
        other => Err(format!(
            "xtb_electronic_temperature_override_kelvin must be null or a JSON number, got {other}"
        )),
    }
}

impl<'de> Deserialize<'de> for AppPreferencesDto {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        // `serde_json::Value` is not optional, so serde itself enforces that
        // the key exists. Conversion then admits exactly null or a JSON number;
        // strings, booleans, arrays and objects remain malformed input.
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawAppPreferencesDto {
            format: String,
            schema_version: i64,
            periodic_table_panel_open: bool,
            inspector_panel_open: bool,
            guidance_dismissed: bool,
            startup_notice_dismissed: bool,
            quantum_backend: String,
            xtb_electronic_temperature_override_kelvin: serde_json::Value,
            display: DisplayPreferencesDto,
        }

        let raw = RawAppPreferencesDto::deserialize(deserializer)?;
        let xtb_temperature =
            xtb_temperature_from_json_value(raw.xtb_electronic_temperature_override_kelvin)
                .map_err(serde::de::Error::custom)?;
        Ok(Self {
            format: raw.format,
            schema_version: raw.schema_version,
            periodic_table_panel_open: raw.periodic_table_panel_open,
            inspector_panel_open: raw.inspector_panel_open,
            guidance_dismissed: raw.guidance_dismissed,
            startup_notice_dismissed: raw.startup_notice_dismissed,
            quantum_backend: raw.quantum_backend,
            xtb_electronic_temperature_override_kelvin: xtb_temperature,
            display: raw.display,
        })
    }
}

impl AppPreferencesDto {
    /// A fresh preferences document with the documented default values.
    pub fn new_defaults() -> Self {
        Self {
            format: PREFERENCES_FORMAT_TAG.to_owned(),
            schema_version: PREFERENCES_SCHEMA_VERSION,
            periodic_table_panel_open: true,
            inspector_panel_open: true,
            guidance_dismissed: false,
            startup_notice_dismissed: false,
            quantum_backend: DEFAULT_QUANTUM_BACKEND.to_owned(),
            xtb_electronic_temperature_override_kelvin: None,
            display: DisplayPreferencesDto::default(),
        }
    }
}
