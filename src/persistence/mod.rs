//! Versioned scene and application-preference persistence.
//!
//! This module implements phase-6 persistence as a **self-contained
//! DTO/validation layer**: it deliberately does not depend on `crate::domain`
//! or any other crate module, because those modules are being built
//! concurrently. Conversion adapters between these DTOs and authoritative
//! domain types are written later, outside this module. Everything here uses
//! only `serde`, `serde_json`, `thiserror` and `std`.
//!
//! # Documents
//!
//! Two independent, versioned, human-readable JSON document kinds:
//!
//! - **Scene** ([`SceneDto`], tag `interactive-qc-scene`): the complete
//!   authoritative state needed to reconstruct a simulation exactly — stable
//!   atom IDs, nuclear identities (proton count Z and neutron count N; mass
//!   number A = Z + N is derived and not stored), positions, velocities, the
//!   total electron count and total multiplicity of the combined system, the
//!   random seed *and* the explicit generator state, the typed solvation
//!   environment (explicit gas phase or a closed implicit model/solvent pair;
//!   schema version 3, with version-2 files migrated to explicit gas phase on
//!   load), method/data version provenance, simulation time, timestep,
//!   thermostat settings and scene settings (requested speed, bond-analysis
//!   hysteresis thresholds).
//! - **Preferences** ([`AppPreferencesDto`], tag `interactive-qc-preferences`):
//!   display and panel preferences plus the selected quantum backend and xTB
//!   electronic-temperature execution configuration, kept strictly separate
//!   from scene state per the design document. Changing them never mutates
//!   chemistry. The backend preference is a stored
//!   selection only — applying it requires an application restart, and which
//!   backend the running process actually uses is runtime state outside this
//!   module. Preferences schema version 2 introduced the backend field,
//!   schema version 3 added the explicit xTB electronic-temperature override,
//!   and schema version 4 adds the `show_bond_orders` display toggle;
//!   schema version 5 adds the startup notice preference; versions 1 through 4
//!   are migrated on load (see
//!   [`io`]).
//!
//! Per the binding decisions, nuclei and the **total** electronic state are
//! authoritative. Schema version 2 also stores each atom's configured input
//! electron count and input fragment multiplicity, but those values are
//! clearly labeled input metadata: they exist so configured edits and
//! delete-after-load charge bookkeeping can be reproduced exactly. They are
//! not calculated partial electron populations, not a conserved
//! post-relaxation distribution, and not imposed fragment spins. The total
//! electron count and total multiplicity remain the sole authoritative
//! electronic state of the combined system. The per-atom input electron
//! counts are nevertheless required to sum to the authoritative total;
//! otherwise the file contradicts itself and is invalid.
//!
//! # Derived bond analysis: invalidatable cache, never authoritative
//!
//! The chosen design — explicit per the implementation-plan mandate — is that
//! derived bond analysis is **stored only as an invalidatable cache**
//! ([`BondAnalysisCacheDto`]), and writers may always omit it (`null`). It is
//! never authoritative, in both directions:
//!
//! - it carries no chemical truth even when valid — both analysis modes are
//!   approximations, and consumers must label them as such;
//! - it is only file-consistent when its generation equals the scene's
//!   calculation generation *and* its fingerprint matches the authoritative
//!   content recomputed at load time ([`compute_scene_fingerprint`]). Any
//!   mismatch invalidates the document for ordinary strict readers and for the
//!   writer, because a correct writer never persists a stale cache. Consumers
//!   may drop even a valid cache at any time and recompute. Because the cache
//!   is disposable derived data, the explicit
//!   [`parse_scene_recovering_display_cache`] /
//!   [`load_scene_file_recovering_display_cache`] integration path may discard
//!   a semantically defective cache with warnings; this does
//!   not weaken authoritative validation, repair the cache, or make type-malformed
//!   JSON loadable.
//!
//! # Validation before replacement
//!
//! [`validate_scene`] runs before any load result may replace live state, and
//! also before any write, so corrupt documents can neither enter nor be
//! produced by the application. It rejects: malformed/truncated JSON, wrong
//! document kinds, unsupported schema versions, duplicate or invalid atom
//! IDs, dangling atom references, non-finite numbers, negative counts,
//! invalid per-atom input fragment multiplicities, mismatches between the
//! per-atom input electron-count sum and the authoritative total, impossible
//! total electron-count/multiplicity combinations, non-positive timesteps,
//! bad thermostat friction/temperature, hysteresis thresholds with invalid
//! signs or ordering, missing generator state, inconsistent version
//! provenance, and cache generation/fingerprint inconsistency. All problems
//! are collected and returned as structured, actionable [`ValidationIssue`]s;
//! nothing here panics on hostile input. Validation reports these
//! contradictions; it never silently reconciles them by inventing or
//! redistributing electron input.
//!
//! What validation deliberately does **not** cover: scientific
//! supportability. Whether an element exists in the reference data, whether a
//! backend supports a species/charge/multiplicity combination, and whether an
//! isotope is known are domain/data/backend questions that this layer never
//! fakes. This module neither selects nor implies a backend.
//!
//! # Atomic saves and safe loads
//!
//! Saving writes a temporary file in the target directory, syncs it, then
//! uses the platform's rename/replacement operation. Handled failures before
//! or during replacement preserve the existing file and remove the owned
//! temporary file best-effort. A process crash or power loss cannot run that
//! cleanup and may leave a temporary file behind; durability of the rename
//! itself depends on the platform and filesystem rather than on a claim this
//! module can fake. Loading parses into a temporary validated DTO and mutates
//! nothing, so failed loads inherently preserve the current scene. See [`io`]
//! for the precise pipelines and their documented durability caveats.
//!
//! # Pause-on-load
//!
//! Per the binding design decision, **loading a scene always yields a paused
//! simulation**, regardless of whether it was running when saved. The scene
//! schema therefore contains no run-state field, and the constant
//! [`LOADED_SCENE_STARTS_PAUSED`] represents the contract in code for
//! consumers and tests.
//!
//! # What is deliberately not persisted
//!
//! The following are runtime/session state and are intentionally absent from
//! both documents. Integration code must treat them accordingly:
//!
//! - **Run/pause state** — always paused after load (above).
//! - **Undo/redo history** — command history is session state; a loaded
//!   scene starts with empty history. Undo never spans a load, and history
//!   behavior after simulation advancement is a domain concern.
//! - **In-flight calculations** — a loaded scene has no pending jobs; any
//!   calculation the consumer needs must be re-requested. This is also why
//!   even a valid analysis cache must be recomputed lazily rather than
//!   trusted long-term.
//! - **Selection/focus, camera pose, hit-testing state** — interaction
//!   state, not chemistry. (Panel/display *preferences* are persisted, but
//!   in the preferences document only.)
//! - **Calculated per-atom electron populations or imposed fragment spins** —
//!   the schema stores configured input electron counts and input fragment
//!   multiplicities only as user/input metadata. It has no fields that claim
//!   backend-calculated post-relaxation populations or physically imposed
//!   fragment spins; the total electron count and total multiplicity are the
//!   persisted authoritative electronic state.
//! - **Runtime bond IDs** — bonds are derived; only their endpoint atom IDs
//!   appear, inside the invalidatable cache.

pub mod error;
pub mod fingerprint;
pub mod io;
pub mod preferences;
pub mod scene;
pub mod validate;

#[cfg(test)]
mod tests;

pub use error::{FormatError, PersistenceError};
pub use fingerprint::{FINGERPRINT_ALGORITHM, compute_scene_fingerprint, format_fingerprint};
pub use io::{
    SceneDocumentOutcome, load_preferences_file, load_scene_file,
    load_scene_file_recovering_display_cache, parse_preferences, parse_scene,
    parse_scene_recovering_display_cache, save_preferences_file, save_scene_file,
    serialize_preferences, serialize_scene, write_text_atomic,
};
pub use preferences::{
    AppPreferencesDto, DEFAULT_QUANTUM_BACKEND, DisplayPreferencesDto, PREFERENCES_FORMAT_TAG,
    PREFERENCES_SCHEMA_VERSION, QUANTUM_BACKEND_PYSCF, QUANTUM_BACKEND_TBLITE, QUANTUM_BACKEND_XTB,
    VALID_QUANTUM_BACKENDS,
};
pub use scene::{
    AtomDto, BondAnalysisCacheDto, BondAnalysisModeDto, BondAnalysisSettingsDto, CachedBondDto,
    CanonicalSolventDto, DEFAULT_DISTANCE_FORMATION_FACTOR, DEFAULT_DISTANCE_REMOVAL_FACTOR,
    DEFAULT_LANGEVIN_FRICTION_INVERSE_PS, DEFAULT_LANGEVIN_TEMPERATURE_KELVIN,
    DEFAULT_QUANTUM_FORMATION_THRESHOLD, DEFAULT_QUANTUM_REMOVAL_THRESHOLD, DEFAULT_TIMESTEP_FS,
    ElectronicStateDto, GeneratorStateDto, ImplicitSolvationDto, ImplicitSolvationModelDto,
    LangevinSettingsDto, MethodInfoDto, RandomStateDto, SCENE_FORMAT_TAG, SCENE_SCHEMA_VERSION,
    SceneDto, SceneSettingsDto, SolvationEnvironmentDto, ThermostatDto, Vec3Dto,
};
pub use validate::{
    ValidationErrors, ValidationIssue, ValidationIssueKind, validate_preferences, validate_scene,
    validate_scene_authoritative, validate_scene_cache,
};

/// Contract constant: a scene loaded through this module is always applied in
/// the paused state. The schema has no run-state field because run/pause is
/// transient scheduling state, not scene content; this constant exists so the
/// pause-on-load decision is explicit, grep-able and testable rather than
/// implicit in UI code.
pub const LOADED_SCENE_STARTS_PAUSED: bool = true;
