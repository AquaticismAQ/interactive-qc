//! Session aggregate and persistence conversion adapter.
//!
//! # Authority boundaries
//!
//! [`SessionState`] deliberately separates the following kinds of state:
//!
//! * [`ChemicalScene`] owns authoritative atom identity, nuclear identity,
//!   positions in **angstroms**, velocities in **Å/fs**, configured per-atom
//!   input electron/multiplicity metadata, and the total electronic state. The
//!   total electron count and total multiplicity are the only authoritative
//!   electronic state of the combined system; per-atom input values are exact
//!   input bookkeeping, never calculated populations or imposed fragment spins.
//! * [`SimulationController`] owns fixed-step scheduling, playback state and the
//!   committed simulation clock in **femtoseconds**. Loading always constructs a
//!   paused controller with no queued or in-flight calculation work.
//! * The calculation/authoritative-state generation belongs to the session's
//!   edit lifecycle. It is physically stored in the controller so calculation
//!   tokens, invalidation reports and the persisted value cannot diverge.
//! * [`ThermostatSettings`] owns thermostat parameters. Langevin friction is
//!   stored internally in fs⁻¹ but is converted at the persistence boundary in
//!   the file's explicit ps⁻¹ unit.
//! * [`Xoshiro256StarStar`] owns deterministic randomness. The original seed
//!   and exact 256-bit state are persisted so loading continues the same
//!   sequence rather than restarting it.
//! * Bond-analysis mode/thresholds are approximate analysis configuration.
//!   Neither quantum nor distance connectivity is authoritative chemistry.
//! * [`MethodMetadata`] is provenance metadata only. It does not select a
//!   backend, validate scientific supportability, or imply that a calculation
//!   exists. Changing it does not invalidate calculation work or fully
//!   provenanced domain connectivity, but it does invalidate the thin display
//!   cache because method identity is part of that cache's persisted
//!   fingerprint and the display cache cannot prove which method produced it.
//! * [`DisplayConnectivityCache`] is a disposable display cache only. A
//!   persisted cache is **not** injected into the domain connectivity cache:
//!   the file format lacks the provenance/confidence/mode-specific semantics
//!   required for honest domain `DerivedBond` records and permits signed order
//!   scalars that the domain's non-negative `BondOrder` cannot represent. It
//!   may be shown only as cached approximate connectivity while fresh analysis
//!   is pending.
//!
//! Saving persists the explicit display cache when it is generation-current and
//! otherwise writes no cache. A successful quantum-connectivity update in
//! quantum-analysis mode mirrors the exact non-negative quantum order scalar of
//! each currently derived bond into that display-only cache. Mirroring is
//! all-or-nothing: if any derived bond lacks a representable non-negative order,
//! the entire disposable cache is omitted rather than partially fabricated.
//! This is not injection into the domain cache: provenance/confidence remain
//! unavailable in the file cache, and a loaded cache is never promoted to
//! domain connectivity. Distance fallback cannot honestly invent a bond-order
//! scalar and therefore writes no cache. Omitting the cache is always valid and
//! preferred to inventing one.
//!
//! Ordinary strict loading rejects a scene whose persisted cache is internally
//! inconsistent. Because that cache is disposable derived display data,
//! [`load_session_recovering_display_cache`] offers an explicit recovery path:
//! authoritative validation remains strict, a semantically defective cache is
//! dropped before adaptation, and the validation issues are returned as
//! warnings. Recovery never repairs cache content, never promotes it to domain
//! connectivity, and cannot rescue type-malformed JSON or an authoritative
//! scene defect.
//!
//! The internal structural revision and runtime bond IDs are session-lifetime
//! implementation details. Because the persisted display cache is not injected,
//! a loaded scene starts with an empty domain connectivity
//! cache, structure revision zero and `next_bond_id == 1`, even when a display
//! cache was present. This is intentional: runtime bond IDs are never persisted
//! or treated as cross-session identity. By contrast, `next_atom_id` is
//! authoritative stable-ID allocator state and is restored exactly so atom IDs
//! are not reused after deletion.
//!
//! Undo/redo history is session-local and starts empty after every load. Undo
//! never spans a load and never rewinds simulation time. Because the committed
//! simulation clock is monotonic, session-level structural undo/redo is
//! available only while that clock is exactly zero. Once it is nonzero the
//! operation is rejected explicitly and the history is retained rather than
//! silently cleared or reset. Backlog capacity is likewise scheduling policy
//! rather than scene content; loading uses the simulation controller's default
//! [`crate::simulation::BacklogPolicy`]. The
//! fractional step accumulator, queued integration work and measured achieved
//! speed are transient scheduling state and therefore start empty/fresh even
//! though the committed simulation clock is restored exactly.

mod adapter;
mod cache;
mod error;
mod metadata;

#[cfg(test)]
mod tests;

pub use adapter::{
    SessionLoadOutcome, load_session, load_session_recovering_display_cache, save_session,
    scene_dto_to_session, session_to_scene_dto,
};
pub use cache::{DisplayCacheError, DisplayCachedBond, DisplayConnectivityCache};
pub use error::{AdapterError, SessionFileError, SessionIntegrationError, SessionUndoRedoError};
pub use metadata::MethodMetadata;

use crate::domain::{
    AnalysisProvenance, AtomKinematicState, BondAnalysisMode, BondAnalysisThresholds,
    BondObservation, CalculationGeneration, ChemicalScene, CommandOutcome, ConnectivityUpdate,
    CovalentRadiusLookup, DistanceConnectivityReport, DomainCommand, DomainError,
    QuantumBondOrderObservation, QuantumConnectivityReport, UndoRedoDirection, UndoRedoOutcome,
};
use crate::simulation::{
    AuthoritativeEditInvalidation, CalculationToken, IntegratedAtomState, SimulationController,
    StepCommit, ThermostatSettings, Xoshiro256StarStar,
};

/// Result of an authoritative edit routed through the session aggregate.
///
/// The domain outcome describes the atomic edit itself. The invalidation report
/// describes any calculation lifecycle state that became stale and must be
/// cancelled or disregarded by the integration layer.
#[derive(Debug)]
pub struct SessionEditOutcome<T> {
    outcome: T,
    calculation_invalidation: AuthoritativeEditInvalidation,
}

impl<T> SessionEditOutcome<T> {
    fn new(outcome: T, calculation_invalidation: AuthoritativeEditInvalidation) -> Self {
        Self {
            outcome,
            calculation_invalidation,
        }
    }

    /// Domain command/undo outcome.
    pub const fn outcome(&self) -> &T {
        &self.outcome
    }

    /// Calculation invalidation caused by the authoritative edit. Stale jobs
    /// identified here must never be committed against the edited state.
    pub const fn calculation_invalidation(&self) -> &AuthoritativeEditInvalidation {
        &self.calculation_invalidation
    }

    /// Consumes the wrapper and returns the domain outcome.
    pub fn into_outcome(self) -> T {
        self.outcome
    }
}

/// Result of committing one backend-validated velocity-Verlet step to the
/// session aggregate.
#[derive(Debug)]
pub struct SessionIntegrationOutcome {
    step_commit: StepCommit,
    structure_revision: u64,
    calculation_invalidation: AuthoritativeEditInvalidation,
}

impl SessionIntegrationOutcome {
    /// Simulation-time bookkeeping committed by the controller.
    pub const fn step_commit(&self) -> StepCommit {
        self.step_commit
    }

    /// Authoritative structural revision after positions and velocities were replaced.
    pub const fn structure_revision(&self) -> u64 {
        self.structure_revision
    }

    /// Generation transition caused by the authoritative motion update. Any
    /// analysis or asynchronous work keyed to the pre-motion generation is stale.
    pub const fn calculation_invalidation(&self) -> &AuthoritativeEditInvalidation {
        &self.calculation_invalidation
    }
}

/// Complete runtime state needed for one chemical editing/simulation session.
///
/// This type is an aggregate, not a backend or integrator. It does not claim
/// that quantum forces, energies, population analyses or thermostat forces
/// exist. See the module documentation for authority boundaries.
#[derive(Debug)]
pub struct SessionState {
    scene: ChemicalScene,
    controller: SimulationController,
    thermostat: ThermostatSettings,
    rng: Xoshiro256StarStar,
    bond_analysis_mode: BondAnalysisMode,
    bond_analysis_thresholds: BondAnalysisThresholds,
    method_metadata: MethodMetadata,
    display_connectivity_cache: Option<DisplayConnectivityCache>,
}

impl SessionState {
    /// Creates an empty session with deterministic randomness expanded from
    /// `seed`, default control settings, thermostat off, quantum analysis mode,
    /// default hysteresis thresholds and empty method provenance. Integration
    /// should populate real method/data provenance explicitly; this constructor
    /// does not invent it. The controller starts running for a new session,
    /// matching simulation-layer semantics; loaded sessions are different and
    /// always start paused.
    pub fn new(seed: u64) -> Self {
        Self::with_settings(
            seed,
            ThermostatSettings::default(),
            BondAnalysisMode::Quantum,
            BondAnalysisThresholds::default(),
            MethodMetadata::default(),
        )
    }

    /// Creates an empty session with explicit non-scene settings.
    pub fn with_settings(
        seed: u64,
        thermostat: ThermostatSettings,
        bond_analysis_mode: BondAnalysisMode,
        bond_analysis_thresholds: BondAnalysisThresholds,
        method_metadata: MethodMetadata,
    ) -> Self {
        Self {
            scene: ChemicalScene::new(),
            controller: SimulationController::new(),
            thermostat,
            rng: Xoshiro256StarStar::seed_from_u64(seed),
            bond_analysis_mode,
            bond_analysis_thresholds,
            method_metadata,
            display_connectivity_cache: None,
        }
    }

    /// Constructs the aggregate from an already adapted scene DTO. This is
    /// crate-visible so the adapter remains the only code that assembles load
    /// state; callers should use `scene_dto_to_session` or `load_session`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_restored_parts(
        scene: ChemicalScene,
        controller: SimulationController,
        thermostat: ThermostatSettings,
        rng: Xoshiro256StarStar,
        bond_analysis_mode: BondAnalysisMode,
        bond_analysis_thresholds: BondAnalysisThresholds,
        method_metadata: MethodMetadata,
        display_connectivity_cache: Option<DisplayConnectivityCache>,
    ) -> Self {
        Self {
            scene,
            controller,
            thermostat,
            rng,
            bond_analysis_mode,
            bond_analysis_thresholds,
            method_metadata,
            display_connectivity_cache,
        }
    }

    /// Authoritative chemical scene. No mutable accessor is exposed because
    /// authoritative edits must invalidate calculations and the display cache;
    /// use [`Self::apply_command`], [`Self::undo`] and [`Self::redo`] instead.
    pub const fn scene(&self) -> &ChemicalScene {
        &self.scene
    }

    /// Fixed-step simulation controller.
    pub const fn controller(&self) -> &SimulationController {
        &self.controller
    }

    /// Mutable scheduling/control access. Control methods do not mutate
    /// authoritative chemistry. If integration code explicitly calls the
    /// controller's authoritative-edit invalidation method, cached display
    /// connectivity will simply fail the generation check and be omitted from
    /// later saves; authoritative chemical edits should nevertheless be routed
    /// through this aggregate so the cache is cleared immediately.
    pub fn controller_mut(&mut self) -> &mut SimulationController {
        &mut self.controller
    }

    /// Thermostat settings. Langevin settings parameterize the production
    /// backend-worker integration plan; they are still not evidence of
    /// thermodynamic equilibrium or scientific validation.
    pub const fn thermostat(&self) -> ThermostatSettings {
        self.thermostat
    }

    /// Replaces thermostat settings and invalidates any in-flight or ready
    /// calculation. Thermostat parameters do not change the electronic-structure
    /// input, but they are part of the dynamics plan under which forces are
    /// integrated. Reusing work started under older settings would falsely
    /// report a commit under the newly displayed settings. The shared generation
    /// invalidation is conservative: it can make connectivity/analysis evidence
    /// stale even though the electronic input itself did not change, but it never
    /// permits a stale dynamics commit.
    ///
    /// The returned invalidation report has the same meaning as for an
    /// authoritative edit: integration code must cancel/disregard any worker it
    /// names. Accepted uncommitted simulation time is preserved.
    pub fn set_thermostat(
        &mut self,
        thermostat: ThermostatSettings,
    ) -> AuthoritativeEditInvalidation {
        self.thermostat = thermostat;
        self.controller
            .invalidate_calculation_for_authoritative_edit()
    }

    /// Deterministic random generator.
    pub const fn rng(&self) -> &Xoshiro256StarStar {
        &self.rng
    }

    /// Mutable random generator access for initial-velocity sampling and for
    /// commit-gated adoption of a pre-sampled Langevin RNG candidate. Persisting
    /// the resulting exact state is intentional.
    pub fn rng_mut(&mut self) -> &mut Xoshiro256StarStar {
        &mut self.rng
    }

    /// Active approximate bond-analysis mode.
    pub const fn bond_analysis_mode(&self) -> BondAnalysisMode {
        self.bond_analysis_mode
    }

    /// Active hysteresis thresholds for approximate bond analysis.
    pub const fn bond_analysis_thresholds(&self) -> BondAnalysisThresholds {
        self.bond_analysis_thresholds
    }

    /// Method/backend/data provenance metadata. This is descriptive only and
    /// is not evidence that a backend calculation exists.
    pub const fn method_metadata(&self) -> &MethodMetadata {
        &self.method_metadata
    }

    /// Current calculation/authoritative-state generation. The value is owned
    /// by the simulation controller so force-calculation tokens and persisted
    /// generation cannot diverge.
    pub const fn calculation_generation(&self) -> u64 {
        self.controller.authoritative_generation()
    }

    /// Display-only connectivity cache retained from a load or explicitly
    /// installed by integration code. Inspect freshness with
    /// [`Self::display_connectivity_cache_is_current`] and always label it as
    /// approximate cached analysis rather than authoritative chemistry.
    pub fn display_connectivity_cache(&self) -> Option<&DisplayConnectivityCache> {
        self.display_connectivity_cache.as_ref()
    }

    /// True when the optional display cache generation matches the current
    /// authoritative calculation generation. Even then the cache is display
    /// only; a mismatch means it must not be presented as current.
    pub fn display_connectivity_cache_is_current(&self) -> bool {
        self.display_connectivity_cache
            .as_ref()
            .is_some_and(|cache| cache.generation() == self.calculation_generation())
    }

    /// Drops the display-only cache. Fresh analysis should be committed to the
    /// domain connectivity cache through the update methods below rather than
    /// by editing this cache into an authoritative role.
    pub fn clear_display_connectivity_cache(&mut self) {
        self.display_connectivity_cache = None;
    }

    /// Installs a current display-only cache after checking endpoint existence
    /// and generation freshness. The cache type does not carry method
    /// provenance, so callers may install only a cache they know was derived
    /// for the session's current method metadata and analysis settings. This
    /// does not inject connectivity into the authoritative domain scene and
    /// does not make the cache authoritative.
    pub fn set_display_connectivity_cache(
        &mut self,
        cache: DisplayConnectivityCache,
    ) -> Result<(), DisplayCacheError> {
        let current_generation = self.calculation_generation();
        if cache.generation() != current_generation {
            return Err(DisplayCacheError::StaleGeneration {
                cache_generation: cache.generation(),
                current_generation,
            });
        }
        for bond in cache.bonds() {
            for endpoint in [bond.endpoints().first(), bond.endpoints().second()] {
                if self.scene.atom(endpoint).is_none() {
                    return Err(DisplayCacheError::MissingAtom { id: endpoint });
                }
            }
        }
        self.display_connectivity_cache = Some(cache);
        Ok(())
    }

    /// Applies an authoritative domain command atomically, invalidates stale
    /// calculation work, and drops the display-only connectivity cache.
    pub fn apply_command(
        &mut self,
        command: DomainCommand,
    ) -> Result<SessionEditOutcome<CommandOutcome>, DomainError> {
        let outcome = self.scene.apply_command(command)?;
        let calculation_invalidation = self.invalidate_for_authoritative_edit();
        Ok(SessionEditOutcome::new(outcome, calculation_invalidation))
    }

    /// Applies one fully validated velocity-Verlet result and commits the
    /// corresponding simulation-time bookkeeping.
    ///
    /// The integrator output type is deliberately required instead of raw
    /// vectors: callers cannot use this path to fabricate positions or
    /// velocities without passing through the validation and arithmetic checks
    /// of the integration kernel. The scene is cloned for domain validation
    /// first and the controller commit is performed before the clone is
    /// installed. If either step fails, neither the live scene nor the
    /// controller has been mutated, preserving one consistent boundary.
    ///
    /// This is dynamics rather than a user edit: it is not recorded in undo/redo
    /// history. Because positions are authoritative state, success advances the
    /// structural revision once and then advances the calculation generation so
    /// connectivity and asynchronous results keyed to the pre-motion state are
    /// stale. The stepped calculation itself has already moved to idle in the
    /// controller before generation invalidation and therefore is not reported
    /// as cancelled work.
    pub fn commit_integrated_step(
        &mut self,
        token: CalculationToken,
        states: &[IntegratedAtomState],
    ) -> Result<SessionIntegrationOutcome, SessionIntegrationError> {
        let mut integrated_scene = self.scene.clone();
        let domain_states = states
            .iter()
            .map(|state| {
                AtomKinematicState::new(state.atom_id(), state.position(), state.velocity())
            })
            .collect::<Vec<_>>();
        let structure_revision = integrated_scene.apply_integrated_state(&domain_states)?;

        let step_commit = self.controller.commit_integrated_step(token)?;
        self.scene = integrated_scene;
        let calculation_invalidation = self.invalidate_for_authoritative_edit();

        Ok(SessionIntegrationOutcome {
            step_commit,
            structure_revision,
            calculation_invalidation,
        })
    }

    /// Commits exact bookkeeping for a scene containing no atoms.
    ///
    /// A zero-atom system has no nuclear degrees of freedom and therefore needs
    /// no backend force evaluation or scene mutation. Only controller time
    /// bookkeeping is committed. Structural revision and calculation generation
    /// deliberately do not advance because no authoritative state changed.
    pub fn commit_zero_atom_step(
        &mut self,
        token: CalculationToken,
    ) -> Result<StepCommit, SessionIntegrationError> {
        let atom_count = self.scene.atom_count();
        if atom_count != 0 {
            return Err(SessionIntegrationError::NonEmptyScene { atom_count });
        }
        Ok(self.controller.commit_integrated_step(token)?)
    }

    /// Applies undo as a new edit while the committed simulation clock is
    /// exactly zero. Calculation invalidation is required because authoritative
    /// positions/electronic input can change.
    ///
    /// Once committed simulation time is nonzero this operation is unavailable:
    /// undo cannot rewind the monotonic clock, and applying an old structural
    /// state at the later time would mix incompatible time coordinates. An
    /// empty undo stack retains the existing domain no-history error; when
    /// structural history exists, the time gate is checked before any mutation.
    /// Rejection is explicit and leaves the scene, controller, calculation
    /// generation and both undo/redo stacks unchanged.
    pub fn undo(&mut self) -> Result<SessionEditOutcome<UndoRedoOutcome>, SessionUndoRedoError> {
        if !self.scene.can_undo() {
            return Err(DomainError::NoUndoHistory.into());
        }
        self.ensure_structural_history_at_zero_time(UndoRedoDirection::Undo)?;
        let outcome = self.scene.undo()?;
        let calculation_invalidation = self.invalidate_for_authoritative_edit();
        Ok(SessionEditOutcome::new(outcome, calculation_invalidation))
    }

    /// Applies redo as a new edit while the committed simulation clock is
    /// exactly zero. Like undo, this invalidates calculations and never rewinds
    /// simulation time.
    ///
    /// At nonzero committed simulation time an existing redo stack is retained
    /// without mutation and the operation fails explicitly with
    /// [`SessionUndoRedoError::UnavailableAtNonzeroSimulationTime`]. An empty
    /// redo stack retains the existing domain no-history error independent of
    /// the time gate.
    pub fn redo(&mut self) -> Result<SessionEditOutcome<UndoRedoOutcome>, SessionUndoRedoError> {
        if !self.scene.can_redo() {
            return Err(DomainError::NoRedoHistory.into());
        }
        self.ensure_structural_history_at_zero_time(UndoRedoDirection::Redo)?;
        let outcome = self.scene.redo()?;
        let calculation_invalidation = self.invalidate_for_authoritative_edit();
        Ok(SessionEditOutcome::new(outcome, calculation_invalidation))
    }

    /// Changes descriptive method provenance metadata. Returns `true` when the
    /// value actually changed.
    ///
    /// Provenance records which backend/method/data produced or accompanied
    /// state; it is not itself an authoritative scientific input. Updating it
    /// therefore must not invalidate calculation work, advance the authoritative
    /// generation, or discard connectivity evidence. The disposable display
    /// cache is not connectivity evidence, however: method identity is part of
    /// the persisted cache fingerprint, while the thin in-memory display cache
    /// does not retain enough provenance to prove that its entries were derived
    /// under the new metadata. A real metadata change therefore drops that
    /// cache conservatively so a save before fresh connectivity analysis cannot
    /// re-fingerprint stale display connectivity as current. Fully provenanced
    /// domain connectivity is retained. Callers remain responsible for treating
    /// a change as dirty persisted state.
    pub fn set_method_metadata(&mut self, metadata: MethodMetadata) -> bool {
        if self.method_metadata == metadata {
            return false;
        }
        self.method_metadata = metadata;
        self.clear_display_connectivity_cache();
        true
    }

    /// Changes bond-analysis mode and thresholds together. Returns `true` when
    /// either value actually changed.
    ///
    /// Analysis settings parameterize derived connectivity, but they are not
    /// authoritative positions/electronic input and are not inputs to backend
    /// force evaluation. A real change therefore drops the display-only cache
    /// and relies on mode/threshold metadata in the domain cache for freshness;
    /// it must not invalidate force calculations, clear held failures, or
    /// advance the authoritative calculation generation.
    pub fn set_bond_analysis_configuration(
        &mut self,
        mode: BondAnalysisMode,
        thresholds: BondAnalysisThresholds,
    ) -> bool {
        if self.bond_analysis_mode == mode && self.bond_analysis_thresholds == thresholds {
            return false;
        }
        self.bond_analysis_mode = mode;
        self.bond_analysis_thresholds = thresholds;
        self.clear_display_connectivity_cache();
        true
    }

    /// Changes only the approximate analysis mode.
    pub fn set_bond_analysis_mode(&mut self, mode: BondAnalysisMode) -> bool {
        let thresholds = self.bond_analysis_thresholds;
        self.set_bond_analysis_configuration(mode, thresholds)
    }

    /// Changes only the hysteresis thresholds.
    pub fn set_bond_analysis_thresholds(&mut self, thresholds: BondAnalysisThresholds) -> bool {
        let mode = self.bond_analysis_mode;
        self.set_bond_analysis_configuration(mode, thresholds)
    }

    /// Replaces the domain derived-connectivity cache with caller-supplied,
    /// fully provenanced observations and drops the display-only load cache.
    /// This method does not compute chemistry; see the domain API for the
    /// provenance contract.
    pub fn replace_derived_connectivity<I>(
        &mut self,
        mode: BondAnalysisMode,
        generation: CalculationGeneration,
        provenance: AnalysisProvenance,
        observations: I,
    ) -> Result<ConnectivityUpdate, DomainError>
    where
        I: IntoIterator<Item = BondObservation>,
    {
        let update = self.scene.replace_derived_connectivity(
            mode,
            generation,
            &self.bond_analysis_thresholds,
            provenance,
            observations,
        )?;
        self.clear_display_connectivity_cache();
        Ok(update)
    }

    /// Runs the explicitly approximate distance-connectivity update using this
    /// session's thresholds, then drops the display-only load cache on success.
    pub fn update_distance_connectivity<L>(
        &mut self,
        lookup: &L,
        generation: CalculationGeneration,
        provenance: AnalysisProvenance,
    ) -> Result<DistanceConnectivityReport, DomainError>
    where
        L: CovalentRadiusLookup + ?Sized,
    {
        let thresholds = self.bond_analysis_thresholds;
        let report =
            self.scene
                .update_distance_connectivity(lookup, generation, &thresholds, provenance)?;
        self.clear_display_connectivity_cache();
        Ok(report)
    }

    /// Applies externally supplied quantum bond-order observations using this
    /// session's thresholds, then drops the display-only load cache on success.
    /// The observations must come from a real backend or test double; they are
    /// never fabricated here.
    pub fn update_quantum_connectivity<I>(
        &mut self,
        observations: I,
        generation: CalculationGeneration,
        provenance: AnalysisProvenance,
    ) -> Result<QuantumConnectivityReport, DomainError>
    where
        I: IntoIterator<Item = QuantumBondOrderObservation>,
    {
        let thresholds = self.bond_analysis_thresholds;
        let report = self.scene.update_quantum_connectivity(
            observations,
            generation,
            &thresholds,
            provenance,
        )?;
        self.clear_display_connectivity_cache();

        // Quantum connectivity is the one mode whose persisted display scalar
        // has an exact meaning: the non-negative backend-supplied bond order
        // already stored on each derived bond. Mirror only when the session is
        // actually configured for quantum analysis, only for the session's
        // current generation, and only when every derived bond can be
        // represented honestly. Any representation failure simply omits the
        // disposable cache; it never weakens or fabricates domain connectivity.
        if self.bond_analysis_mode == BondAnalysisMode::Quantum
            && generation == CalculationGeneration(self.calculation_generation())
        {
            let display_bonds = self
                .scene
                .derived_connectivity()
                .bonds()
                .map(|bond| {
                    bond.order().and_then(|order| {
                        DisplayCachedBond::new(bond.endpoints(), order.value()).ok()
                    })
                })
                .collect::<Option<Vec<_>>>();
            if let Some(display_bonds) = display_bonds
                && let Ok(cache) = DisplayConnectivityCache::new(generation.0, display_bonds)
            {
                let _ = self.set_display_connectivity_cache(cache);
            }
        }
        Ok(report)
    }

    /// Enforces the session-level time boundary for structural history.
    ///
    /// The comparison is deliberately exact: controller time is a non-negative
    /// finite femtosecond coordinate, and any nonzero committed step — even a
    /// very small one — means undo/redo can no longer represent a state at the
    /// current time coordinate. This check performs no mutation.
    fn ensure_structural_history_at_zero_time(
        &self,
        direction: UndoRedoDirection,
    ) -> Result<(), SessionUndoRedoError> {
        let simulation_time = self.controller.simulation_time();
        if simulation_time.as_f64() == 0.0 {
            Ok(())
        } else {
            Err(SessionUndoRedoError::UnavailableAtNonzeroSimulationTime {
                direction,
                simulation_time,
            })
        }
    }

    /// Common invalidation path for edits to authoritative inputs or analysis
    /// configuration. The domain connectivity cache keeps its own structural
    /// staleness metadata; the separate display cache cannot express that
    /// provenance honestly and is therefore dropped instead.
    fn invalidate_for_authoritative_edit(&mut self) -> AuthoritativeEditInvalidation {
        self.display_connectivity_cache = None;
        self.controller
            .invalidate_calculation_for_authoritative_edit()
    }
}

impl Default for SessionState {
    /// Creates an empty session with seed zero. This is deterministic, not a
    /// source of entropy; applications that need a varying seed must choose and
    /// record one explicitly.
    fn default() -> Self {
        Self::new(0)
    }
}
