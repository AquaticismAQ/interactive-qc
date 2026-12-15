//! Shared Bevy resources for viewport interaction state.
//!
//! This module is an adapter layer: it owns no chemistry, no renderer picking
//! backend, and no replacement input/camera logic.  Camera movement, input
//! thresholds, focus rules and placement cancellation remain in
//! [`crate::interaction`].  The resources here make those backend-independent
//! state machines available to Bevy systems and keep authoritative session
//! access explicit.
//!
//! Positions exchanged with [`ViewportInteraction`] are physical pixels with
//! positive Y downward.  World geometry uses the presentation contract of
//! exactly one angstrom per Bevy world unit.

use crate::i18n::{tr, tr_args};
use std::collections::BTreeMap;

use bevy::prelude::*;

use crate::domain::{
    AtomId as DomainAtomId, BondAnalysisMode, BondEndpoints, BondId as DomainBondId,
    CalculationGeneration, ChemicalScene, ConnectivityStatus,
};
use crate::interaction::ids::{AtomId as InteractionAtomId, BondId as InteractionBondId};
use crate::interaction::{
    CameraRig, Focus, FocusModel, FocusReconciliation, FocusTransition, GraphError, GraphSnapshot,
    HitTarget, InputGate, InteractionCommand, PlacementEffect, PlacementEvent, PlacementPlane,
    PlacementStateMachine, Ray, ViewportInputEvent, ViewportInteraction, apply_camera_command,
    focus_point,
};
use crate::presentation::geometry::{
    AtomDisplayRadiusPolicy, DEFAULT_BOND_DISPLAY_RADIUS_WORLD, GeometryError,
    HIDDEN_BOND_HIT_RADIUS_WORLD, atom_world_position,
};
use crate::session::SessionState;
use crate::simulation::{
    BeginCalculationError, CalculationFailure, CalculationFailureKind, CalculationStatus,
    CommitStepError, FinishCalculationError, ForceValidationError, SimulationController,
    StepCommit, TickReport, validate_cartesian_forces_electronvolt_per_angstrom,
};

/// Marks the Bevy camera controlled by the shared interaction [`CameraRig`].
///
/// The application should have one primary viewport camera with this marker.
/// Systems in this crate update every marked camera so accidental duplicates are
/// visibly consistent rather than silently divergent.
#[derive(Component, Debug, Clone, Copy, Default)]
pub struct ViewportCamera;

/// Bevy resource wrapper around the authoritative session aggregate.
///
/// The wrapper exists because resources must be concrete types known to this
/// presentation adapter.  It does not duplicate session logic: all reads go to
/// [`SessionState`], and all authoritative edits must still use its
/// `apply_command`/undo/redo methods so calculation invalidation and display
/// cache invalidation are preserved.
#[derive(Resource, Debug)]
pub struct PresentationSession {
    state: SessionState,
}

impl PresentationSession {
    /// Wraps an authoritative session state.
    pub const fn new(state: SessionState) -> Self {
        Self { state }
    }

    /// Immutable session access.
    pub const fn state(&self) -> &SessionState {
        &self.state
    }

    /// Mutable session access.
    ///
    /// Callers must not use this to bypass authoritative-edit routing.  Domain
    /// changes belong in [`SessionState::apply_command`], [`SessionState::undo`]
    /// or [`SessionState::redo`].
    pub fn state_mut(&mut self) -> &mut SessionState {
        &mut self.state
    }

    /// Authoritative chemical scene access.
    pub const fn scene(&self) -> &ChemicalScene {
        self.state.scene()
    }
}

impl From<SessionState> for PresentationSession {
    fn from(state: SessionState) -> Self {
        Self::new(state)
    }
}

/// Whether stale derived connectivity may be used for interaction/display.
///
/// Derived bonds are approximate analysis output, never authoritative chemical
/// bonding.  `CurrentOnly` is the correct default for ordinary rendering and
/// picking.  `IncludeStale` exists only for integrations that explicitly label
/// the cache as stale while showing it for diagnostic continuity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ConnectivityUsePolicy {
    /// Use connectivity only when its analyzed structure revision and
    /// calculation/analysis generation both match the current authoritative state.
    #[default]
    CurrentOnly,
    /// Use the latest cache even when stale.  This does not make the data
    /// current or authoritative and must be accompanied by a stale-cache label.
    IncludeStale,
}

impl ConnectivityUsePolicy {
    /// Whether this policy permits use of connectivity with `status` for the
    /// session's currently selected approximate analysis mode.
    ///
    /// Mode equality is mandatory even when the cache is structurally current:
    /// a current quantum cache must not be presented as distance-fallback
    /// connectivity, or vice versa, while the session mode is switching.
    /// `CurrentOnly` additionally requires the cache's calculation/analysis
    /// generation to equal the session's current generation.  `IncludeStale`
    /// deliberately relaxes generation freshness for diagnostic continuity, but
    /// callers must surface [`connectivity_cache_requires_stale_label`].
    pub fn allows(
        self,
        status: ConnectivityStatus,
        active_mode: BondAnalysisMode,
        current_generation: CalculationGeneration,
    ) -> bool {
        match self {
            Self::CurrentOnly => match status {
                ConnectivityStatus::Current {
                    mode, generation, ..
                } => mode == active_mode && generation == current_generation,
                ConnectivityStatus::NeverAnalyzed | ConnectivityStatus::Stale { .. } => false,
            },
            Self::IncludeStale => match status {
                ConnectivityStatus::Current { mode, .. }
                | ConnectivityStatus::Stale { mode, .. } => mode == active_mode,
                ConnectivityStatus::NeverAnalyzed => false,
            },
        }
    }
}

/// Whether a connectivity cache must be labeled stale even if an integration
/// deliberately chooses [`ConnectivityUsePolicy::IncludeStale`].
///
/// Structural revision mismatch is not the only possible source of staleness.
/// The cache also records the calculation/analysis generation for which it was
/// produced.  A generation mismatch therefore requires the same honest stale
/// label even when the domain layer still reports the cache as structurally
/// current.
pub fn connectivity_cache_requires_stale_label(
    status: ConnectivityStatus,
    current_generation: CalculationGeneration,
) -> bool {
    match status {
        ConnectivityStatus::Current { generation, .. } => generation != current_generation,
        ConnectivityStatus::Stale { .. } => true,
        ConnectivityStatus::NeverAnalyzed => false,
    }
}

/// Shared visual settings used by both rendering and analytic picking.
///
/// Radius values are illustrative viewport dimensions only.  They carry no
/// physical, bond-order, uncertainty, or backend-support meaning.  Invalid
/// radius values are rejected by the geometry helpers and surfaced through
/// diagnostics rather than silently replaced with invented scientific data.
#[derive(Resource, Debug, Clone, Copy, PartialEq)]
pub struct ViewportVisualSettings {
    /// Illustrative atom display-radius policy.
    pub atom_radius_policy: AtomDisplayRadiusPolicy,
    /// Whether current derived bond cylinders are drawn.
    pub show_bonds: bool,
    /// Whether quantum-derived bond cylinders use the fixed illustrative
    /// bond-order color ramp. Distance-fallback records have no order and stay
    /// neutral. Selection and exact order never rely on this color distinction.
    pub color_bonds: bool,
    /// Radius of visible bond cylinders in world units.
    pub visible_bond_radius_world: f32,
    /// Radius of invisible capsule targets for hidden bonds in world units.
    pub hidden_bond_hit_radius_world: f32,
    /// Freshness policy for the approximate derived-connectivity cache.  Cache-mode
    /// equality with the session's active analysis mode is required independently
    /// of this freshness choice.
    pub connectivity_policy: ConnectivityUsePolicy,
}

impl Default for ViewportVisualSettings {
    fn default() -> Self {
        Self {
            atom_radius_policy: AtomDisplayRadiusPolicy::default(),
            show_bonds: true,
            color_bonds: false,
            visible_bond_radius_world: DEFAULT_BOND_DISPLAY_RADIUS_WORLD,
            hidden_bond_hit_radius_world: HIDDEN_BOND_HIT_RADIUS_WORLD,
            connectivity_policy: ConnectivityUsePolicy::CurrentOnly,
        }
    }
}

/// Explicit conversion from a stable domain atom ID to the interaction ID type.
pub const fn interaction_atom_id(atom: DomainAtomId) -> InteractionAtomId {
    InteractionAtomId::new(atom.get())
}

/// Explicit conversion from a stable domain bond ID to the interaction ID type.
pub const fn interaction_bond_id(bond: DomainBondId) -> InteractionBondId {
    InteractionBondId::new(bond.get())
}

/// Converts interaction atom IDs back into validated domain atom IDs.
///
/// This function is needed only for edit operations.  Picking and selection can
/// remain in interaction IDs because rendering and graph snapshots are built in
/// the same direction from authoritative domain state.
pub fn domain_atom_id(atom: InteractionAtomId) -> Result<DomainAtomId, crate::domain::DomainError> {
    DomainAtomId::new(atom.raw())
}

/// Converts interaction bond IDs back into validated domain bond IDs.
pub fn domain_bond_id(bond: InteractionBondId) -> Result<DomainBondId, crate::domain::DomainError> {
    DomainBondId::new(bond.raw())
}

/// Builds the interaction graph snapshot corresponding to the authoritative scene.
///
/// Atoms are always included.  Derived bonds are included only when permitted by
/// `policy`, when their cache mode equals `active_mode`, and when the cache's
/// generation freshness satisfies that policy.  Omitting stale, superseded, or
/// wrong-mode bonds is deliberate: selection then matches the connectivity that
/// may honestly be presented for the session's active approximate analysis mode.
pub fn scene_interaction_graph(
    scene: &ChemicalScene,
    policy: ConnectivityUsePolicy,
    active_mode: BondAnalysisMode,
    current_generation: CalculationGeneration,
) -> Result<GraphSnapshot, GraphError> {
    let atoms: Vec<_> = scene
        .atoms()
        .map(|atom| interaction_atom_id(atom.id()))
        .collect();
    let mut bonds = Vec::new();

    if policy.allows(scene.connectivity_status(), active_mode, current_generation) {
        bonds.extend(scene.derived_connectivity().bonds().map(|bond| {
            (
                interaction_bond_id(bond.id()),
                interaction_atom_id(bond.endpoints().first()),
                interaction_atom_id(bond.endpoints().second()),
            )
        }));
    }

    GraphSnapshot::new(&atoms, &bonds)
}

/// Builds a stable-ID map of atom world positions.
///
/// One angstrom maps to one world unit through the shared geometry conversion.
/// A position that cannot be represented as a finite `f32` vector is an error
/// for the whole map rather than being silently omitted from picking/placement.
pub fn interaction_atom_positions(
    scene: &ChemicalScene,
) -> Result<BTreeMap<InteractionAtomId, Vec3>, GeometryError> {
    scene
        .atoms()
        .map(|atom| {
            Ok((
                interaction_atom_id(atom.id()),
                atom_world_position(atom.position())?,
            ))
        })
        .collect()
}

/// Exact reason one derived or display-cache bond could not be resolved into
/// world-space endpoint geometry for rendering or hit-testing.
///
/// Cache invariants normally prevent both cases: structural edits stale the
/// derived cache, and display caches are endpoint-validated when installed.
/// Reaching either error therefore means the cache no longer describes the
/// scene, or the scene contains positions the viewport cannot represent. Either
/// way the bond must not be drawn or hit-tested, and the skip must be
/// surfaced through diagnostics rather than silently dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BondEndpointResolutionError {
    /// An endpoint atom is absent from the authoritative scene.
    MissingEndpointAtom {
        /// Absent endpoint atom.
        endpoint: DomainAtomId,
    },
    /// An endpoint position cannot be represented as finite world geometry.
    UnrepresentableEndpointPosition {
        /// Endpoint atom whose position overflowed world representation.
        endpoint: DomainAtomId,
    },
}

impl core::fmt::Display for BondEndpointResolutionError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let text = match self {
            Self::MissingEndpointAtom { endpoint } => tr_args(
                "bond-endpoint-missing-atom",
                &crate::i18n_args!("endpoint" => endpoint.to_string()),
            ),
            Self::UnrepresentableEndpointPosition { endpoint } => tr_args(
                "bond-endpoint-position-unrepresentable",
                &crate::i18n_args!("endpoint" => endpoint.to_string()),
            ),
        };
        formatter.write_str(&text)
    }
}

impl std::error::Error for BondEndpointResolutionError {}

/// Resolves both endpoint world positions for one bond, or reports exactly why
/// the bond cannot be rendered or hit-tested.
///
/// Endpoints are returned in canonical endpoint order. This helper performs no
/// connectivity-currentness judgment: callers remain responsible for deciding
/// whether the cache may be presented at all. It only converts endpoint atoms
/// that are already selected for display/picking into geometry with explicit
/// per-bond failure reasons.
pub fn bond_endpoint_world_positions(
    scene: &ChemicalScene,
    endpoints: BondEndpoints,
) -> Result<(Vec3, Vec3), BondEndpointResolutionError> {
    let resolve = |endpoint: DomainAtomId| -> Result<Vec3, BondEndpointResolutionError> {
        let atom = scene
            .atom(endpoint)
            .ok_or(BondEndpointResolutionError::MissingEndpointAtom { endpoint })?;
        atom_world_position(atom.position())
            .map_err(|_| BondEndpointResolutionError::UnrepresentableEndpointPosition { endpoint })
    };
    Ok((resolve(endpoints.first())?, resolve(endpoints.second())?))
}

/// Selects the world-space points used when framing the current focus.
///
/// Empty focus frames the whole scene.  Molecule focus frames the current
/// member snapshot; reconciliation keeps that snapshot aligned with graph
/// changes.  Bond focus frames the two endpoints.  Missing IDs are ignored so a
/// partially stale caller snapshot cannot cause a panic; normal integrations
/// should reconcile focus before framing.
pub fn focus_frame_points(
    focus: &Focus,
    graph: &GraphSnapshot,
    atom_positions: &BTreeMap<InteractionAtomId, Vec3>,
) -> Vec<Vec3> {
    match focus {
        Focus::Empty => atom_positions.values().copied().collect(),
        Focus::Atom(atom) => atom_positions.get(atom).copied().into_iter().collect(),
        Focus::Molecule { members, .. } => members
            .iter()
            .filter_map(|atom| atom_positions.get(atom).copied())
            .collect(),
        Focus::Bond(bond) => graph
            .bond_endpoints(*bond)
            .into_iter()
            .flat_map(|endpoints| [endpoints.first, endpoints.second])
            .filter_map(|atom| atom_positions.get(&atom).copied())
            .collect(),
    }
}

/// Errors while adapting authoritative scene data for viewport interaction.
#[derive(Debug, Clone, thiserror::Error)]
pub enum SceneAdaptationError {
    /// A domain position could not be represented in finite world coordinates.
    #[error(transparent)]
    Geometry(#[from] GeometryError),
    /// The authoritative data could not form a valid interaction graph.
    #[error(transparent)]
    Graph(#[from] GraphError),
}

/// Result of applying backend-independent interaction commands to the viewport state.
#[derive(Debug, Clone, Default)]
pub struct AppliedInteractionCommands {
    /// Whether at least one nonzero orbit/pan/zoom command was applied.  This is
    /// deliberately conservative: a nonzero command can still be clamped by the
    /// rig and therefore counts as navigation for placement cancellation.
    pub camera_navigation_occurred: bool,
    /// Physical-pixel positions at which context menus were requested.
    pub context_menu_positions: Vec<Vec2>,
    /// Placement cancellation effect produced because navigation occurred.
    pub placement_effect: Option<PlacementEffect>,
}

/// Shared backend-independent viewport interaction state.
///
/// This resource owns the same [`CameraRig`], [`ViewportInteraction`],
/// [`FocusModel`] and [`PlacementStateMachine`] types used by the tested
/// interaction layer.  It intentionally does not expose a mutable camera rig:
/// camera changes must pass through methods that can report navigation to the
/// placement state machine.
#[derive(Resource, Debug, Clone)]
pub struct ViewportState {
    camera_rig: CameraRig,
    interaction: ViewportInteraction,
    focus_model: FocusModel,
    placement: PlacementStateMachine,
    last_placement_effect: Option<PlacementEffect>,
    last_focus_transition: Option<FocusTransition>,
    last_focus_reconciliation: Option<FocusReconciliation>,
}

impl Default for ViewportState {
    fn default() -> Self {
        Self {
            camera_rig: CameraRig::default(),
            interaction: ViewportInteraction::new(),
            focus_model: FocusModel::new(),
            placement: PlacementStateMachine::new(),
            last_placement_effect: None,
            last_focus_transition: None,
            last_focus_reconciliation: None,
        }
    }
}

impl ViewportState {
    /// Current shared camera rig.
    pub const fn camera_rig(&self) -> CameraRig {
        self.camera_rig
    }

    /// Replaces the camera rig, for example during startup or session restore.
    ///
    /// Active placement is conservatively cancelled because the captured plane
    /// and pointer ray no longer describe the same view.
    pub fn set_camera_rig(&mut self, camera_rig: CameraRig) {
        self.camera_rig = camera_rig;
        self.cancel_active_placement_for_navigation();
    }

    /// Immutable access to the backend-independent input interpreter.
    pub const fn interaction(&self) -> &ViewportInteraction {
        &self.interaction
    }

    /// Current focus model.
    pub const fn focus_model(&self) -> &FocusModel {
        &self.focus_model
    }

    /// Current placement state machine.
    pub const fn placement(&self) -> &PlacementStateMachine {
        &self.placement
    }

    /// Most recent placement effect produced through this adapter.
    pub const fn last_placement_effect(&self) -> Option<PlacementEffect> {
        self.last_placement_effect
    }

    /// Most recent focus transition produced through this adapter.
    pub fn last_focus_transition(&self) -> Option<&FocusTransition> {
        self.last_focus_transition.as_ref()
    }

    /// Most recent graph reconciliation produced through this adapter.
    pub fn last_focus_reconciliation(&self) -> Option<&FocusReconciliation> {
        self.last_focus_reconciliation.as_ref()
    }

    /// Handles one backend-independent input event and applies all emitted commands.
    pub fn dispatch_interaction_event(
        &mut self,
        event: ViewportInputEvent,
        gate: InputGate,
    ) -> AppliedInteractionCommands {
        let commands = self.interaction.handle_event(event, gate);
        self.apply_interaction_commands(&commands)
    }

    /// Applies interaction commands in order and collects context-menu requests.
    ///
    /// Camera commands are applied through [`apply_camera_command`].  When any
    /// nonzero navigation command is emitted, active placement receives
    /// [`PlacementEvent::CameraNavigationStarted`].  This preserves the shared
    /// conservative cancellation rule without duplicating its logic.
    pub fn apply_interaction_commands(
        &mut self,
        commands: &[InteractionCommand],
    ) -> AppliedInteractionCommands {
        let mut result = AppliedInteractionCommands::default();
        for &command in commands {
            if let InteractionCommand::RequestContextMenu { position } = command {
                result.context_menu_positions.push(position);
                continue;
            }
            result.camera_navigation_occurred |=
                apply_camera_command(&mut self.camera_rig, command);
        }

        if result.camera_navigation_occurred {
            result.placement_effect = self.cancel_active_placement_for_navigation();
        }
        result
    }

    /// Applies a click selection through the shared focus model.
    pub fn apply_click_focus(
        &mut self,
        hit: Option<HitTarget>,
        modifiers: crate::interaction::PointerModifiers,
        graph: &GraphSnapshot,
    ) -> FocusTransition {
        let transition = self.focus_model.apply_click(hit, modifiers, graph);
        self.last_focus_transition = Some(transition.clone());
        transition
    }

    /// Applies context-menu target focus through the shared focus model.
    pub fn apply_context_menu_focus(
        &mut self,
        hit: Option<HitTarget>,
        graph: &GraphSnapshot,
    ) -> FocusTransition {
        let transition = self.focus_model.apply_context_menu_target(hit, graph);
        self.last_focus_transition = Some(transition.clone());
        transition
    }

    /// Reconciles focus with a graph snapshot after authoritative graph changes.
    pub fn reconcile_focus(&mut self, graph: &GraphSnapshot) -> FocusReconciliation {
        let reconciliation = self.focus_model.reconcile(graph);
        self.last_focus_reconciliation = Some(reconciliation.clone());
        reconciliation
    }

    /// Begins camera-facing placement using the conventional focus point.
    ///
    /// The plane passes through the current focus point or the world origin when
    /// focus is empty.  The caller supplies the world-space ray generated from
    /// the active Bevy camera; this method performs no projection math itself.
    pub fn begin_placement_at_focus(
        &mut self,
        position: Vec2,
        ray: Ray,
        graph: &GraphSnapshot,
        atom_positions: &BTreeMap<InteractionAtomId, Vec3>,
        gate: InputGate,
    ) -> PlacementEffect {
        let focus_point = focus_point(self.focus_model.focus(), graph, atom_positions);
        let plane = PlacementPlane::camera_facing(&self.camera_rig, focus_point);
        let effect = self.placement.handle_event(
            PlacementEvent::Begin {
                position,
                ray,
                plane,
            },
            gate,
        );
        self.last_placement_effect = Some(effect);
        effect
    }

    /// Feeds a pointer-move sample to active placement.
    pub fn move_placement(&mut self, position: Vec2, ray: Ray, gate: InputGate) -> PlacementEffect {
        let effect = self
            .placement
            .handle_event(PlacementEvent::Move { position, ray }, gate);
        self.last_placement_effect = Some(effect);
        effect
    }

    /// Feeds a drop sample to active placement.
    pub fn drop_placement(&mut self, position: Vec2, ray: Ray, gate: InputGate) -> PlacementEffect {
        let effect = self
            .placement
            .handle_event(PlacementEvent::Drop { position, ray }, gate);
        self.last_placement_effect = Some(effect);
        effect
    }

    /// Explicitly cancels active placement.
    pub fn cancel_placement(&mut self) -> PlacementEffect {
        let effect = self
            .placement
            .handle_event(PlacementEvent::Cancel, InputGate::INSIDE_VIEWPORT);
        self.last_placement_effect = Some(effect);
        effect
    }

    /// Clears in-progress navigation gestures and cancels active placement.
    ///
    /// Use this for window-focus loss or teardown.  It does not fabricate a
    /// context-menu or drop activation.
    pub fn reset_input_and_placement(&mut self) {
        self.interaction.reset();
        self.cancel_placement();
    }

    /// Frames arbitrary world-space points while preserving yaw and pitch.
    ///
    /// Returns the shared camera rig's success value.  Successful framing is
    /// treated as navigation for placement cancellation.
    pub fn frame_points(
        &mut self,
        positions: &[Vec3],
        vertical_fov_y_radians: f32,
        aspect_ratio: f32,
    ) -> bool {
        let framed = self
            .camera_rig
            .frame_points(positions, vertical_fov_y_radians, aspect_ratio);
        if framed {
            self.cancel_active_placement_for_navigation();
        }
        framed
    }

    /// Frames the current focus, or the whole scene when focus is empty.
    ///
    /// Returns `Ok(false)` when there is nothing representable to frame or the
    /// projection parameters are invalid.  Errors indicate invalid scene/graph
    /// adaptation rather than merely an empty scene.
    pub fn frame_focus_or_scene(
        &mut self,
        scene: &ChemicalScene,
        policy: ConnectivityUsePolicy,
        active_mode: BondAnalysisMode,
        current_generation: CalculationGeneration,
        vertical_fov_y_radians: f32,
        aspect_ratio: f32,
    ) -> Result<bool, SceneAdaptationError> {
        let graph = scene_interaction_graph(scene, policy, active_mode, current_generation)?;
        let atom_positions = interaction_atom_positions(scene)?;
        let points = focus_frame_points(self.focus_model.focus(), &graph, &atom_positions);
        Ok(self.frame_points(&points, vertical_fov_y_radians, aspect_ratio))
    }

    fn cancel_active_placement_for_navigation(&mut self) -> Option<PlacementEffect> {
        if !self.placement.is_active() {
            return None;
        }
        let effect = self.placement.handle_event(
            PlacementEvent::CameraNavigationStarted,
            InputGate::INSIDE_VIEWPORT,
        );
        self.last_placement_effect = Some(effect);
        Some(effect)
    }
}

/// Synchronizes marked Bevy cameras with the shared camera rig.
///
/// This writes the camera local transform.  Picking systems that use
/// `GlobalTransform` should run after Bevy transform propagation.  Perspective
/// near planes are updated to the rig's conservative recommendation; far planes
/// and other projection settings remain application-owned.
pub fn sync_viewport_camera_system(
    viewport: Res<ViewportState>,
    mut cameras: Query<(&mut Transform, &mut Projection), With<ViewportCamera>>,
) {
    let rig = viewport.camera_rig();
    for (mut transform, mut projection) in &mut cameras {
        transform.translation = rig.position();
        transform.rotation = rig.rotation();
        if let Projection::Perspective(perspective) = &mut *projection {
            perspective.near = rig.recommended_near_plane();
        }
    }
}

/// Number and outcome of zero-atom bookkeeping steps completed in one drain.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ZeroAtomCompletionReport {
    /// Calculations started during this drain.
    pub started_calculations: usize,
    /// Fixed steps committed during this drain.
    pub committed_steps: usize,
    /// Most recent committed step, if any.
    pub last_commit: Option<StepCommit>,
}

/// Errors in the explicitly zero-atom-only calculation bookkeeping path.
#[derive(Debug)]
pub enum ZeroAtomStepError {
    /// The helper was called for a non-empty scene.  No force data were created.
    NonEmptyScene {
        /// Actual atom count.
        atom_count: usize,
    },
    /// Calculation lifecycle could not begin.
    Begin(BeginCalculationError),
    /// Even the empty validator rejected the batch.  This should be impossible
    /// and is surfaced rather than ignored.
    ForceValidation(ForceValidationError),
    /// Calculation completion failed.
    Finish(FinishCalculationError),
    /// Step commit failed.
    Commit(CommitStepError),
}

impl core::fmt::Display for ZeroAtomStepError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let text = match self {
            Self::NonEmptyScene { atom_count } => tr_args(
                "zero-atom-step-non-empty-scene",
                &crate::i18n_args!("atom-count" => atom_count.to_string()),
            ),
            Self::Begin(error) => tr_args(
                "zero-atom-step-begin-failed",
                &crate::i18n_args!("error" => error.to_string()),
            ),
            Self::ForceValidation(error) => tr_args(
                "zero-atom-step-force-validation-failed",
                &crate::i18n_args!("error" => error.to_string()),
            ),
            Self::Finish(error) => tr_args(
                "zero-atom-step-finish-failed",
                &crate::i18n_args!("error" => error.to_string()),
            ),
            Self::Commit(error) => tr_args(
                "zero-atom-step-commit-failed",
                &crate::i18n_args!("error" => error.to_string()),
            ),
        };
        formatter.write_str(&text)
    }
}

impl std::error::Error for ZeroAtomStepError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            // Conversion variants carry the inner error as their source, matching
            // the former #[from] source-chain semantics exactly.
            Self::Begin(error) => Some(error),
            Self::ForceValidation(error) => Some(error),
            Self::Finish(error) => Some(error),
            Self::Commit(error) => Some(error),
            Self::NonEmptyScene { .. } => None,
        }
    }
}

impl From<BeginCalculationError> for ZeroAtomStepError {
    fn from(error: BeginCalculationError) -> Self {
        Self::Begin(error)
    }
}

impl From<ForceValidationError> for ZeroAtomStepError {
    fn from(error: ForceValidationError) -> Self {
        Self::ForceValidation(error)
    }
}

impl From<FinishCalculationError> for ZeroAtomStepError {
    fn from(error: FinishCalculationError) -> Self {
        Self::Finish(error)
    }
}

impl From<CommitStepError> for ZeroAtomStepError {
    fn from(error: CommitStepError) -> Self {
        Self::Commit(error)
    }
}

/// Completes queued calculation bookkeeping only for a scene with zero atoms.
///
/// For a zero-atom scene there are no positions or forces to integrate, so an
/// empty validated force batch is exact bookkeeping.  This function must never
/// be used as a backend substitute for atoms.  It returns
/// [`ZeroAtomStepError::NonEmptyScene`] without mutating calculation state when
/// `atom_count` is nonzero.
pub fn complete_zero_atom_calculation_steps(
    controller: &mut SimulationController,
    atom_count: usize,
) -> Result<ZeroAtomCompletionReport, ZeroAtomStepError> {
    if atom_count != 0 {
        return Err(ZeroAtomStepError::NonEmptyScene { atom_count });
    }

    let mut report = ZeroAtomCompletionReport::default();
    loop {
        match controller.calculation_status() {
            CalculationStatus::Idle => {
                if !controller.calculation_needed() {
                    break;
                }
                controller.begin_next_calculation()?;
                report.started_calculations += 1;
            }
            CalculationStatus::Pending { token, .. } => {
                let forces = validate_cartesian_forces_electronvolt_per_angstrom(&[], 0)?;
                controller.finish_calculation_with_validated_forces(token, &forces)?;
            }
            CalculationStatus::ReadyToIntegrate { token, .. } => {
                let commit = controller.commit_integrated_step(token)?;
                report.committed_steps += 1;
                report.last_commit = Some(commit);
            }
            CalculationStatus::Held { .. } => break,
        }
    }
    Ok(report)
}

/// Errors while explicitly holding a step because no real backend is configured.
#[derive(Debug)]
pub enum MissingBackendHoldError {
    /// Calculation lifecycle could not begin.
    Begin(BeginCalculationError),
    /// The explicit backend-unavailable failure could not be recorded.
    Finish(FinishCalculationError),
}

impl core::fmt::Display for MissingBackendHoldError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let text = match self {
            Self::Begin(error) => tr_args(
                "missing-backend-hold-begin-failed",
                &crate::i18n_args!("error" => error.to_string()),
            ),
            Self::Finish(error) => tr_args(
                "missing-backend-hold-finish-failed",
                &crate::i18n_args!("error" => error.to_string()),
            ),
        };
        formatter.write_str(&text)
    }
}

impl std::error::Error for MissingBackendHoldError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            // Conversion variants carry the inner error as their source, matching
            // the former #[from] source-chain semantics exactly.
            Self::Begin(error) => Some(error),
            Self::Finish(error) => Some(error),
        }
    }
}

impl From<BeginCalculationError> for MissingBackendHoldError {
    fn from(error: BeginCalculationError) -> Self {
        Self::Begin(error)
    }
}

impl From<FinishCalculationError> for MissingBackendHoldError {
    fn from(error: FinishCalculationError) -> Self {
        Self::Finish(error)
    }
}

/// Holds the first required non-empty-scene step with an explicit backend-unavailable failure.
///
/// This does not create or claim forces.  It records that dynamics cannot start
/// because no validated quantum-chemistry backend exists.  If no new calculation
/// is currently needed — including because one is already pending, ready, held,
/// or playback is paused — the function returns `Ok(false)` and changes nothing.
pub fn hold_missing_backend_calculation(
    controller: &mut SimulationController,
) -> Result<bool, MissingBackendHoldError> {
    if !controller.calculation_needed() {
        return Ok(false);
    }
    let token = controller.begin_next_calculation()?;
    controller.fail_calculation(
        token,
        CalculationFailure::new(
            CalculationFailureKind::BackendUnavailable,
            tr("presentation-no-validated-quantum-chemistry-backend-is-configured-dynamics-for-a"),
        ),
    )?;
    Ok(true)
}

/// Diagnostics produced by the presentation simulation-control bridge.
#[derive(Resource, Debug, Default)]
pub struct SimulationBridgeDiagnostics {
    /// Most recent fixed-step scheduler tick report.
    pub last_tick_report: Option<TickReport>,
    /// Most recent zero-atom bookkeeping report.
    pub last_zero_atom_report: Option<ZeroAtomCompletionReport>,
    /// Whether the controller is currently holding a non-empty-scene step with
    /// an explicit backend-unavailable failure.
    pub missing_backend_hold_active: bool,
    /// Most recent bridge error, rendered as plain text for UI diagnostics.
    pub last_error: Option<String>,
}

/// Advances simulation scheduling and applies only honest bookkeeping transitions.
///
/// * zero atoms: empty validated force batches complete exact no-atom bookkeeping;
/// * non-zero atoms: no forces are fabricated.  If work becomes calculable, it is
///   held with `BackendUnavailable` so playback state and diagnostics remain truthful.
///
/// This system is deliberately small.  Selecting and validating a real backend is
/// outside presentation integration.
pub fn advance_simulation_control_system(
    time: Res<Time>,
    mut session: ResMut<PresentationSession>,
    mut diagnostics: ResMut<SimulationBridgeDiagnostics>,
) {
    let tick_report = session
        .state_mut()
        .controller_mut()
        .advance_wall_clock(time.delta());
    diagnostics.last_tick_report = Some(tick_report);

    let atom_count = session.scene().atom_count();
    if atom_count == 0 {
        match complete_zero_atom_calculation_steps(session.state_mut().controller_mut(), atom_count)
        {
            Ok(report) => {
                diagnostics.last_zero_atom_report = Some(report);
                diagnostics.last_error = None;
            }
            Err(error) => {
                diagnostics.last_error = Some(error.to_string());
            }
        }
        diagnostics.missing_backend_hold_active = false;
        return;
    }

    let hold_result = hold_missing_backend_calculation(session.state_mut().controller_mut());
    diagnostics.missing_backend_hold_active = matches!(
        session.state().controller().calculation_status(),
        CalculationStatus::Held { failure, .. }
            if failure.kind() == CalculationFailureKind::BackendUnavailable
    );
    match hold_result {
        Ok(_) => {
            diagnostics.last_error = None;
        }
        Err(error) => {
            diagnostics.last_error = Some(error.to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::ReferenceDataLookup;
    use crate::domain::{
        AnalysisProvenance, AtomSpec, BondAnalysisThresholds, CalculationGeneration, CommandEffect,
        DomainCommand, MultiplicitySelection, NuclearSpecies, Position, Velocity,
    };
    use std::time::Duration;

    fn add_hydrogen(scene: &mut ChemicalScene, x: f64) -> DomainAtomId {
        let species = NuclearSpecies::new(1, 0).expect("valid hydrogen species");
        let position = Position::new(x, 0.0, 0.0).expect("finite test position");
        let spec = AtomSpec::neutral(species, position, Velocity::zero());
        let outcome = scene
            .apply_command(DomainCommand::add_atom(
                spec,
                MultiplicitySelection::AutomaticLowestValid,
            ))
            .expect("hydrogen addition is valid");
        match outcome.effect() {
            CommandEffect::AtomAdded { atom_id } => *atom_id,
            other => panic!("unexpected command effect: {other:?}"),
        }
    }

    fn session_with_hydrogen() -> PresentationSession {
        let mut session = PresentationSession::new(SessionState::new(7));
        let species = NuclearSpecies::new(1, 0).expect("valid hydrogen species");
        let position = Position::new(0.0, 0.0, 0.0).expect("finite test position");
        let spec = AtomSpec::neutral(species, position, Velocity::zero());
        session
            .state_mut()
            .apply_command(DomainCommand::add_atom(
                spec,
                MultiplicitySelection::AutomaticLowestValid,
            ))
            .expect("hydrogen addition is valid");
        session
    }

    #[test]
    fn interaction_id_conversions_round_trip() {
        let mut scene = ChemicalScene::new();
        let atom = add_hydrogen(&mut scene, 0.0);
        let interaction = interaction_atom_id(atom);
        assert_eq!(domain_atom_id(interaction).expect("valid round trip"), atom);
    }

    #[test]
    fn interaction_graph_includes_atoms_even_without_connectivity() {
        let mut scene = ChemicalScene::new();
        let atom = add_hydrogen(&mut scene, 0.0);
        let graph = scene_interaction_graph(
            &scene,
            ConnectivityUsePolicy::CurrentOnly,
            BondAnalysisMode::DistanceFallback,
            CalculationGeneration(1),
        )
        .expect("atoms alone form a valid graph");
        assert!(graph.contains_atom(interaction_atom_id(atom)));
        assert_eq!(graph.bond_count(), 0);
    }

    #[test]
    fn connectivity_policy_gates_cache_freshness() {
        let mut scene = ChemicalScene::new();
        add_hydrogen(&mut scene, 0.0);
        add_hydrogen(&mut scene, 0.5);
        scene
            .update_distance_connectivity(
                &ReferenceDataLookup,
                CalculationGeneration(1),
                &BondAnalysisThresholds::default(),
                AnalysisProvenance::distance_thresholds(
                    "viewport-state unit-test sourced data use",
                )
                .expect("valid provenance"),
            )
            .expect("close hydrogens form a distance fallback cache bond");
        assert_eq!(
            scene_interaction_graph(
                &scene,
                ConnectivityUsePolicy::CurrentOnly,
                BondAnalysisMode::DistanceFallback,
                CalculationGeneration(1),
            )
            .expect("valid graph")
            .bond_count(),
            1
        );
        assert_eq!(
            scene_interaction_graph(
                &scene,
                ConnectivityUsePolicy::CurrentOnly,
                BondAnalysisMode::Quantum,
                CalculationGeneration(1),
            )
            .expect("valid graph")
            .bond_count(),
            0,
            "a current cache must not be presented under a different analysis mode"
        );
        assert_eq!(
            scene_interaction_graph(
                &scene,
                ConnectivityUsePolicy::CurrentOnly,
                BondAnalysisMode::DistanceFallback,
                CalculationGeneration(2),
            )
            .expect("valid graph")
            .bond_count(),
            0,
            "CurrentOnly must not present connectivity from a superseded calculation generation"
        );
        assert!(
            connectivity_cache_requires_stale_label(
                scene.connectivity_status(),
                CalculationGeneration(2),
            ),
            "generation mismatch requires an honest stale-cache label"
        );

        // Any authoritative edit makes the derived cache stale.
        add_hydrogen(&mut scene, 3.0);
        assert_eq!(
            scene_interaction_graph(
                &scene,
                ConnectivityUsePolicy::CurrentOnly,
                BondAnalysisMode::DistanceFallback,
                CalculationGeneration(1),
            )
            .expect("valid graph")
            .bond_count(),
            0,
            "CurrentOnly must not present stale approximate connectivity"
        );
        assert_eq!(
            scene_interaction_graph(
                &scene,
                ConnectivityUsePolicy::IncludeStale,
                BondAnalysisMode::DistanceFallback,
                CalculationGeneration(1),
            )
            .expect("valid graph")
            .bond_count(),
            1,
            "IncludeStale keeps the explicitly stale cache available"
        );
    }

    #[test]
    fn interaction_positions_use_one_world_unit_per_angstrom() {
        let mut scene = ChemicalScene::new();
        let atom = add_hydrogen(&mut scene, 2.5);
        let positions = interaction_atom_positions(&scene).expect("finite positions");
        let position = positions
            .get(&interaction_atom_id(atom))
            .expect("atom present");
        assert_eq!(*position, Vec3::new(2.5, 0.0, 0.0));
    }

    #[test]
    fn bond_endpoint_positions_resolve_in_canonical_order() {
        let mut scene = ChemicalScene::new();
        let first = add_hydrogen(&mut scene, 0.0);
        let second = add_hydrogen(&mut scene, 0.5);
        let endpoints =
            crate::domain::BondEndpoints::new(second, first).expect("distinct endpoints are valid");
        let (first_world, second_world) = bond_endpoint_world_positions(&scene, endpoints)
            .expect("present endpoints with finite positions resolve");
        assert_eq!(first_world, Vec3::new(0.0, 0.0, 0.0));
        assert_eq!(second_world, Vec3::new(0.5, 0.0, 0.0));
        assert_eq!(endpoints.first(), first);
    }

    #[test]
    fn bond_endpoint_resolution_reports_missing_endpoint_atom_exactly() {
        let mut scene = ChemicalScene::new();
        let first = add_hydrogen(&mut scene, 0.0);
        let absent = DomainAtomId::new(999).expect("nonzero test atom ID");
        let endpoints =
            crate::domain::BondEndpoints::new(first, absent).expect("distinct endpoints are valid");
        let error = bond_endpoint_world_positions(&scene, endpoints)
            .expect_err("an absent endpoint atom must be an explicit error");
        assert_eq!(
            error,
            BondEndpointResolutionError::MissingEndpointAtom { endpoint: absent }
        );
        assert!(
            error
                .to_string()
                .contains("absent from the authoritative scene")
        );
    }

    #[test]
    fn bond_endpoint_resolution_reports_unrepresentable_positions() {
        let mut scene = ChemicalScene::new();
        let first = add_hydrogen(&mut scene, 0.0);
        let huge = Position::new(f64::MAX, 0.0, 0.0).expect("finite but huge position");
        let species = NuclearSpecies::new(1, 0).expect("valid hydrogen species");
        let spec = AtomSpec::neutral(species, huge, Velocity::zero());
        let outcome = scene
            .apply_command(DomainCommand::add_atom(
                spec,
                MultiplicitySelection::AutomaticLowestValid,
            ))
            .expect("huge finite position addition is valid");
        let second = match outcome.effect() {
            CommandEffect::AtomAdded { atom_id } => *atom_id,
            other => panic!("unexpected command effect: {other:?}"),
        };
        let endpoints =
            crate::domain::BondEndpoints::new(first, second).expect("distinct endpoints are valid");
        let error = bond_endpoint_world_positions(&scene, endpoints)
            .expect_err("a position outside finite f32 world range must be an explicit error");
        assert_eq!(
            error,
            BondEndpointResolutionError::UnrepresentableEndpointPosition { endpoint: second }
        );
    }

    #[test]
    fn focus_frame_points_select_expected_atoms() {
        let mut scene = ChemicalScene::new();
        let first = add_hydrogen(&mut scene, 0.0);
        let second = add_hydrogen(&mut scene, 4.0);
        let graph = scene_interaction_graph(
            &scene,
            ConnectivityUsePolicy::CurrentOnly,
            BondAnalysisMode::DistanceFallback,
            CalculationGeneration(1),
        )
        .expect("valid graph");
        let positions = interaction_atom_positions(&scene).expect("finite positions");

        assert_eq!(
            focus_frame_points(&Focus::Empty, &graph, &positions).len(),
            2
        );
        let atom_focus = Focus::Atom(interaction_atom_id(first));
        let atom_points = focus_frame_points(&atom_focus, &graph, &positions);
        assert_eq!(atom_points, vec![Vec3::new(0.0, 0.0, 0.0)]);
        let other_focus = Focus::Atom(interaction_atom_id(second));
        assert_eq!(
            focus_frame_points(&other_focus, &graph, &positions),
            vec![Vec3::new(4.0, 0.0, 0.0)]
        );
    }

    #[test]
    fn viewport_state_dispatch_collects_context_menu_requests() {
        let mut viewport = ViewportState::default();
        // A right-button press/release without displacement requests a context
        // menu through the shared interaction state machine.
        let press = viewport.dispatch_interaction_event(
            ViewportInputEvent::ButtonPressed {
                button: crate::interaction::ViewportButton::Right,
                position: Vec2::new(50.0, 50.0),
            },
            InputGate::INSIDE_VIEWPORT,
        );
        assert!(press.context_menu_positions.is_empty());
        let release = viewport.dispatch_interaction_event(
            ViewportInputEvent::ButtonReleased {
                button: crate::interaction::ViewportButton::Right,
                position: Vec2::new(50.0, 50.0),
            },
            InputGate::INSIDE_VIEWPORT,
        );
        assert_eq!(release.context_menu_positions, vec![Vec2::new(50.0, 50.0)]);
    }

    #[test]
    fn zero_atom_completion_rejects_non_empty_scenes() {
        let mut controller = SimulationController::new();
        let error = complete_zero_atom_calculation_steps(&mut controller, 2)
            .expect_err("non-empty scenes are rejected without bookkeeping");
        assert!(
            matches!(error, ZeroAtomStepError::NonEmptyScene { atom_count: 2 }),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn missing_backend_hold_is_a_noop_when_nothing_is_needed() {
        let mut controller = SimulationController::new();
        let held =
            hold_missing_backend_calculation(&mut controller).expect("idle controller is fine");
        assert!(
            !held,
            "an idle controller with an empty queue needs no hold"
        );
    }

    #[test]
    fn localized_bond_endpoint_errors_preserve_exact_default_english_wording() {
        let endpoint = DomainAtomId::new(7).expect("nonzero test atom ID");
        assert_eq!(
            BondEndpointResolutionError::MissingEndpointAtom { endpoint }.to_string(),
            "endpoint atom atom-7 is absent from the authoritative scene"
        );
        assert_eq!(
            BondEndpointResolutionError::UnrepresentableEndpointPosition { endpoint }.to_string(),
            "endpoint atom atom-7 position cannot be represented as finite world geometry"
        );
    }

    #[test]
    fn localized_zero_atom_step_errors_preserve_exact_default_english_wording() {
        assert_eq!(
            ZeroAtomStepError::NonEmptyScene { atom_count: 2 }.to_string(),
            "zero-atom force bookkeeping cannot be used for a scene containing 2 atoms"
        );
        assert_eq!(
            ZeroAtomStepError::Begin(BeginCalculationError::NoWork).to_string(),
            "could not begin zero-atom bookkeeping calculation: no integration step is waiting for calculation"
        );
        assert_eq!(
            ZeroAtomStepError::ForceValidation(ForceValidationError::WrongLength {
                expected: 0,
                actual: 1,
            })
            .to_string(),
            "empty force batch validation failed: force batch has 1 vectors but 0 were expected"
        );
        assert_eq!(
            ZeroAtomStepError::Finish(FinishCalculationError::NotPending).to_string(),
            "could not finish zero-atom bookkeeping calculation: no matching calculation is pending"
        );
        assert_eq!(
            ZeroAtomStepError::Commit(CommitStepError::NotReady).to_string(),
            "could not commit zero-atom bookkeeping step: no calculation result is ready to integrate"
        );
    }

    #[test]
    fn localized_missing_backend_hold_errors_preserve_exact_default_english_wording() {
        assert_eq!(
            MissingBackendHoldError::Begin(BeginCalculationError::PlaybackPaused).to_string(),
            "could not begin a calculation in order to report backend unavailability: playback is paused"
        );
        assert_eq!(
            MissingBackendHoldError::Finish(FinishCalculationError::NotPending).to_string(),
            "could not record backend unavailability: no matching calculation is pending"
        );
    }

    #[test]
    fn simulation_bridge_error_source_chains_match_former_thiserror_semantics() {
        use std::error::Error as _;
        // Former #[from] variants expose the inner error as their source.
        assert!(
            ZeroAtomStepError::Begin(BeginCalculationError::NoWork)
                .source()
                .is_some()
        );
        assert!(
            ZeroAtomStepError::Commit(CommitStepError::NotReady)
                .source()
                .is_some()
        );
        assert!(
            MissingBackendHoldError::Finish(FinishCalculationError::NotPending)
                .source()
                .is_some()
        );
        // Structured variants never had a source.
        assert!(
            ZeroAtomStepError::NonEmptyScene { atom_count: 3 }
                .source()
                .is_none()
        );
        assert!(
            BondEndpointResolutionError::MissingEndpointAtom {
                endpoint: DomainAtomId::new(7).expect("nonzero test atom ID"),
            }
            .source()
            .is_none()
        );
    }

    fn simulation_test_world(session: PresentationSession) -> World {
        let mut world = World::new();
        world.insert_resource(session);
        world.init_resource::<SimulationBridgeDiagnostics>();
        world.insert_resource(Time::<()>::default());
        world
    }

    #[test]
    fn advance_simulation_control_system_completes_zero_atom_bookkeeping() {
        let mut world = simulation_test_world(PresentationSession::new(SessionState::new(3)));
        let mut schedule = Schedule::default();
        schedule.add_systems(advance_simulation_control_system);

        world
            .resource_mut::<Time>()
            .advance_by(Duration::from_millis(5));
        schedule.run(&mut world);

        let diagnostics = world.resource::<SimulationBridgeDiagnostics>();
        assert!(diagnostics.last_tick_report.is_some());
        assert!(diagnostics.last_error.is_none());
        assert!(!diagnostics.missing_backend_hold_active);
        let report = diagnostics
            .last_zero_atom_report
            .expect("zero-atom bookkeeping ran");
        assert!(report.committed_steps >= 1);
        assert!(
            report.last_commit.is_some(),
            "empty validated force batches complete exact zero-atom bookkeeping"
        );
    }

    #[test]
    fn advance_simulation_control_system_holds_non_empty_scene_without_backend() {
        let mut world = simulation_test_world(session_with_hydrogen());
        let mut schedule = Schedule::default();
        schedule.add_systems(advance_simulation_control_system);

        world
            .resource_mut::<Time>()
            .advance_by(Duration::from_millis(5));
        schedule.run(&mut world);

        let diagnostics = world.resource::<SimulationBridgeDiagnostics>();
        assert!(
            diagnostics.missing_backend_hold_active,
            "dynamics for atoms must be held with an explicit backend-unavailable failure"
        );
        assert!(diagnostics.last_error.is_none());
    }

    #[test]
    fn sync_viewport_camera_system_writes_rig_transform() {
        let mut world = World::new();
        world.init_resource::<ViewportState>();
        let camera = world
            .spawn((Transform::default(), Projection::default(), ViewportCamera))
            .id();

        let mut schedule = Schedule::default();
        schedule.add_systems(sync_viewport_camera_system);
        schedule.run(&mut world);

        let rig = world.resource::<ViewportState>().camera_rig();
        let transform = world.get::<Transform>(camera).expect("camera transform");
        assert_eq!(transform.translation, rig.position());
        assert_eq!(transform.rotation, rig.rotation());
        if let Projection::Perspective(perspective) =
            world.get::<Projection>(camera).expect("projection")
        {
            assert_eq!(perspective.near, rig.recommended_near_plane());
        } else {
            panic!("default projection is perspective");
        }
    }
}
