mod packages;
use packages::PackageManager;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy::camera::{CameraOutputMode, visibility::RenderLayers};
use bevy::ecs::system::SystemParam;
use bevy::input::mouse::MouseWheel;
use bevy::prelude::*;
use bevy::render::render_resource::BlendState;
use bevy::window::{ClosingWindow, PrimaryWindow, WindowCloseRequested, WindowPlugin};
use bevy_egui::input::EguiWantsInput;
use bevy_egui::{
    EguiContexts, EguiGlobalSettings, EguiPlugin, EguiPrimaryContextPass, PrimaryEguiContext, egui,
};

use crate::backend::connectivity::quantum_connectivity_input_from_single_point;
use crate::backend::pyscf::PYSCF_METHOD_NAME;
use crate::backend::tblite::TBLITE_METHOD_NAME;
use crate::backend::verlet::{
    BackendVerletRuntime, LangevinStepPlan, StartVerletStepError, VerletStepComputation,
    VerletStepError, VerletStepMessage, thermostat_inputs_for_snapshot,
};
use crate::backend::xtb::{XTB_DEFAULT_ELECTRONIC_TEMPERATURE_KELVIN, XTB_METHOD_NAME};
use crate::backend::{
    BackendDescriptor, BackendDiscoveryOptions, BackendError, BackendKind, BackendProbeHandle,
    BackendProbeOutcome, BackendReanalysisRuntime, CalculationSnapshot, ElementBackendVerdict,
    GFN2_GBSA_SOLVENT_IDENTIFIERS, ReanalysisJobId, ReanalysisJobMessage, SinglePointOutput,
    SinglePointRequest, SnapshotError, canonical_solvent_is_gfn2_alpb_parameterized,
    canonical_solvent_is_gfn2_gbsa_parameterized, element_backend_verdict,
    single_point_request_from_scene,
};
use crate::data::{
    BackendSupport, DATA_VERSION, PERIODIC_TABLE_LAYOUT, QuickAddAvailability, ReferenceDataLookup,
    element_by_number, elements, isotope_by_mass_number,
};
use crate::domain::{
    AnalysisProvenance, BondAnalysisMode, BondOrder, CalculationGeneration, CanonicalSolvent,
    ChemicalScene, DomainCommand, ImplicitSolvation, ImplicitSolvationModel, Multiplicity,
    MultiplicitySelection, Position, SolvationEnvironment, UnitlessRatio, Velocity,
    validate_multiplicity,
};
use crate::i18n::{tr, tr_args};
use crate::interaction::{
    AtomId as InteractionAtomId, BoundaryPolicy, CameraRig, CycleDirection, CyclingMode, Focus,
    FocusModel, GraphSnapshot, HitTarget, HitVisibility, InputGate, InteractionCommand,
    KeyboardAim, PhysicalPosition, PickHit, PlacementEffect, PlacementEvent, PlacementPlane,
    PlacementStateMachine, RECOMMENDED_NEAR_PLANE, Ray as InteractionRay, ResolvedHit,
    RightClickActivationTracker, RightClickRelease, ViewportInputEvent, ViewportInteraction,
    apply_camera_command, cycle_focus, focus_point, resolve_pick,
};
use crate::persistence::{
    AppPreferencesDto, DisplayPreferencesDto, ValidationIssue, load_preferences_file,
    save_preferences_file,
};
use crate::presentation::add_atom::{
    AddAtomForm, AddAtomMode, FinishContext, MultiplicityInputMode,
};
use crate::presentation::backend_feedback::{
    held_failure_recovery_guidance, split_backend_failure_message,
};
use crate::presentation::bond_color::BOND_ORDER_COLOR_BAND_RGBS;
use crate::presentation::control_bar::{
    ControlBarModel, ForceCalculationAvailability, build_control_bar_model,
};
use crate::presentation::geometry::{
    AtomDisplayRadiusPolicy, BondHitVisibility, DEFAULT_BOND_DISPLAY_RADIUS_WORLD,
    HIDDEN_BOND_HIT_RADIUS_WORLD, atom_world_position, bond_cylinder_transform,
    ray_atom_sphere_hit, ray_capsule_bond_hit, ray_cylinder_bond_hit, selected_atom_outline_radius,
    selected_bond_outline_radius,
};
use crate::presentation::inspector::{build_inspector_model, show_inspector_panel};
use crate::presentation::menu::{
    ContextMenuTarget as ShellContextMenuTarget, manual_intervention_not_a_prediction,
    whole_connection_cleavage_explanation,
};
use crate::presentation::periodic_table::{TableCell, element_matches_search, table_layout_cells};
use crate::presentation::picking_bridge::scene_pick_shapes;
use crate::presentation::placement_overlap::{
    first_display_sphere_overlap, placement_overlap_failure_message,
};
use crate::presentation::scene_render::bond_order_material;
use crate::presentation::ui_common::{
    ConnectivityCurrentnessInput, evaluate_connectivity_currentness, render_skip_notice,
    undo_redo_control_enabled, undo_redo_disabled_explanation,
};
use crate::presentation::viewport_input::{
    KEYBOARD_AIM_MAX_FRAME_SECONDS, ViewportLeftClickTracker, clipped_bevy_viewport_from_egui_rect,
    egui_pointer_capture_in_viewport, egui_pointer_over_area_in_viewport,
    keyboard_aim_bounds_from_viewport_rect, keyboard_aim_confirm_requested, keyboard_aim_direction,
    keyboard_aim_speed_pixels_per_second, keyboard_context_menu_requested, keyboard_help_lines,
    keyboard_navigation_input_with_aim_override, logical_to_physical, pointer_modifiers,
    scroll_unit_from_bevy, viewport_button_from_bevy,
};
use crate::presentation::viewport_state::{
    ViewportVisualSettings, bond_endpoint_world_positions, domain_atom_id, domain_bond_id,
    interaction_atom_id, interaction_bond_id,
};
use crate::session::{
    MethodMetadata, SessionState, load_session_recovering_display_cache, save_session,
};
use crate::simulation::{
    AtomicMass, AuthoritativeEditInvalidation, CalculationFailure, CalculationFailureKind,
    CalculationStatus, CalculationToken, CenterOfMassMotion, ForceValidationError, Friction,
    GradientConversionError, IntegrationError, Kelvin, KineticTemperatureAtomInput,
    LangevinSettings, PlaybackState, StepCommit, ThermostatSettings, Xoshiro256StarStar,
    instantaneous_kinetic_temperature, sample_initial_velocity_components, sample_langevin_noise,
    validate_cartesian_forces_electronvolt_per_angstrom,
};

const DEFAULT_SESSION_SEED: u64 = 0x6a09_e667_f3bc_c909;
const KEYBOARD_PLACEMENT_OVERLAP_TOLERANCE_WORLD: f32 = 1.0e-4;
const KEYBOARD_PLACEMENT_STEP_WORLD: f32 = 1.0;
const KEYBOARD_PLACEMENT_MAX_RING: u32 = 8;

pub fn run() {
    App::new()
        .insert_resource(ClearColor(Color::srgb(0.025, 0.03, 0.04)))
        .insert_resource(SessionResource::new())
        .init_resource::<CameraRigResource>()
        .init_resource::<ViewportInteractionResource>()
        .init_resource::<PlacementRightClickTrackerResource>()
        .init_resource::<CameraPanIndicator>()
        .init_resource::<ContextMenuState>()
        .init_resource::<FocusResource>()
        .init_resource::<ViewportLeftClickTracker>()
        .init_resource::<HoverState>()
        .init_resource::<PlacementMachineResource>()
        .init_resource::<PlacementGhostResource>()
        .init_resource::<KeyboardAimResource>()
        .init_resource::<SceneRenderState>()
        .init_resource::<ShellUiState>()
        .init_resource::<PreferencesAutosaveState>()
        .init_resource::<BackendSelectionResource>()
        .init_resource::<BackendProbeLauncher>()
        .init_resource::<BackendRestartLauncher>()
        .init_resource::<PackageManager>()
        .init_resource::<ViewportRect>()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            close_when_requested: false,
            ..default()
        }))
        .insert_gizmo_config::<OrbitCenterGizmoGroup>(
            OrbitCenterGizmoGroup,
            GizmoConfig {
                depth_bias: 0.0,
                line: GizmoLineConfig {
                    width: 2.5,
                    ..default()
                },
                ..default()
            },
        )
        .add_plugins(EguiPlugin::default())
        .add_systems(
            Startup,
            (initialize_startup_preferences_and_backend, setup_scene).chain(),
        )
        .add_systems(
            Update,
            (
                packages::poll_package_operation,
                process_backend_restart_requests,
                handle_window_close_requests,
                poll_backend_probe,
                drain_manual_bond_reanalysis_messages,
                maintain_connectivity,
                update_hidden_bond_hover,
                viewport_input,
                draw_orbit_center_indicator_gizmos,
                drain_backend_verlet_messages,
                simulation_tick,
                refresh_stale_distance_connectivity_before_render,
                sync_scene_rendering,
            )
                .chain(),
        )
        .add_systems(EguiPrimaryContextPass, shell_ui)
        .run();
}

#[derive(Component)]
struct MainCamera;

/// Dedicated gizmo group for the transient orbit-center helper.
///
/// Keeping this separate from the default group lets startup pin a zero depth bias for this
/// helper without changing the depth behavior of any future diagnostic gizmos.
#[derive(Clone, Default, Reflect, GizmoConfigGroup)]
struct OrbitCenterGizmoGroup;

#[derive(Resource, Debug, Default, Clone, Copy)]
struct CameraRigResource(CameraRig);

#[derive(Resource, Debug, Default, Clone, Copy)]
struct ViewportInteractionResource(ViewportInteraction);

/// Right-button click/drag classifier used only while atom placement is modal.
///
/// It is intentionally separate from [`ViewportInteractionResource`]: ordinary
/// right-drag orbiting remains immediate outside placement, while placement
/// must defer activation until release can distinguish a stationary-enough
/// click from navigation intent.
#[derive(Resource, Debug, Default, Clone, Copy)]
struct PlacementRightClickTrackerResource(RightClickActivationTracker);

/// Transient viewport-helper state for camera panning.
///
/// The indicator is presentational only: it marks the current orbit target
/// while an orbit, pan, or zoom input is actively using that target, making the otherwise
/// invisible orbit center discoverable. It is not part of the authoritative chemical scene
/// and is never pickable or persisted.
#[derive(Resource, Debug, Default, Clone, Copy)]
struct CameraPanIndicator {
    active: bool,
}

/// Keyboard resources bundled so the viewport system remains within Bevy's
/// system-parameter arity limit while using both physical key state and the
/// frame clock for deterministic held-key navigation rates.
#[derive(SystemParam)]
struct ViewportKeyboardInput<'w> {
    keys: Res<'w, ButtonInput<KeyCode>>,
    time: Res<'w, Time>,
}

#[derive(SystemParam)]
struct SetupAssetParams<'w> {
    meshes: ResMut<'w, Assets<Mesh>>,
    materials: ResMut<'w, Assets<StandardMaterial>>,
}

#[derive(SystemParam)]
struct HiddenBondHoverInput<'w> {
    mouse_buttons: Res<'w, ButtonInput<MouseButton>>,
    egui_wants_input: Res<'w, EguiWantsInput>,
    viewport_rect: Res<'w, ViewportRect>,
}

#[derive(SystemParam)]
struct ViewportInputEnvironment<'w> {
    mouse_buttons: Res<'w, ButtonInput<MouseButton>>,
    egui_wants_input: Res<'w, EguiWantsInput>,
    viewport_rect: Res<'w, ViewportRect>,
}

#[derive(SystemParam)]
struct ViewportInputState<'w> {
    session: ResMut<'w, SessionResource>,
    shell: ResMut<'w, ShellUiState>,
    interaction: ResMut<'w, ViewportInteractionResource>,
    placement_right_click_tracker: ResMut<'w, PlacementRightClickTrackerResource>,
    rig: ResMut<'w, CameraRigResource>,
    pan_indicator: ResMut<'w, CameraPanIndicator>,
    context_menu: ResMut<'w, ContextMenuState>,
    focus: ResMut<'w, FocusResource>,
    left_click_tracker: ResMut<'w, ViewportLeftClickTracker>,
    placement_machine: ResMut<'w, PlacementMachineResource>,
    placement_ghost: ResMut<'w, PlacementGhostResource>,
    keyboard_aim: ResMut<'w, KeyboardAimResource>,
    backend: ResMut<'w, ActiveBackendResource>,
}

#[derive(SystemParam)]
struct SceneRenderingStateParams<'w> {
    session: Res<'w, SessionResource>,
    shell: ResMut<'w, ShellUiState>,
    focus: Res<'w, FocusResource>,
    hover: Res<'w, HoverState>,
    placement_ghost: Res<'w, PlacementGhostResource>,
    placement_machine: Res<'w, PlacementMachineResource>,
}

#[derive(SystemParam)]
struct ShellUiResources<'w> {
    state: ResMut<'w, ShellUiState>,
    session: ResMut<'w, SessionResource>,
    focus: ResMut<'w, FocusResource>,
    context_menu: ResMut<'w, ContextMenuState>,
    rig: ResMut<'w, CameraRigResource>,
    viewport_rect: ResMut<'w, ViewportRect>,
    render_state: ResMut<'w, SceneRenderState>,
    placement_machine: ResMut<'w, PlacementMachineResource>,
    placement_ghost: ResMut<'w, PlacementGhostResource>,
    keyboard_aim: ResMut<'w, KeyboardAimResource>,
    left_click_tracker: ResMut<'w, ViewportLeftClickTracker>,
    hover: ResMut<'w, HoverState>,
    interaction: ResMut<'w, ViewportInteractionResource>,
    placement_right_click_tracker: ResMut<'w, PlacementRightClickTrackerResource>,
    preferences_autosave: ResMut<'w, PreferencesAutosaveState>,
    backend: ResMut<'w, ActiveBackendResource>,
    backend_selection: Res<'w, BackendSelectionResource>,
}

#[derive(Resource, Debug)]
struct SessionResource(SessionState);

impl SessionResource {
    fn new() -> Self {
        let data_version = format!(
            "{} {}; upstream {} {}; schema {}.{}.{}",
            DATA_VERSION.upstream_compilation,
            DATA_VERSION.dataset_release,
            DATA_VERSION.upstream_compilation,
            DATA_VERSION.upstream_release,
            DATA_VERSION.schema_major,
            DATA_VERSION.schema_minor,
            DATA_VERSION.schema_patch,
        );
        let metadata = MethodMetadata::new(None, None, None, None, Some(data_version));
        Self(SessionState::with_settings(
            DEFAULT_SESSION_SEED,
            crate::simulation::ThermostatSettings::default(),
            crate::domain::BondAnalysisMode::Quantum,
            crate::domain::BondAnalysisThresholds::default(),
            metadata,
        ))
    }
}

#[derive(Resource, Debug, Default, Clone)]
struct ContextMenuState {
    requested_position_physical: Option<Vec2>,
    target: Option<ShellContextMenuTarget>,
    /// Whether the open menu was explicitly invoked through the keyboard-menu
    /// shortcut. Pointer loss must not instantly close that menu: keyboard users
    /// often have no cursor inside the window at all. Pointer-invoked menus keep
    /// the long-standing cursor-loss cancellation behavior.
    opened_by_keyboard: bool,
    keyboard_focus_pending: bool,
    /// Raw resolved hit at the instant a pointer invoked the menu. This is
    /// deliberately not reconstructed from post-click focus because opening the
    /// menu may replace atom focus with molecule focus.
    invocation_hit: Option<HitTarget>,
    /// Focus exactly before `apply_context_menu_target` was allowed to mutate
    /// it. Manual formation's second endpoint is evidence from this pre-click
    /// state, never inferred after the fact.
    pre_invocation_focus: Option<Focus>,
}

fn close_context_menu_state(context_menu: &mut ContextMenuState) {
    context_menu.requested_position_physical = None;
    context_menu.target = None;
    context_menu.opened_by_keyboard = false;
    context_menu.keyboard_focus_pending = false;
    context_menu.invocation_hit = None;
    context_menu.pre_invocation_focus = None;
}

#[derive(Resource, Debug, Default)]
struct FocusResource(FocusModel);

// Selection click hygiene is tracked by the tested presentation
// `ViewportLeftClickTracker` resource rather than a shell-local press position.

#[derive(Resource, Debug, Default, Clone, Copy, PartialEq)]
struct HoverState {
    hidden_bond: Option<crate::interaction::BondId>,
}

#[derive(Resource, Debug, Default, Clone, Copy)]
struct PlacementMachineResource(PlacementStateMachine);

/// Explicit keyboard-driven aim state for atom placement.
///
/// The pure [`KeyboardAim`] machine is documented in `interaction::aim`; this
/// resource is only the shell-owned instance. Its bounds are the current
/// central viewport rectangle in primary-window physical pixels, refreshed
/// every frame so viewport resizing clamps an active crosshair. The default
/// one-pixel placeholder bounds are replaced before activation can occur and
/// are never used for placement.
#[derive(Resource, Debug, Clone, PartialEq)]
struct KeyboardAimResource(KeyboardAim);

impl Default for KeyboardAimResource {
    fn default() -> Self {
        let placeholder = crate::interaction::AimBounds::new(
            PhysicalPosition::new(0.0, 0.0),
            PhysicalPosition::new(1.0, 1.0),
        )
        .expect("the placeholder aim bounds are valid non-empty rectangles");
        Self(KeyboardAim::new(placeholder, BoundaryPolicy::Clamp))
    }
}

#[derive(Resource, Debug, Clone, Copy)]
struct PlacementGhostResource {
    point: Option<Vec3>,
    /// Candidate element display radius in world units, matching the radius
    /// policy used by rendering, picking, and the placement overlap guard.
    radius_world: f32,
    /// Whether the candidate display sphere at `point` currently touches or
    /// overlaps an existing atom (or the overlap check cannot certify it as
    /// clear). This is persistent preview state, not a notice.
    overlap_invalid: bool,
}

impl Default for PlacementGhostResource {
    fn default() -> Self {
        Self {
            point: None,
            radius_world: crate::presentation::geometry::DEFAULT_FALLBACK_ATOM_DISPLAY_RADIUS_WORLD,
            overlap_invalid: false,
        }
    }
}

#[derive(Component, Debug, Clone, Copy)]
struct AtomVisual;

#[derive(Component, Debug, Clone, Copy)]
struct BondVisual;

#[derive(Component, Debug, Clone, Copy)]
struct SelectionCue;

#[derive(Component, Debug, Clone, Copy)]
struct PlacementGhostVisual;

type VisualEntityFilter = Or<(
    With<AtomVisual>,
    With<BondVisual>,
    With<SelectionCue>,
    With<PlacementGhostVisual>,
)>;

#[derive(Resource, Debug, Clone)]
struct SceneRenderAssets {
    atom_mesh: Handle<Mesh>,
    bond_mesh: Handle<Mesh>,
    atom_outline_material: Handle<StandardMaterial>,
    bond_outline_material: Handle<StandardMaterial>,
    bond_material: Handle<StandardMaterial>,
    cached_bond_material: Handle<StandardMaterial>,
    placement_ghost_material: Handle<StandardMaterial>,
    placement_plane_material: Handle<StandardMaterial>,
    hidden_bond_hover_material: Handle<StandardMaterial>,
}

#[derive(Default)]
struct SceneMaterialCaches {
    atom: std::collections::HashMap<u16, Handle<StandardMaterial>>,
    bond_order: std::collections::BTreeMap<u8, Handle<StandardMaterial>>,
}

#[derive(Debug, Clone, PartialEq)]
struct RenderSignature {
    structure_revision: u64,
    atom_positions: Vec<(u64, [u64; 3])>,
    connectivity_generation: Option<u64>,
    connectivity_len: usize,
    connectivity_bond_orders: Vec<(u64, Option<u64>)>,
    connectivity_mode: Option<crate::domain::BondAnalysisMode>,
    active_analysis_mode: crate::domain::BondAnalysisMode,
    connectivity_current: bool,
    display_cache_current: bool,
    display_cache_generation: Option<u64>,
    display_cache_len: usize,
    display_cache_endpoints: Vec<(u64, u64)>,
    show_bonds: bool,
    color_bonds: bool,
    focus: Focus,
    hidden_bond_hover: Option<crate::interaction::BondId>,
    placement_ghost: Option<Vec3>,
    placement_ghost_radius_world: f32,
    placement_ghost_overlap_invalid: bool,
    placement_plane: Option<PlacementPlane>,
}

#[derive(Resource, Debug, Default)]
struct SceneRenderState {
    signature: Option<RenderSignature>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PendingSceneLoad {
    path: String,
    confirmed: bool,
}

/// The quantum backend this running process is configured to use. Written once
/// during startup from the loaded (or default) preferences and deliberately
/// never mutated afterwards: backend switching is restart-required, so the
/// active selection is fixed for the lifetime of the process even when the
/// user edits or reloads the pending preference mid-process. This is a
/// configuration record only — holding it does not mean the backend is
/// installed, probed, or validated.
#[derive(Resource, Debug, Default, Clone, Copy)]
struct BackendSelectionResource {
    active: BackendKind,
    // xTB-specific startup numerical configuration. It is dormant when the
    // active backend is not xTB and never mutates mid-process.
    active_xtb_electronic_temperature_override_kelvin: Option<f64>,
}

type StartupProbeLaunchFn =
    dyn Fn(BackendKind, BackendDiscoveryOptions) -> BackendProbeHandle + Send + Sync + 'static;

/// Injectable startup probe launcher. Production uses real backend discovery;
/// lifecycle tests substitute already constructed `QuantumBackend` doubles while
/// retaining the real asynchronous probe-handle/channel/runtime state machine.
#[derive(Resource, Clone)]
struct BackendProbeLauncher {
    launch: Arc<StartupProbeLaunchFn>,
}

impl Default for BackendProbeLauncher {
    fn default() -> Self {
        Self {
            launch: Arc::new(BackendProbeHandle::start_with_options),
        }
    }
}

impl BackendProbeLauncher {
    fn start(&self, kind: BackendKind, options: BackendDiscoveryOptions) -> BackendProbeHandle {
        (self.launch)(kind, options)
    }
}

type BackendRestartSpawnFn = dyn Fn() -> Result<(), String> + Send + Sync + 'static;

/// Injectable replacement-process launcher. Production spawns the current
/// executable; lifecycle tests substitute a recording or failing closure so
/// the restart/close state machine can be exercised without creating a real
/// process. A successful spawn is only a precursor to closing this process —
/// it is not evidence that the replacement finished startup or probed a
/// backend.
#[derive(Resource, Clone)]
struct BackendRestartLauncher {
    spawn: Arc<BackendRestartSpawnFn>,
}

impl Default for BackendRestartLauncher {
    fn default() -> Self {
        Self {
            spawn: Arc::new(spawn_replacement_process),
        }
    }
}

impl BackendRestartLauncher {
    fn spawn_replacement(&self) -> Result<(), String> {
        (self.spawn)()
    }
}

fn spawn_replacement_process() -> Result<(), String> {
    let executable = std::env::current_exe().map_err(|error| {
        tr_args(
            "app-backend-restart-current-executable-could-not-be-determined",
            &crate::i18n_args!("error" => error.to_string()),
        )
    })?;
    let executable_path = executable.display().to_string();
    std::process::Command::new(&executable)
        .spawn()
        .map(|_| ())
        .map_err(|error| {
            tr_args(
                "app-backend-restart-replacement-process-could-not-start",
                &crate::i18n_args!(
                    "path" => executable_path,
                    "error" => error.to_string(),
                ),
            )
        })
}

/// Startup-fixed backend runtime state. `Probing` means discovery/probe work is
/// running on a detached worker thread and no availability claim exists yet.
/// `Available` keeps the exact descriptor next to the worker coordinator so the
/// UI can distinguish probed provenance from mere preference selection;
/// `Unavailable` preserves the exact discovery or probe failure rather than
/// silently falling back to the other backend.
enum ActiveBackendState {
    Probing {
        handle: BackendProbeHandle,
    },
    Available {
        runtime: Box<BackendVerletRuntime>,
        reanalysis_runtime: Box<BackendReanalysisRuntime>,
        descriptor: BackendDescriptor,
    },
    Unavailable {
        error: String,
    },
}

/// End-position single-point evidence retained after a successful dynamics
/// commit. The request fixes atom order, nuclear identity, charge,
/// multiplicity and positions; the output carries the backend-reported matrix
/// (or its explicit absence) and calculation-level provenance. The descriptor
/// is startup probe provenance. None of this is evidence of scientific
/// accuracy for the scene.
struct CommittedQuantumOutput {
    request: SinglePointRequest,
    output: SinglePointOutput,
    descriptor: BackendDescriptor,
}

/// Exact application-owned attribution for the one manual bond-formation
/// reanalysis whose geometry edit has already been applied. The job identity
/// is the cancellation/terminal token; generation and structure revision are
/// retained separately so an authoritative edit can supersede the job without
/// interpreting backend data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PendingManualBondReanalysis {
    job_id: ReanalysisJobId,
    first_atom_id: crate::domain::AtomId,
    second_atom_id: crate::domain::AtomId,
    generation: u64,
    structure_revision: u64,
}

/// Runtime backend coordinator plus integration results that cannot be stored
/// in the simulation controller. The controller intentionally retains only a
/// force-count proof when a calculation becomes ready, so the complete
/// velocity-Verlet computation must live here until the matching commit.
#[derive(Resource)]
struct ActiveBackendResource {
    selected_kind: BackendKind,
    state: ActiveBackendState,
    ready_computation: Option<VerletStepComputation>,
    committed_quantum_output: Option<CommittedQuantumOutput>,
    /// Token-bound post-sampling RNG candidate for one in-flight or ready
    /// Langevin step. The authoritative session RNG is replaced by this
    /// candidate only after the matching step has committed successfully.
    pending_langevin_rng: Option<(CalculationToken, Xoshiro256StarStar)>,
    /// Exact token/endpoint attribution for a manual formation reanalysis
    /// started after its geometry edit. Terminal messages outside this token
    /// are bookkeeping only.
    pending_manual_bond_reanalysis: Option<PendingManualBondReanalysis>,
}

impl ActiveBackendResource {
    /// Starts the restart-fixed backend discovery/probe for `selected_kind`.
    ///
    /// The blocking discovery and real subprocess probe run on the backend probe
    /// worker thread, never on the Bevy startup/UI thread. This constructor only
    /// spawns that worker; it does not treat spawning as availability evidence.
    /// Mid-process preference changes never start another probe or silently swap
    /// the active backend.
    fn probing_at_startup(
        selected_kind: BackendKind,
        discovery_options: BackendDiscoveryOptions,
        launcher: &BackendProbeLauncher,
    ) -> Self {
        Self {
            selected_kind,
            state: ActiveBackendState::Probing {
                handle: launcher.start(selected_kind, discovery_options),
            },
            ready_computation: None,
            committed_quantum_output: None,
            pending_langevin_rng: None,
            pending_manual_bond_reanalysis: None,
        }
    }

    fn runtime(&self) -> Option<&BackendVerletRuntime> {
        match &self.state {
            ActiveBackendState::Available { runtime, .. } => Some(runtime.as_ref()),
            ActiveBackendState::Probing { .. } | ActiveBackendState::Unavailable { .. } => None,
        }
    }

    fn runtime_mut(&mut self) -> Option<&mut BackendVerletRuntime> {
        match &mut self.state {
            ActiveBackendState::Available { runtime, .. } => Some(runtime.as_mut()),
            ActiveBackendState::Probing { .. } | ActiveBackendState::Unavailable { .. } => None,
        }
    }

    fn reanalysis_runtime(&self) -> Option<&BackendReanalysisRuntime> {
        match &self.state {
            ActiveBackendState::Available {
                reanalysis_runtime, ..
            } => Some(reanalysis_runtime.as_ref()),
            ActiveBackendState::Probing { .. } | ActiveBackendState::Unavailable { .. } => None,
        }
    }

    fn reanalysis_runtime_mut(&mut self) -> Option<&mut BackendReanalysisRuntime> {
        match &mut self.state {
            ActiveBackendState::Available {
                reanalysis_runtime, ..
            } => Some(reanalysis_runtime.as_mut()),
            ActiveBackendState::Probing { .. } | ActiveBackendState::Unavailable { .. } => None,
        }
    }

    /// Whether any real Verlet OS worker is active or still physically busy.
    /// This physical-occupancy predicate is stricter than controller lifecycle
    /// state and is the relevant no-overlap gate.
    fn verlet_worker_busy_or_active(&self) -> bool {
        self.runtime()
            .is_some_and(|runtime| runtime.has_active_step() || runtime.worker_thread_busy())
    }

    /// Whether any real reanalysis OS worker is active or still physically
    /// busy, including a worker winding down after cancellation/supervision.
    fn reanalysis_worker_busy_or_active(&self) -> bool {
        self.reanalysis_runtime()
            .is_some_and(|runtime| runtime.has_active_job() || runtime.worker_thread_busy())
    }

    /// Exact-token cancellation for the pending manual reanalysis. Clearing the
    /// pending record is intentional even when the worker already finished:
    /// its queued terminal message is then strictly bookkeeping.
    fn cancel_pending_manual_bond_reanalysis(&mut self) -> bool {
        let Some(pending) = self.pending_manual_bond_reanalysis.take() else {
            return false;
        };
        self.reanalysis_runtime_mut()
            .is_some_and(|runtime| runtime.cancel_job(pending.job_id))
    }

    fn descriptor(&self) -> Option<&BackendDescriptor> {
        match &self.state {
            ActiveBackendState::Available { descriptor, .. } => Some(descriptor),
            ActiveBackendState::Probing { .. } | ActiveBackendState::Unavailable { .. } => None,
        }
    }

    fn unavailable_error(&self) -> Option<&str> {
        match &self.state {
            ActiveBackendState::Available { .. } | ActiveBackendState::Probing { .. } => None,
            ActiveBackendState::Unavailable { error } => Some(error),
        }
    }

    fn probe_in_progress(&self) -> bool {
        matches!(self.state, ActiveBackendState::Probing { .. })
    }

    fn cancel_active(&mut self) -> bool {
        self.runtime_mut()
            .is_some_and(|runtime| runtime.cancel_active())
    }

    /// Discards the commit-only Langevin RNG candidate when it belongs to
    /// `token`. A candidate for a different, newer token is never collateral
    /// damage of stale-token bookkeeping.
    fn discard_pending_langevin_rng_for_token(&mut self, token: CalculationToken) -> bool {
        if self
            .pending_langevin_rng
            .as_ref()
            .is_some_and(|(pending_token, _)| *pending_token == token)
        {
            self.pending_langevin_rng = None;
            true
        } else {
            false
        }
    }

    /// Drops transient calculations/evidence when the whole session is replaced.
    /// This does not reconstruct or reprobe the restart-fixed backend runtime.
    fn clear_session_transients(&mut self) {
        self.ready_computation = None;
        self.committed_quantum_output = None;
        self.pending_langevin_rng = None;
        let _ = self.cancel_pending_manual_bond_reanalysis();
    }
}

impl std::fmt::Debug for ActiveBackendResource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActiveBackendResource")
            .field("selected_kind", &self.selected_kind)
            .field("available", &self.descriptor().is_some())
            .field("unavailable_error", &self.unavailable_error())
            .field(
                "ready_computation_token",
                &self.ready_computation.as_ref().map(|ready| ready.token()),
            )
            .field(
                "has_committed_quantum_output",
                &self.committed_quantum_output.is_some(),
            )
            .field(
                "pending_langevin_rng_token",
                &self.pending_langevin_rng.as_ref().map(|(token, _)| *token),
            )
            .field(
                "pending_manual_bond_reanalysis",
                &self.pending_manual_bond_reanalysis,
            )
            .finish()
    }
}

/// Latest manual-reanalysis terminal notice retained only while its
/// generation/revision still describe the live scene. This keeps an honest
/// failure visible instead of letting the periodic connectivity maintenance
/// immediately replace it with a generic unavailable message.
#[derive(Debug, Clone)]
struct ManualBondReanalysisTerminalNotice {
    generation: u64,
    structure_revision: u64,
    text: String,
}

/// UI-only editing state for the authoritative total spin multiplicity. The
/// baseline records the electronic state the text was initialized from so an
/// atom edit, undo/redo, or scene load cannot leave visually stale text whose
/// parity/bound validity refers to a different electron count.
#[derive(Debug, Clone, PartialEq, Eq)]
struct TotalMultiplicityEditorState {
    text: String,
    electron_count: u64,
    authoritative_multiplicity: u32,
}

impl TotalMultiplicityEditorState {
    fn new(electron_count: u64, authoritative_multiplicity: Multiplicity) -> Self {
        Self {
            text: authoritative_multiplicity.get().to_string(),
            electron_count,
            authoritative_multiplicity: authoritative_multiplicity.get(),
        }
    }

    fn reset_for(&mut self, electron_count: u64, authoritative_multiplicity: Multiplicity) {
        if self.electron_count != electron_count
            || self.authoritative_multiplicity != authoritative_multiplicity.get()
        {
            *self = Self::new(electron_count, authoritative_multiplicity);
        }
    }
}

#[derive(Resource, Debug)]
struct ShellUiState {
    periodic_table_open: bool,
    inspector_open: bool,
    guidance_dismissed: bool,
    startup_notice_dismissed: bool,
    startup_notice_open: bool,
    startup_notice_remember: bool,
    show_bonds: bool,
    color_bonds: bool,
    show_bond_orders: bool,
    show_atom_labels: bool,
    show_charge_labels: bool,
    control_notice: Option<String>,
    analysis_notice: Option<String>,
    persistence_notice: Option<String>,
    // Aggregate diagnostic for objects the renderer had to skip, for example
    // bonds whose endpoint atoms are missing or whose geometry cannot be
    // represented. It is written only by `sync_scene_rendering` and cleared
    // when a later render no longer skips anything.
    render_notice: Option<String>,
    scene_path_text: String,
    preferences_path_text: String,
    scene_dirty: bool,
    pending_scene_load: Option<PendingSceneLoad>,
    // Explicit confirmation gate for the destructive clear-scene edit. The
    // actual deletion is still one undoable domain command; this flag is only
    // UI confirmation state and never itself represents scene selection.
    pending_scene_clear_confirmation: bool,
    pending_exit_confirmation: bool,
    exit_confirmed: bool,
    selected_element: Option<u8>,
    backend_detail_element: Option<u8>,
    element_search: String,
    add_form: Option<AddAtomForm>,
    // Validated atom payload for the placement session in progress, regardless
    // of input modality: a pointer drag started from an element cell/preview,
    // explicit keyboard aim activated from the atom configuration, or the
    // explicit continuation session created by a successful right-click
    // activation. The active modality is distinguished by
    // `KeyboardAimResource::is_active` plus the placement machine's
    // continuation flag; the payload itself remains modality-neutral because
    // every atom finishes through the same `finish_atom_placement` commit
    // boundary. Payload presence alone must therefore not be treated as proof
    // that a left-button drag is still held.
    atom_placement_payload: Option<AddAtomForm>,
    // One-frame activation request for keyboard aim-and-place, set by the
    // atom configuration button and consumed by the viewport input system,
    // which owns the camera/placement-machine state needed for activation.
    keyboard_aim_request: Option<AddAtomForm>,
    rejected_simulation_fs_total: f64,
    backlog_rejection_active: bool,
    manual_bond_reanalysis_terminal_notice: Option<ManualBondReanalysisTerminalNotice>,
    // The backend choice the user has most recently expressed — the value
    // written to the preferences file. Because backend switching is
    // restart-required, this is decoupled from `BackendSelectionResource`,
    // which records what the running process actually uses.
    pending_backend: BackendKind,
    // Explicit in-GUI confirmation gate for starting a replacement process.
    // Neither flag is itself a close request: `backend_restart_confirmed` is
    // consumed by the restart system, which sets `exit_confirmed` only after
    // the replacement process has actually spawned.
    pending_backend_restart_confirmation: bool,
    backend_restart_confirmed: bool,
    packages_changed: bool,
    package_busy: bool,
    // xTB-specific numerical preference expressed for the next process start.
    // `None` is exact provenance for no `--etemp` flag, distinct from an
    // explicit `--etemp 300` even though the pinned default is also 300 K.
    pending_xtb_electronic_temperature_override_kelvin: Option<f64>,
    total_multiplicity_editor: Option<TotalMultiplicityEditorState>,
}

#[derive(Resource, Debug, Default)]
struct PreferencesAutosaveState {
    last_saved: Option<AppPreferencesDto>,
    last_saved_path: Option<String>,
    failed_attempt: Option<(AppPreferencesDto, String)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreferencesLoadOutcome {
    Loaded { normalized_unsupported: bool },
    Missing,
}

#[derive(Resource, Debug, Clone, Copy)]
struct ViewportRect {
    min: Vec2,
    max: Vec2,
    pixels_per_point: f32,
}

impl Default for ViewportRect {
    fn default() -> Self {
        Self {
            min: Vec2::ZERO,
            max: Vec2::ZERO,
            pixels_per_point: 1.0,
        }
    }
}

fn default_scene_path() -> String {
    directories::ProjectDirs::from("dev", "interactive-qc", "interactive-qc")
        .map(|dirs| dirs.data_dir().join("scene.interactive-qc.json"))
        .unwrap_or_else(|| PathBuf::from("scene.interactive-qc.json"))
        .to_string_lossy()
        .into_owned()
}

fn default_preferences_path() -> String {
    directories::ProjectDirs::from("dev", "interactive-qc", "interactive-qc")
        .map(|dirs| dirs.config_dir().join("preferences.interactive-qc.json"))
        .unwrap_or_else(|| PathBuf::from("preferences.interactive-qc.json"))
        .to_string_lossy()
        .into_owned()
}

impl Default for ShellUiState {
    fn default() -> Self {
        Self {
            periodic_table_open: true,
            inspector_open: true,
            guidance_dismissed: false,
            startup_notice_dismissed: false,
            startup_notice_open: true,
            startup_notice_remember: false,
            show_bonds: true,
            color_bonds: false,
            show_bond_orders: false,
            show_atom_labels: false,
            show_charge_labels: false,
            control_notice: None,
            analysis_notice: None,
            persistence_notice: None,
            render_notice: None,
            scene_path_text: default_scene_path(),
            preferences_path_text: default_preferences_path(),
            scene_dirty: false,
            pending_scene_load: None,
            pending_scene_clear_confirmation: false,
            pending_exit_confirmation: false,
            exit_confirmed: false,
            selected_element: None,
            backend_detail_element: None,
            element_search: String::new(),
            add_form: None,
            atom_placement_payload: None,
            keyboard_aim_request: None,
            rejected_simulation_fs_total: 0.0,
            backlog_rejection_active: false,
            manual_bond_reanalysis_terminal_notice: None,
            pending_backend: BackendKind::default(),
            pending_backend_restart_confirmation: false,
            backend_restart_confirmed: false,
            packages_changed: false,
            package_busy: false,
            pending_xtb_electronic_temperature_override_kelvin: None,
            total_multiplicity_editor: None,
        }
    }
}

fn apply_camera_to_transform(rig: &CameraRig, transform: &mut Transform) {
    transform.translation = rig.position();
    transform.rotation = rig.rotation();
}

fn cursor_position_in_egui_points(
    cursor_logical: Vec2,
    window_scale_factor: f32,
    pixels_per_point: f32,
) -> Vec2 {
    if window_scale_factor.is_finite()
        && window_scale_factor > 0.0
        && pixels_per_point.is_finite()
        && pixels_per_point > 0.0
    {
        cursor_logical * (window_scale_factor / pixels_per_point)
    } else {
        cursor_logical
    }
}

/// Center of the shell viewport rectangle in physical window pixels.
///
/// `ViewportRect` is stored in egui points. Multiplying by egui's current
/// pixels-per-point therefore yields physical pixels directly; no native-window
/// scale-factor conversion is needed at this step. `None` is returned for an
/// empty, non-finite, or invalidly scaled rectangle.
fn viewport_center_physical(viewport_rect: ViewportRect) -> Option<Vec2> {
    let size = viewport_rect.max - viewport_rect.min;
    if !viewport_rect.min.is_finite()
        || !viewport_rect.max.is_finite()
        || size.x <= 0.0
        || size.y <= 0.0
        || !viewport_rect.pixels_per_point.is_finite()
        || viewport_rect.pixels_per_point <= 0.0
    {
        return None;
    }
    let center_egui_points = (viewport_rect.min + viewport_rect.max) * 0.5;
    let center_physical = center_egui_points * viewport_rect.pixels_per_point;
    center_physical.is_finite().then_some(center_physical)
}

/// Maximum useful scrolling height for a floating side-panel window.
///
/// Auto-sized egui windows otherwise have no intrinsic content-height limit, so
/// a scroll area inside one can expand instead of scrolling. The bottom control
/// bar has already been subtracted from `Context::available_rect` when this is
/// evaluated; the small additional margin covers window title/frame decoration.
/// The floor keeps the control usable on very short windows rather than
/// collapsing the scroll area to zero.
fn floating_panel_scroll_max_height(ctx: &egui::Context) -> f32 {
    const WINDOW_CHROME_MARGIN_POINTS: f32 = 32.0;
    const MIN_USABLE_SCROLL_HEIGHT_POINTS: f32 = 120.0;
    (ctx.available_rect().height() - WINDOW_CHROME_MARGIN_POINTS)
        .max(MIN_USABLE_SCROLL_HEIGHT_POINTS)
}

fn interaction_ray_from_viewport(
    camera: &Camera,
    transform: &Transform,
    position_logical: Vec2,
) -> Option<InteractionRay> {
    let global = GlobalTransform::from(*transform);
    let ray = camera.viewport_to_world(&global, position_logical).ok()?;
    InteractionRay::new(ray.origin, ray.direction.as_vec3()).ok()
}

fn shell_connectivity_currentness_report(
    session: &SessionState,
) -> crate::presentation::ui_common::ConnectivityCurrentnessReport {
    evaluate_connectivity_currentness(ConnectivityCurrentnessInput::new(
        session.scene().connectivity_status(),
        CalculationGeneration(session.calculation_generation()),
        session.bond_analysis_mode(),
        session.scene().derived_connectivity().last_thresholds(),
        session.bond_analysis_thresholds(),
    ))
}

fn connectivity_is_current(session: &SessionState) -> bool {
    shell_connectivity_currentness_report(session).is_current()
}

fn shell_connectivity_currentness_warning(session: &SessionState) -> Option<String> {
    let report = shell_connectivity_currentness_report(session);
    (!report.is_current()).then(|| report.summary())
}

fn renderable_display_connectivity_cache(
    session: &SessionState,
) -> Option<&crate::session::DisplayConnectivityCache> {
    // `connectivity_cache_requires_stale_label` is deliberately not used here:
    // it labels the domain connectivity cache when an integration chooses to
    // show that cache stale. This shell never renders the domain cache unless
    // it is current; what it shows instead is the session's distinct
    // display-only cache, which already carries its own explicit thin/translucent
    // styling and display-only notice rather than a staleness evaluation.
    if connectivity_is_current(session) || !session.display_connectivity_cache_is_current() {
        None
    } else {
        session.display_connectivity_cache()
    }
}

fn graph_snapshot_from_session(session: &SessionState) -> GraphSnapshot {
    let scene = session.scene();
    let atoms: Vec<_> = scene
        .atoms()
        .map(|atom| interaction_atom_id(atom.id()))
        .collect();
    // `scene_interaction_graph` is deliberately not used here: its connectivity
    // policy does not model the shell's thresholds-aware currentness predicate,
    // so bond inclusion must be gated by `connectivity_is_current` exactly.
    let bonds: Vec<_> = if connectivity_is_current(session) {
        scene
            .derived_connectivity()
            .bonds()
            .map(|bond| {
                (
                    interaction_bond_id(bond.id()),
                    interaction_atom_id(bond.endpoints().first()),
                    interaction_atom_id(bond.endpoints().second()),
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    GraphSnapshot::new(&atoms, &bonds).unwrap_or_else(|_| GraphSnapshot::empty())
}

fn context_menu_target_from_focus(focus: &Focus) -> Option<ShellContextMenuTarget> {
    match focus {
        Focus::Empty => None,
        Focus::Atom(atom) => Some(ShellContextMenuTarget::Atom(*atom)),
        Focus::Bond(bond) => Some(ShellContextMenuTarget::Bond(*bond)),
        Focus::Molecule { anchor, members } => Some(ShellContextMenuTarget::Molecule {
            anchor: *anchor,
            members: members.clone(),
        }),
    }
}

/// Revalidates and refreshes the immutable object identity captured for an
/// open menu without consulting current focus. Molecule membership is derived
/// data and follows the anchored component, exactly like molecule focus;
/// missing atoms and stale/missing derived bonds invalidate the menu target.
fn refresh_context_menu_target(
    session: &SessionState,
    target: &ShellContextMenuTarget,
) -> Option<ShellContextMenuTarget> {
    let scene = session.scene();
    match target {
        ShellContextMenuTarget::EmptySpace => Some(ShellContextMenuTarget::EmptySpace),
        ShellContextMenuTarget::Atom(atom) => {
            let exists = domain_atom_id(*atom)
                .ok()
                .is_some_and(|atom_id| scene.atom(atom_id).is_some());
            exists.then(|| target.clone())
        }
        ShellContextMenuTarget::Bond(bond) => {
            let exists = connectivity_is_current(session)
                && domain_bond_id(*bond)
                    .ok()
                    .is_some_and(|bond_id| scene.derived_connectivity().bond(bond_id).is_some());
            exists.then(|| target.clone())
        }
        ShellContextMenuTarget::Molecule { anchor, .. } => {
            let graph = graph_snapshot_from_session(session);
            graph
                .connected_component(*anchor)
                .map(|members| ShellContextMenuTarget::Molecule {
                    anchor: *anchor,
                    members,
                })
        }
    }
}

fn focus_summary(focus: &Focus) -> String {
    match focus {
        Focus::Empty => tr("app-focus-summary-empty-space").to_owned(),
        Focus::Atom(atom) => tr_args(
            "app-focus-summary-atom",
            &crate::i18n_args!("atom" => (atom).to_string()),
        ),
        Focus::Bond(bond) => tr_args(
            "app-focus-summary-derived-bond",
            &crate::i18n_args!("bond" => (bond).to_string()),
        ),
        Focus::Molecule { anchor, members } => tr_args(
            "app-focus-summary-molecule-anchored-atom",
            &crate::i18n_args!("anchor" => (anchor).to_string(), "value" => (members.len()).to_string()),
        ),
    }
}

fn focus_for_context_menu_target(target: &ShellContextMenuTarget) -> Focus {
    match target {
        ShellContextMenuTarget::EmptySpace => Focus::Empty,
        ShellContextMenuTarget::Atom(atom) => Focus::Atom(*atom),
        ShellContextMenuTarget::Bond(bond) => Focus::Bond(*bond),
        ShellContextMenuTarget::Molecule { anchor, members } => Focus::Molecule {
            anchor: *anchor,
            members: members.clone(),
        },
    }
}

fn atom_position_signature(scene: &ChemicalScene) -> Vec<(u64, [u64; 3])> {
    scene
        .atoms()
        .map(|atom| {
            (
                atom.id().get(),
                [
                    atom.position().x().value().to_bits(),
                    atom.position().y().value().to_bits(),
                    atom.position().z().value().to_bits(),
                ],
            )
        })
        .collect()
}

fn pick_hit(session: &SessionState, ray: InteractionRay, show_bonds: bool) -> Option<ResolvedHit> {
    let scene = session.scene();
    // The presentation default settings exactly match the shell's picking
    // geometry: the same atom radius policy, the same visible/hidden bond hit
    // radii, and the current-only connectivity use policy.
    let settings = ViewportVisualSettings {
        show_bonds,
        ..ViewportVisualSettings::default()
    };
    let active_mode = session.bond_analysis_mode();
    let current_generation = CalculationGeneration(session.calculation_generation());
    match scene_pick_shapes(scene, settings, active_mode, current_generation) {
        Ok(mut shapes) => {
            if !connectivity_is_current(session) {
                // The presentation connectivity policy does not model the
                // shell's thresholds-aware currentness predicate. In the common
                // stale/superseded/wrong-mode cases that policy already omitted
                // every bond target; clearing here additionally enforces the
                // exact shell gate instead of widening it.
                shapes.bonds.clear();
            }
            let mut hits = Vec::<PickHit>::new();
            for atom in &shapes.atoms {
                match ray_atom_sphere_hit(ray, atom.atom, atom.center, atom.radius_world) {
                    Ok(Some(hit)) => hits.push(hit),
                    Ok(None) => {}
                    Err(error) => {
                        warn!(
                            "atom {} analytic pick test failed and was skipped: {error}",
                            atom.atom
                        );
                    }
                }
            }
            for bond in &shapes.bonds {
                let bond_hit = match bond.visibility {
                    BondHitVisibility::Visible => ray_cylinder_bond_hit(
                        ray,
                        bond.bond,
                        bond.first,
                        bond.second,
                        bond.hit_radius_world,
                        bond.visibility,
                    ),
                    BondHitVisibility::HiddenBond => ray_capsule_bond_hit(
                        ray,
                        bond.bond,
                        bond.first,
                        bond.second,
                        bond.hit_radius_world,
                        bond.visibility,
                    ),
                };
                match bond_hit {
                    Ok(Some(hit)) => hits.push(hit),
                    Ok(None) => {}
                    Err(error) => {
                        warn!(
                            "derived bond {} analytic pick test failed and was skipped: {error}",
                            bond.bond
                        );
                    }
                }
            }
            resolve_pick(&hits)
        }
        Err(error) => {
            warn!(
                "analytic pick geometry could not be built for the whole scene ({error}); picking falls back to per-object geometry so representable objects remain selectable"
            );
            pick_hit_per_object_fallback(session, ray, show_bonds)
        }
    }
}

/// Per-object picking fallback used only when wholesale pick-geometry
/// construction fails, for example when one atom position lies outside the
/// representable world range. Objects that cannot be converted are skipped
/// individually with diagnostics rather than silently, preserving the behavior
/// that every other object remains pickable instead of failing the whole pick.
fn pick_hit_per_object_fallback(
    session: &SessionState,
    ray: InteractionRay,
    show_bonds: bool,
) -> Option<ResolvedHit> {
    let scene = session.scene();
    let radius_policy = AtomDisplayRadiusPolicy::default();
    let mut hits = Vec::<PickHit>::new();

    for atom in scene.atoms() {
        let center = match atom_world_position(atom.position()) {
            Ok(center) => center,
            Err(error) => {
                warn!(
                    "atom {} position is not representable for picking and the atom was skipped: {error}",
                    atom.id()
                );
                continue;
            }
        };
        let radius = match radius_policy.radius_for_atomic_number(atom.species().z()) {
            Ok(radius) => radius,
            Err(error) => {
                warn!(
                    "atom {} display radius was unavailable for picking and the atom was skipped: {error}",
                    atom.id()
                );
                continue;
            }
        };
        match ray_atom_sphere_hit(
            ray,
            interaction_atom_id(atom.id()),
            center,
            radius.radius_world,
        ) {
            Ok(Some(hit)) => hits.push(hit),
            Ok(None) => {}
            Err(error) => {
                warn!(
                    "atom {} analytic pick test failed and was skipped: {error}",
                    atom.id()
                );
            }
        }
    }

    let bond_visibility = if show_bonds {
        BondHitVisibility::Visible
    } else {
        BondHitVisibility::HiddenBond
    };
    let bond_hit_radius = if show_bonds {
        DEFAULT_BOND_DISPLAY_RADIUS_WORLD
    } else {
        HIDDEN_BOND_HIT_RADIUS_WORLD
    };
    if connectivity_is_current(session) {
        for bond in scene.derived_connectivity().bonds() {
            let (first_world, second_world) =
                match bond_endpoint_world_positions(scene, bond.endpoints()) {
                    Ok(endpoints) => endpoints,
                    Err(error) => {
                        warn!(
                            "derived bond {} was skipped for picking: {error}",
                            bond.id()
                        );
                        continue;
                    }
                };
            let bond_hit = if show_bonds {
                ray_cylinder_bond_hit(
                    ray,
                    interaction_bond_id(bond.id()),
                    first_world,
                    second_world,
                    bond_hit_radius,
                    bond_visibility,
                )
            } else {
                ray_capsule_bond_hit(
                    ray,
                    interaction_bond_id(bond.id()),
                    first_world,
                    second_world,
                    bond_hit_radius,
                    bond_visibility,
                )
            };
            match bond_hit {
                Ok(Some(hit)) => hits.push(hit),
                Ok(None) => {}
                Err(error) => {
                    warn!(
                        "derived bond {} analytic pick test failed and was skipped: {error}",
                        bond.id()
                    );
                }
            }
        }
    }

    resolve_pick(&hits)
}

fn pick_target(session: &SessionState, ray: InteractionRay, show_bonds: bool) -> Option<HitTarget> {
    pick_hit(session, ray, show_bonds).map(|hit| hit.target)
}

fn focus_placement_point(session: &SessionState, focus: &Focus) -> Option<Vec3> {
    let graph = graph_snapshot_from_session(session);
    // `interaction_atom_positions` is deliberately not used here: it fails the
    // whole map on the first unrepresentable position, while the shell's
    // placement anchor skips only the unrepresentable atoms.
    let positions: BTreeMap<_, _> = session
        .scene()
        .atoms()
        .filter_map(|atom| {
            atom_world_position(atom.position())
                .ok()
                .map(|position| (interaction_atom_id(atom.id()), position))
        })
        .collect();
    focus_point(focus, &graph, &positions)
}

fn keyboard_placement_point(
    session: &SessionState,
    base: Vec3,
    plane_right: Vec3,
    plane_up: Vec3,
) -> Option<Vec3> {
    if !base.is_finite() || !plane_right.is_finite() || !plane_up.is_finite() {
        return None;
    }
    let right = plane_right.try_normalize()?;
    let up = plane_up.try_normalize()?;
    let positions: Vec<_> = session
        .scene()
        .atoms()
        .filter_map(|atom| atom_world_position(atom.position()).ok())
        .collect();
    let overlaps = |point: Vec3| {
        positions
            .iter()
            .any(|position| position.distance(point) <= KEYBOARD_PLACEMENT_OVERLAP_TOLERANCE_WORLD)
    };
    if !overlaps(base) {
        return Some(base);
    }

    const DIRECTIONS: [(f32, f32); 8] = [
        (1.0, 0.0),
        (0.0, 1.0),
        (-1.0, 0.0),
        (0.0, -1.0),
        (1.0, 1.0),
        (-1.0, 1.0),
        (-1.0, -1.0),
        (1.0, -1.0),
    ];
    for ring in 1..=KEYBOARD_PLACEMENT_MAX_RING {
        let distance = ring as f32 * KEYBOARD_PLACEMENT_STEP_WORLD;
        for (right_scale, up_scale) in DIRECTIONS {
            let Some(direction) = (right * right_scale + up * up_scale).try_normalize() else {
                continue;
            };
            let candidate = base + direction * distance;
            if candidate.is_finite() && !overlaps(candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

/// Result of the atom-placement commit boundary.
///
/// `RetryAtOtherPoint` is used only for rejections caused by the candidate
/// coordinates themselves (most importantly display-sphere overlap). Such a
/// rejection does not invalidate the element/isotope/electron/multiplicity
/// payload, so explicit continuation may remain armed and revalidate a later
/// point. All other failures are terminal for the continuation session because
/// they indicate invalid form/scene/input state or an inability to certify the
/// commit.
#[derive(Debug, Clone, PartialEq)]
enum AtomPlacementFinishResult {
    Committed {
        notice: String,
    },
    Rejected {
        notice: String,
        retry_at_other_point: bool,
    },
}

impl AtomPlacementFinishResult {
    fn notice(&self) -> &str {
        match self {
            Self::Committed { notice } | Self::Rejected { notice, .. } => notice,
        }
    }

    fn retry_at_other_point(&self) -> bool {
        match self {
            Self::Committed { .. } => false,
            Self::Rejected {
                retry_at_other_point,
                ..
            } => *retry_at_other_point,
        }
    }

    fn into_notice(self) -> String {
        match self {
            Self::Committed { notice } | Self::Rejected { notice, .. } => notice,
        }
    }
}

fn finish_atom_placement_result(
    session: &mut crate::session::SessionState,
    form: &AddAtomForm,
    point: Vec3,
) -> AtomPlacementFinishResult {
    let position = match Position::new(f64::from(point.x), f64::from(point.y), f64::from(point.z)) {
        Ok(position) => position,
        Err(error) => {
            return AtomPlacementFinishResult::Rejected {
                notice: tr_args(
                    "app-atom-placement-placement-position-invalid",
                    &crate::i18n_args!("error" => (error).to_string()),
                ),
                retry_at_other_point: true,
            };
        }
    };
    // Enforce the placement-only display-sphere rule at the commit boundary,
    // before form finishing, velocity sampling/RNG consumption, ID allocation,
    // or any authoritative mutation. This deliberately uses the same default
    // radius policy as the live renderer and picker; it is not a scientific
    // collision model and does not guard movement, dynamics, or loaded scenes.
    match first_display_sphere_overlap(
        session.scene(),
        u16::from(form.atomic_number()),
        point,
        AtomDisplayRadiusPolicy::default(),
    ) {
        Ok(None) => {}
        Ok(Some(overlap)) => {
            return AtomPlacementFinishResult::Rejected {
                notice: placement_overlap_failure_message(
                    &crate::presentation::placement_overlap::PlacementOverlapCheckError::Overlap(
                        overlap,
                    ),
                ),
                retry_at_other_point: true,
            };
        }
        Err(error) => {
            return AtomPlacementFinishResult::Rejected {
                notice: placement_overlap_failure_message(&error),
                retry_at_other_point: false,
            };
        }
    }
    let total_electron_count = session.scene().electronic_state().total_electron_count();
    let validation_context = FinishContext::new(position, Velocity::zero(), total_electron_count);
    let validated = match form.finish(validation_context) {
        Ok(addition) => addition,
        Err(errors) => {
            return AtomPlacementFinishResult::Rejected {
                notice: tr_args(
                    "app-atom-placement-atom-added-form-invalid",
                    &crate::i18n_args!("errors" => (errors).to_string()),
                ),
                retry_at_other_point: false,
            };
        }
    };
    let mass = match AtomicMass::new(validated.isotope().atomic_mass.mass_u) {
        Ok(mass) => mass,
        Err(error) => {
            return AtomPlacementFinishResult::Rejected {
                notice: tr_args(
                    "app-atom-placement-atom-added-tabulated-neutral-atomic-mass-invalid",
                    &crate::i18n_args!("error" => (error).to_string()),
                ),
                retry_at_other_point: false,
            };
        }
    };
    let rng_backup = session.rng_mut().clone();
    let velocity = match sample_initial_velocity_components(mass, session.rng_mut()) {
        Ok(velocity) => velocity.to_domain_velocity(),
        Err(error) => {
            *session.rng_mut() = rng_backup;
            return AtomPlacementFinishResult::Rejected {
                notice: tr_args(
                    "app-atom-placement-atom-added-maxwell-boltzmann-initial-velocity-sampling-failed",
                    &crate::i18n_args!("error" => (error).to_string()),
                ),
                retry_at_other_point: false,
            };
        }
    };
    let context = FinishContext::new(position, velocity, total_electron_count);
    let addition = match form.finish(context) {
        Ok(addition) => addition,
        Err(errors) => {
            *session.rng_mut() = rng_backup;
            return AtomPlacementFinishResult::Rejected {
                notice: tr_args(
                    "app-atom-placement-atom-added-form-invalid",
                    &crate::i18n_args!("errors" => (errors).to_string()),
                ),
                retry_at_other_point: false,
            };
        }
    };
    match session.apply_command(addition.to_domain_command()) {
        Ok(_) => AtomPlacementFinishResult::Committed {
            notice: tr_args(
                "app-atom-placement-added-independent-maxwell-boltzmann-velocity-components-backend-support",
                &crate::i18n_args!("value" => (form.element().symbol).to_string(), "value-2" => (addition.isotope().mass_number).to_string(), "value-3" => format!("{:.2}", point.x), "value-4" => format!("{:.2}", point.y), "value-5" => format!("{:.2}", point.z)),
            ),
        },
        Err(error) => {
            *session.rng_mut() = rng_backup;
            AtomPlacementFinishResult::Rejected {
                notice: tr_args(
                    "app-atom-placement-atom-added-scene-rejected-command",
                    &crate::i18n_args!("error" => (error).to_string()),
                ),
                retry_at_other_point: false,
            }
        }
    }
}

fn finish_atom_placement(
    session: &mut crate::session::SessionState,
    form: &AddAtomForm,
    point: Vec3,
) -> String {
    finish_atom_placement_result(session, form, point).into_notice()
}

fn record_rejected_simulation_time(shell: &mut ShellUiState, rejected_fs: f64) {
    if rejected_fs > 0.0 || rejected_fs.is_nan() {
        shell.rejected_simulation_fs_total =
            if shell.rejected_simulation_fs_total.is_finite() && rejected_fs.is_finite() {
                let total = shell.rejected_simulation_fs_total + rejected_fs;
                if total.is_finite() {
                    total
                } else {
                    f64::INFINITY
                }
            } else {
                f64::INFINITY
            };
        if !shell.backlog_rejection_active {
            shell.control_notice = Some(
                tr("app-backlog-fixed-step-simulation-backlog-full-some-requested-simulation")
                    .to_owned(),
            );
        }
        shell.backlog_rejection_active = true;
    } else {
        shell.backlog_rejection_active = false;
    }
}

/// Compact finite femtosecond formatting for primary backlog UI.
///
/// The stored total remains an `f64`; this helper only controls the visible
/// summary. Large magnitudes use four significant digits in scientific
/// notation instead of a long run of positional digits that visually implies
/// false integer precision. Small magnitudes retain millifemtosecond display
/// precision because controller timesteps are commonly edited at that scale.
fn compact_femtoseconds_text(total_fs: f64) -> String {
    debug_assert!(total_fs.is_finite());
    let magnitude = total_fs.abs();
    if magnitude >= 1.0e6 || (magnitude > 0.0 && magnitude < 0.001) {
        let raw = format!("{total_fs:.3e}");
        let Some((mantissa, exponent)) = raw.split_once('e') else {
            return raw;
        };
        let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
        format!("{mantissa}e{exponent}")
    } else {
        format!("{total_fs:.3}")
    }
}

fn compact_fixed_three_decimals(value: f64) -> String {
    let mut text = format!("{value:.3}");
    while text.contains('.') && text.ends_with('0') {
        text.pop();
    }
    if text.ends_with('.') {
        text.pop();
    }
    text
}

/// Human-scale time equivalent for large femtosecond backlog totals.
///
/// This is only a unit conversion of the same rejected requested-time total,
/// never an additional measurement or a scheduling guarantee. Very small
/// values remain femtosecond-only because a converted value would be less
/// readable without adding information.
fn scaled_rejected_time_equivalent(total_fs: f64) -> Option<String> {
    if !total_fs.is_finite() {
        return None;
    }
    let seconds = total_fs * 1.0e-15;
    if seconds >= 1.0 {
        Some(format!("{} s", compact_fixed_three_decimals(seconds)))
    } else if seconds >= 1.0e-3 {
        Some(format!(
            "{} ms",
            compact_fixed_three_decimals(seconds * 1.0e3)
        ))
    } else if seconds >= 1.0e-6 {
        Some(format!(
            "{} µs",
            compact_fixed_three_decimals(seconds * 1.0e6)
        ))
    } else {
        None
    }
}

fn rejected_simulation_time_text(total_fs: f64) -> String {
    if total_fs.is_finite() {
        let total = format!("{} fs", compact_femtoseconds_text(total_fs));
        match scaled_rejected_time_equivalent(total_fs) {
            Some(equivalent) => tr_args(
                "app-backpressure-rejected-time-with-equivalent",
                &crate::i18n_args!("total" => total, "equivalent" => equivalent),
            ),
            None => tr_args(
                "app-backpressure-rejected-time",
                &crate::i18n_args!("total" => total),
            ),
        }
    } else {
        tr("app-backlog-backpressure-rejected-requested-time-accumulated-amount-overflowed")
            .to_owned()
    }
}

fn ordered_step_count_text(count: usize) -> String {
    if count == 1 {
        tr("app-ordered-step-count-one")
    } else {
        tr_args(
            "app-ordered-step-count-other",
            &crate::i18n_args!("count" => count.to_string()),
        )
    }
}

fn atom_count_text(count: usize) -> String {
    if count == 1 {
        tr("app-atom-count-one")
    } else {
        tr_args(
            "app-atom-count-other",
            &crate::i18n_args!("count" => count.to_string()),
        )
    }
}

fn rejected_backlog_explanation_text(
    total_fs: f64,
    queued_steps: usize,
    backlog_capacity: usize,
) -> String {
    tr_args(
        "app-backlog-accepted-queue-maximum-rejection-bounded-backlog-backpressure-newly",
        &crate::i18n_args!("value" => (rejected_simulation_time_text(total_fs)).to_string(), "value-2" => (ordered_step_count_text(queued_steps)).to_string(), "backlog-capacity" => (backlog_capacity).to_string()),
    )
}

/// Round-trip finite representation shown only in the explicit backlog-details
/// affordance. This avoids conflating the accumulated requested-time measure
/// with the separate count of accepted queued steps, while honestly labeling
/// the primary summary as rounded.
fn exact_rejected_simulation_time_detail_text(total_fs: f64) -> String {
    if total_fs.is_finite() {
        tr_args(
            "app-backlog-finite-accumulated-rejected-requested-simulation-time-femtoseconds",
            &crate::i18n_args!("total" => format!("{:e} fs", total_fs)),
        )
    } else {
        tr("app-backlog-accumulated-rejected-requested-simulation-time-overflowed-finite")
            .to_owned()
    }
}

fn placement_cancellation_text(reason: crate::interaction::PlacementCancelReason) -> String {
    match reason {
        crate::interaction::PlacementCancelReason::UserCancelled => {
            tr("app-placement-cancelled-user")
        }
        crate::interaction::PlacementCancelReason::UiCaptured => {
            tr("app-placement-atom-placement-cancelled-drop-occurred-over-ui")
        }
        crate::interaction::PlacementCancelReason::OutsideViewport => {
            tr("app-placement-atom-placement-cancelled-drop-occurred-outside-viewport")
        }
        crate::interaction::PlacementCancelReason::NavigationInterrupted => {
            tr("app-placement-atom-placement-cancelled-camera-navigation-started")
        }
        crate::interaction::PlacementCancelReason::NoPlaneIntersection => {
            tr("app-placement-atom-placement-cancelled-placement-ray-did-intersect")
        }
    }
}

/// Updates the persistent ghost preview state for one candidate point.
///
/// The ghost radius is the candidate element's display radius under the same
/// default policy used by rendering, picking, and the commit-time overlap
/// guard, so the translucent sphere shows exactly the volume the overlap rule
/// will test. `overlap_invalid` mirrors the same `first_display_sphere_overlap`
/// check used at the commit boundary; a check that cannot certify the point as
/// clear is treated as invalid (fail-closed) rather than skipped. This is
/// preview feedback only: confirmation always revalidates inside
/// [`finish_atom_placement`], so a stale preview can never authorize a drop.
fn update_placement_ghost_preview(
    session: &crate::session::SessionState,
    shell: &ShellUiState,
    ghost: &mut PlacementGhostResource,
    point: Vec3,
) {
    ghost.point = Some(point);
    let radius_policy = AtomDisplayRadiusPolicy::default();
    let Some(form) = shell.atom_placement_payload.as_ref() else {
        ghost.radius_world =
            crate::presentation::geometry::DEFAULT_FALLBACK_ATOM_DISPLAY_RADIUS_WORLD;
        ghost.overlap_invalid = false;
        return;
    };
    let candidate_z = u16::from(form.atomic_number());
    ghost.radius_world = radius_policy
        .radius_for_atomic_number(candidate_z)
        .map(|radius| radius.radius_world)
        .unwrap_or(crate::presentation::geometry::DEFAULT_FALLBACK_ATOM_DISPLAY_RADIUS_WORLD);
    ghost.overlap_invalid = !matches!(
        first_display_sphere_overlap(session.scene(), candidate_z, point, radius_policy),
        Ok(None)
    );
}

/// Commit outcome classification needed by explicit continuation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlacementCommitStatus {
    /// No authoritative placement commit was attempted or completed.
    NoCommit,
    /// The authoritative scene revision changed.
    Committed,
    /// The candidate point was rejected but the payload itself remains valid
    /// input and may be retried at another point.
    RetryableRejection,
    /// The payload/scene/input state failed validation or certification, so
    /// continuation must end fail-closed.
    TerminalRejection,
}

/// Applies one placement-machine effect to shell/session state.
///
/// Returns the commit classification for a `Placed` effect (`NoCommit` for all
/// other effects). `retain_payload_on_place` is used exclusively by explicit
/// continuation activations: the pure machine has already decided that the
/// activation is placeable, but the payload must remain available for the next
/// activation. Ordinary drag/keyboard drops pass `false` and retain the
/// established one-shot consume-on-place behavior.
fn handle_placement_effect(
    effect: PlacementEffect,
    session: &mut crate::session::SessionState,
    shell: &mut ShellUiState,
    ghost: &mut PlacementGhostResource,
    retain_payload_on_place: bool,
) -> PlacementCommitStatus {
    let mut commit_status = PlacementCommitStatus::NoCommit;
    match effect {
        PlacementEffect::Ignored => {}
        PlacementEffect::GhostHidden => {
            ghost.point = None;
            ghost.overlap_invalid = false;
        }
        PlacementEffect::GhostMoved { point, .. } => {
            update_placement_ghost_preview(session, shell, ghost, point);
        }
        PlacementEffect::Placed { point, .. } => {
            ghost.point = None;
            ghost.overlap_invalid = false;
            let form = if retain_payload_on_place {
                shell.atom_placement_payload.clone()
            } else {
                shell.atom_placement_payload.take()
            };
            if let Some(form) = form {
                let revision_before = session.scene().structure_revision();
                let finish_result = finish_atom_placement_result(session, &form, point);
                shell.control_notice = Some(finish_result.notice().to_owned());
                if session.scene().structure_revision() != revision_before {
                    shell.scene_dirty = true;
                    commit_status = PlacementCommitStatus::Committed;
                } else if finish_result.retry_at_other_point() {
                    commit_status = PlacementCommitStatus::RetryableRejection;
                } else {
                    commit_status = PlacementCommitStatus::TerminalRejection;
                }
            }
        }
        PlacementEffect::Cancelled { reason } => {
            ghost.point = None;
            ghost.overlap_invalid = false;
            shell.atom_placement_payload = None;
            shell.control_notice = Some(placement_cancellation_text(reason));
        }
    }
    commit_status
}

/// Completes a pointer-driven placement release and immediately transfers its
/// effect into session/shell state.
///
/// This function deliberately does not return the placement effect for later
/// handling. A successful drop removes the machine's active state before the
/// payload is consumed, so deferring the effect even briefly makes the release
/// indistinguishable from an inactive stale drag and can silently discard the
/// atom payload. Handling the effect inside the release boundary preserves the
/// drop's authoritative meaning. Cancellation outside the viewport or over UI
/// follows the same machine decision as before; no fallback placement point is
/// invented.
fn complete_pointer_placement_release(
    placement_machine: &mut PlacementStateMachine,
    current_ray: Option<InteractionRay>,
    position: Vec2,
    gate: InputGate,
    session: &mut crate::session::SessionState,
    shell: &mut ShellUiState,
    ghost: &mut PlacementGhostResource,
) {
    if placement_machine.is_active() {
        let effect = match current_ray {
            Some(ray) => {
                placement_machine.handle_event(PlacementEvent::Drop { position, ray }, gate)
            }
            None => placement_machine.handle_event(PlacementEvent::Cancel, gate),
        };
        handle_placement_effect(effect, session, shell, ghost, false);
    } else if shell.atom_placement_payload.take().is_some() {
        ghost.point = None;
        ghost.overlap_invalid = false;
        shell.control_notice = Some(
            tr("app-placement-atom-placement-cancelled-drag-released-entering-viewport").to_owned(),
        );
    }
}

/// Handles a stationary-enough right-button release as an explicit
/// place-and-continue activation.
///
/// The activation intentionally reuses the same captured placement plane,
/// activation gate, ray intersection rule, overlap enforcement, form finishing,
/// velocity sampling, and authoritative command boundary as an ordinary drop.
/// A machine-accepted activation keeps continuation active after a successful
/// commit. A point-only rejection such as display-sphere overlap also keeps it
/// active because the payload is still valid input and every later click is
/// revalidated. Form/scene/input-validation or certification failures end the
/// placement fail-closed while preserving the exact failure notice produced by
/// the commit boundary.
#[allow(clippy::too_many_arguments)]
fn complete_right_click_placement_activation(
    placement_machine: &mut PlacementStateMachine,
    current_ray: Option<InteractionRay>,
    position: Vec2,
    gate: InputGate,
    session: &mut crate::session::SessionState,
    shell: &mut ShellUiState,
    ghost: &mut PlacementGhostResource,
) {
    if !placement_machine.is_active() {
        return;
    }

    let effect = match current_ray {
        Some(ray) => {
            placement_machine.handle_event(PlacementEvent::PlaceAndContinue { position, ray }, gate)
        }
        None => placement_machine.handle_event(PlacementEvent::Cancel, gate),
    };
    let retain_payload = placement_machine.is_continuation_active();
    let commit_status = handle_placement_effect(effect, session, shell, ghost, retain_payload);

    if matches!(effect, PlacementEffect::Placed { .. }) {
        match commit_status {
            PlacementCommitStatus::Committed => {
                if let Some(notice) = shell.control_notice.take() {
                    shell.control_notice = Some(tr_args(
                        "app-atom-placement-continuation-active",
                        &crate::i18n_args!("notice" => notice),
                    ));
                }
            }
            PlacementCommitStatus::RetryableRejection => {
                // Overlap/position rejection did not mutate the scene or consume
                // the form. Continuation remains armed; append the same modal
                // ending instructions so the retained ghost is not mysterious.
                if let Some(notice) = shell.control_notice.take() {
                    shell.control_notice = Some(tr_args(
                        "app-atom-placement-continuation-active",
                        &crate::i18n_args!("notice" => notice),
                    ));
                }
            }
            PlacementCommitStatus::NoCommit | PlacementCommitStatus::TerminalRejection => {
                // The pure machine accepted the geometric activation, but the
                // authoritative payload/scene validation did not. Continuing
                // after such a failure could place an unintended atom from
                // stale form/scene state, so continuation ends silently behind
                // the already exact commit error.
                placement_machine.reset();
                shell.atom_placement_payload = None;
                ghost.point = None;
                ghost.overlap_invalid = false;
            }
        }
    }
}

/// Cancels placement after a right-button gesture that was tracked as a
/// possible activation but rejected before it could mean placement.
///
/// If the release position itself is over UI or outside the viewport, feeding
/// the same geometric activation event lets the placement machine produce its
/// established exact cancellation reason; that event cannot place because the
/// gate is suppressing. If suppression happened only earlier in the gesture,
/// the release is explicitly cancelled instead. In every case no atom is
/// placed from an ambiguous click.
#[allow(clippy::too_many_arguments)]
fn cancel_rejected_right_click_activation(
    placement_machine: &mut PlacementStateMachine,
    current_ray: Option<InteractionRay>,
    position: Vec2,
    gate: InputGate,
    session: &mut crate::session::SessionState,
    shell: &mut ShellUiState,
    ghost: &mut PlacementGhostResource,
) {
    if placement_machine.is_active() {
        let currently_suppressed = gate.ui_captured || !gate.pointer_in_viewport;
        let effect = match (currently_suppressed, current_ray) {
            (true, Some(ray)) => placement_machine
                .handle_event(PlacementEvent::PlaceAndContinue { position, ray }, gate),
            _ => placement_machine.handle_event(PlacementEvent::Cancel, gate),
        };
        handle_placement_effect(effect, session, shell, ghost, false);
    } else if shell.atom_placement_payload.take().is_some() {
        ghost.point = None;
        ghost.overlap_invalid = false;
        shell.control_notice = Some(tr("app-placement-cancelled-user").to_owned());
    }
}

fn cancel_placement_for_camera_navigation(
    placement_machine: &mut PlacementStateMachine,
    session: &mut crate::session::SessionState,
    shell: &mut ShellUiState,
    ghost: &mut PlacementGhostResource,
) -> bool {
    let had_pending_drag = shell.atom_placement_payload.is_some();
    let was_active = placement_machine.is_active();
    if was_active {
        let effect = placement_machine.handle_event(
            PlacementEvent::CameraNavigationStarted,
            InputGate::INSIDE_VIEWPORT,
        );
        handle_placement_effect(effect, session, shell, ghost, false);
    } else if had_pending_drag {
        shell.atom_placement_payload = None;
        ghost.point = None;
        shell.control_notice = Some(placement_cancellation_text(
            crate::interaction::PlacementCancelReason::NavigationInterrupted,
        ));
    }
    was_active || had_pending_drag
}

/// Resets pointer-driven transient input after window/cursor loss.
///
/// Keyboard-driven aim placement is modality-independent of the cursor, so
/// callers that react to the *cursor* leaving the window pass
/// `preserve_keyboard_placement = true` when keyboard aim is active: a
/// keyboard-only user often has no cursor inside the window at all, and
/// cancelling their explicit placement because of an irrelevant cursor
/// position would defeat the feature. Window *focus* loss passes `false`:
/// losing keyboard input focus is a real interruption for every modality.
#[allow(clippy::too_many_arguments)]
fn reset_transient_input_on_loss(
    interaction: &mut ViewportInteraction,
    left_click_tracker: &mut ViewportLeftClickTracker,
    placement_machine: &mut PlacementStateMachine,
    placement_ghost: &mut PlacementGhostResource,
    shell: &mut ShellUiState,
    context_menu: &mut ContextMenuState,
    session: &mut crate::session::SessionState,
    reason: impl AsRef<str>,
    preserve_keyboard_opened_menu: bool,
    preserve_keyboard_placement: bool,
) {
    interaction.reset();
    left_click_tracker.cancel();
    let preserve_menu = preserve_keyboard_opened_menu && context_menu.opened_by_keyboard;
    if !preserve_menu {
        close_context_menu_state(context_menu);
    }

    let had_pending_drag = shell.atom_placement_payload.is_some();
    let was_active = placement_machine.is_active();
    if !preserve_keyboard_placement {
        if was_active {
            let effect =
                placement_machine.handle_event(PlacementEvent::Cancel, InputGate::INSIDE_VIEWPORT);
            handle_placement_effect(effect, session, shell, placement_ghost, false);
        }
        if had_pending_drag {
            shell.atom_placement_payload = None;
            placement_ghost.point = None;
            placement_ghost.overlap_invalid = false;
        }
        if was_active || had_pending_drag {
            shell.control_notice = Some(tr_args(
                "app-input-loss-atom-placement-cancelled",
                &crate::i18n_args!("reason" => reason.as_ref().to_string()),
            ));
        }
    }
}

fn preferences_from_shell(state: &ShellUiState) -> AppPreferencesDto {
    AppPreferencesDto {
        format: crate::persistence::PREFERENCES_FORMAT_TAG.to_owned(),
        schema_version: crate::persistence::PREFERENCES_SCHEMA_VERSION,
        periodic_table_panel_open: state.periodic_table_open,
        inspector_panel_open: state.inspector_open,
        guidance_dismissed: state.guidance_dismissed,
        startup_notice_dismissed: state.startup_notice_dismissed,
        quantum_backend: state.pending_backend.as_str().to_owned(),
        xtb_electronic_temperature_override_kelvin: state
            .pending_xtb_electronic_temperature_override_kelvin,
        display: DisplayPreferencesDto {
            show_bonds: state.show_bonds,
            color_bonds: state.color_bonds,
            show_bond_orders: state.show_bond_orders,
            show_atom_labels: state.show_atom_labels,
            show_charge_labels: state.show_charge_labels,
        },
    }
}

fn apply_preferences_to_shell(preferences: &AppPreferencesDto, state: &mut ShellUiState) -> bool {
    let normalized_unsupported = preferences.display.show_charge_labels;
    state.periodic_table_open = preferences.periodic_table_panel_open;
    state.inspector_open = preferences.inspector_panel_open;
    state.guidance_dismissed = preferences.guidance_dismissed;
    state.startup_notice_dismissed = preferences.startup_notice_dismissed;
    state.startup_notice_open = !preferences.startup_notice_dismissed;
    state.startup_notice_remember = preferences.startup_notice_dismissed;
    state.show_bonds = preferences.display.show_bonds;
    state.color_bonds = preferences.display.color_bonds;
    state.show_bond_orders = preferences.display.show_bond_orders;
    state.show_atom_labels = preferences.display.show_atom_labels;
    state.show_charge_labels = false;
    state.pending_xtb_electronic_temperature_override_kelvin =
        preferences.xtb_electronic_temperature_override_kelvin;
    // Parse exactly: the persistence pipeline validates `quantum_backend`
    // against the canonical lowercase identifiers before this function can
    // run, so the string here should always parse. Reaching the fallback means
    // validation was bypassed; rather than silently interpreting an unknown
    // spelling (or hiding the inconsistency), surface it in the log and fall
    // back to the documented default without inventing user intent.
    state.pending_backend = BackendKind::parse(&preferences.quantum_backend).unwrap_or_else(|| {
        warn!(
            "quantum_backend preference {:?} should already have been rejected by validation; falling back to PySCF",
            preferences.quantum_backend
        );
        BackendKind::Pyscf
    });
    normalized_unsupported
}

fn backend_restart_action_enabled(state: &ShellUiState, active: BackendKind) -> bool {
    !state.package_busy && (state.pending_backend != active || state.packages_changed)
}

/// Opens the restart confirmation only when the current pending/active pair
/// still requires one. Returns whether the popup state changed.
fn open_backend_restart_confirmation(state: &mut ShellUiState, active: BackendKind) -> bool {
    if !backend_restart_action_enabled(state, active) {
        return false;
    }
    state.pending_backend_restart_confirmation = true;
    state.control_notice = Some(tr("app-backend-restart-confirmation-required").to_owned());
    true
}

/// Consumes the popup's affirmative button. The actual process spawn is
/// deferred to `process_backend_restart_requests` so that side effects remain
/// injectable and testable through the world/schedule harness rather than
/// being coupled to egui widget construction.
fn confirm_backend_restart(state: &mut ShellUiState, active: BackendKind) -> bool {
    if !state.pending_backend_restart_confirmation {
        return false;
    }
    state.pending_backend_restart_confirmation = false;
    if !backend_restart_action_enabled(state, active) {
        state.control_notice =
            Some(tr("app-backend-restart-not-needed-pending-backend-matches-active").to_owned());
        return false;
    }
    state.backend_restart_confirmed = true;
    true
}

fn cancel_backend_restart_confirmation(state: &mut ShellUiState) -> bool {
    if !state.pending_backend_restart_confirmation {
        return false;
    }
    state.pending_backend_restart_confirmation = false;
    state.control_notice =
        Some(tr("app-backend-restart-cancelled-process-and-scene-left-unchanged").to_owned());
    true
}

/// The restart-required warning shown when the pending backend preference
/// differs from the backend the running process actually uses, or `None` when
/// they agree. Factored pure so the condition and copy stay unit-testable.
fn backend_restart_warning(pending: BackendKind, active: BackendKind) -> Option<String> {
    if pending == active {
        None
    } else {
        Some(tr_args(
            "app-backend-will-used-restarting-application-running-process-still",
            &crate::i18n_args!("value" => (pending.display_name()).to_string(), "value-2" => (active.display_name()).to_string()),
        ))
    }
}

/// Exact human-readable provenance for one xTB electronic-temperature
/// preference value. `None` is deliberately not rendered as a "300 K override":
/// it means no `--etemp` argument is passed at all.
fn xtb_etemp_value_description(value: Option<f64>) -> String {
    match value {
        Some(kelvin) => tr_args(
            "app-xtb-etemp-explicit-provenance",
            &crate::i18n_args!("kelvin" => kelvin.to_string()),
        ),
        None => tr("app-xtb-etemp-default-provenance").to_owned(),
    }
}

/// Restart warning for the xTB temperature override. The comparison is only
/// meaningful when xTB is both the currently running backend and the pending
/// backend for the next start; otherwise the backend restart warning or the
/// dormant-backend note is the accurate scope. The preference is still persisted
/// for a future restart that selects xTB.
fn xtb_etemp_restart_warning(
    active_backend: BackendKind,
    pending_backend: BackendKind,
    active: Option<f64>,
    pending: Option<f64>,
) -> Option<String> {
    if active_backend != BackendKind::Xtb
        || pending_backend != BackendKind::Xtb
        || active == pending
    {
        None
    } else {
        Some(tr_args(
            "app-xtb-etemp-restart-warning",
            &crate::i18n_args!(
                "pending" => xtb_etemp_value_description(pending),
                "active" => xtb_etemp_value_description(active),
            ),
        ))
    }
}

fn loaded_backend_provenance_notice(saved_backend: Option<&str>, active: BackendKind) -> String {
    match saved_backend {
        Some(saved) if saved == active.as_str() => tr_args(
            "app-backend-provenance-saved-method-provenance-matches-active-backend-backend-derived",
            &crate::i18n_args!("value" => (active.display_name()).to_string()),
        ),
        Some(saved) => tr_args(
            "app-backend-provenance-saved-method-provenance-backend-does-match-active",
            &crate::i18n_args!("saved" => (saved).to_string(), "value" => (active.display_name()).to_string()),
        ),
        None => {
            tr("app-backend-provenance-scene-does-record-backend-method-provenance-backend-derived")
                .to_owned()
        }
    }
}

fn discarded_display_cache_notice(issues: &[ValidationIssue]) -> Option<String> {
    let first = issues.first()?;
    let count = issues.len();
    let key = if count == 1 {
        "app-display-cache-discarded-one"
    } else {
        "app-display-cache-discarded-other"
    };
    Some(tr_args(
        key,
        &crate::i18n_args!(
            "count" => count.to_string(),
            "first" => first.to_string(),
        ),
    ))
}

fn ensure_parent_directory(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|error| {
            tr_args("app-filesystem-could-create-parent-directory", &crate::i18n_args!("value" => (parent.display()).to_string(), "error" => (error).to_string()))
        })?;
    }
    Ok(())
}

fn save_preferences_to_path(path: &Path, state: &ShellUiState) -> Result<(), String> {
    ensure_parent_directory(path)?;
    let preferences = preferences_from_shell(state);
    save_preferences_file(path, &preferences).map_err(|error| error.to_string())
}

fn load_preferences_from_path(
    path: &Path,
    state: &mut ShellUiState,
) -> Result<PreferencesLoadOutcome, String> {
    match load_preferences_file(path) {
        Ok(preferences) => {
            let normalized_unsupported = apply_preferences_to_shell(&preferences, state);
            Ok(PreferencesLoadOutcome::Loaded {
                normalized_unsupported,
            })
        }
        Err(crate::persistence::PersistenceError::Io { source, .. })
            if source.kind() == std::io::ErrorKind::NotFound =>
        {
            Ok(PreferencesLoadOutcome::Missing)
        }
        Err(error) => Err(error.to_string()),
    }
}

fn autosave_preferences_if_changed(
    state: &mut ShellUiState,
    autosave: &mut PreferencesAutosaveState,
) {
    let current = preferences_from_shell(state);
    // Do not let a path edit turn autosave into an unexpected overwrite of a
    // file that has not been explicitly saved or loaded in this session.
    if autosave.last_saved_path.as_deref() != Some(state.preferences_path_text.trim()) {
        return;
    }
    if autosave.last_saved.as_ref() == Some(&current) {
        autosave.failed_attempt = None;
        return;
    }

    let path_text = state.preferences_path_text.trim().to_owned();
    let attempt = (current.clone(), path_text.clone());
    if autosave.failed_attempt.as_ref() == Some(&attempt) {
        return;
    }
    if path_text.is_empty() {
        state.persistence_notice = Some(
            tr("app-preferences-preference-changes-autosaved-preferences-path-empty").to_owned(),
        );
        autosave.failed_attempt = Some(attempt);
        return;
    }

    let path = PathBuf::from(&path_text);
    match save_preferences_to_path(&path, state) {
        Ok(()) => {
            autosave.last_saved = Some(current);
            autosave.last_saved_path = Some(path_text.clone());
            autosave.failed_attempt = None;
        }
        Err(error) => {
            state.persistence_notice = Some(tr_args(
                "app-preferences-preference-changes-autosaved-existing-preferences-file-preserved",
                &crate::i18n_args!("error" => (error).to_string()),
            ));
            autosave.failed_attempt = Some(attempt);
        }
    }
}

fn initialize_startup_preferences_and_backend(
    mut commands: Commands,
    mut shell: ResMut<ShellUiState>,
    mut preferences_autosave: ResMut<PreferencesAutosaveState>,
    mut backend_selection: ResMut<BackendSelectionResource>,
    probe_launcher: Res<BackendProbeLauncher>,
) {
    let preferences_path = PathBuf::from(shell.preferences_path_text.clone());
    match load_preferences_from_path(&preferences_path, shell.as_mut()) {
        Ok(PreferencesLoadOutcome::Loaded {
            normalized_unsupported,
        }) => {
            let path = preferences_path.display().to_string();
            shell.persistence_notice = Some(if normalized_unsupported {
                tr_args(
                    "app-preferences-loaded-normalized",
                    &crate::i18n_args!("path" => path),
                )
            } else {
                tr_args("app-preferences-loaded", &crate::i18n_args!("path" => path))
            });
        }
        Ok(PreferencesLoadOutcome::Missing) => {}
        Err(error) => {
            shell.persistence_notice = Some(tr_args(
                "app-preferences-preferences-loaded-defaults-use",
                &crate::i18n_args!("error" => (error).to_string()),
            ));
        }
    }
    // Pin the exact xTB numerical configuration at startup. Later edits of the
    // pending preference are restart-required and never mutate this snapshot.
    backend_selection.active_xtb_electronic_temperature_override_kelvin =
        shell.pending_xtb_electronic_temperature_override_kelvin;
    // Fix the active backend for the lifetime of this process from the
    // startup-resolved pending preference. Missing or corrupt preferences leave
    // the shell default (PySCF) in place, so they activate PySCF. This resource
    // is intentionally written nowhere else: editing or reloading the
    // preference mid-process must not silently change the backend a running
    // process uses, because switching is restart-required.
    backend_selection.active = shell.pending_backend;
    // Start discovery/probing of the selected backend exactly once here. The
    // real subprocess probe runs off the UI thread and is polled once per frame;
    // a failure is stored honestly in the resource and never activates the other
    // backend. Spawning the probe is not availability evidence.
    let discovery_options = BackendDiscoveryOptions {
        xtb_electronic_temperature_override_kelvin: if backend_selection.active == BackendKind::Xtb
        {
            backend_selection.active_xtb_electronic_temperature_override_kelvin
        } else {
            None
        },
    };
    commands.insert_resource(ActiveBackendResource::probing_at_startup(
        backend_selection.active,
        discovery_options,
        &probe_launcher,
    ));
    preferences_autosave.last_saved = Some(preferences_from_shell(&shell));
    preferences_autosave.last_saved_path = Some(shell.preferences_path_text.trim().to_owned());
    preferences_autosave.failed_attempt = None;
}

fn setup_scene(
    mut commands: Commands,
    mut egui_settings: ResMut<EguiGlobalSettings>,
    rig: Res<CameraRigResource>,
    asset_params: SetupAssetParams,
) {
    let SetupAssetParams {
        mut meshes,
        mut materials,
    } = asset_params;
    egui_settings.auto_create_primary_context = false;

    commands.insert_resource(SceneRenderAssets {
        atom_mesh: meshes.add(Sphere::new(1.0)),
        bond_mesh: meshes.add(Cylinder::new(1.0, 1.0)),
        atom_outline_material: materials.add(StandardMaterial {
            base_color: Color::srgba(1.0, 0.72, 0.12, 0.30),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            ..default()
        }),
        bond_outline_material: materials.add(StandardMaterial {
            base_color: Color::srgba(1.0, 0.72, 0.12, 0.26),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            ..default()
        }),
        bond_material: materials.add(StandardMaterial {
            base_color: Color::srgb(0.68, 0.68, 0.72),
            perceptual_roughness: 0.7,
            metallic: 0.0,
            ..default()
        }),
        cached_bond_material: materials.add(StandardMaterial {
            base_color: Color::srgba(0.35, 0.58, 0.95, 0.42),
            alpha_mode: AlphaMode::Blend,
            perceptual_roughness: 0.8,
            metallic: 0.0,
            ..default()
        }),
        placement_ghost_material: materials.add(StandardMaterial {
            base_color: Color::srgba(0.25, 0.8, 1.0, 0.36),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            ..default()
        }),
        placement_plane_material: materials.add(StandardMaterial {
            base_color: Color::srgba(0.25, 0.8, 1.0, 0.16),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            ..default()
        }),
        hidden_bond_hover_material: materials.add(StandardMaterial {
            base_color: Color::srgba(0.2, 0.85, 1.0, 0.34),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            ..default()
        }),
    });

    let mut transform = Transform::default();
    apply_camera_to_transform(&rig.0, &mut transform);

    commands.spawn((
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            near: RECOMMENDED_NEAR_PLANE,
            ..default()
        }),
        transform,
        MainCamera,
    ));
    commands.spawn((
        PrimaryEguiContext,
        Camera2d,
        RenderLayers::none(),
        Camera {
            order: 1,
            output_mode: CameraOutputMode::Write {
                blend_state: Some(BlendState::ALPHA_BLENDING),
                clear_color: ClearColorConfig::None,
            },
            clear_color: ClearColorConfig::Custom(Color::NONE),
            ..default()
        },
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 12_000.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(6.0, 10.0, 8.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.insert_resource(AmbientLight {
        color: Color::WHITE,
        brightness: 180.0,
        ..default()
    });
}

fn persist_restart_backend(shell: &ShellUiState, path: &Path) -> Result<(), String> {
    let mut preferences = match load_preferences_file(path) {
        Ok(saved) => saved,
        Err(_) if !path.try_exists().map_err(|error| error.to_string())? => {
            AppPreferencesDto::new_defaults()
        }
        Err(error) => return Err(error.to_string()),
    };
    let next = preferences_from_shell(shell);
    preferences.quantum_backend = next.quantum_backend;
    preferences.xtb_electronic_temperature_override_kelvin =
        next.xtb_electronic_temperature_override_kelvin;
    ensure_parent_directory(path)?;
    save_preferences_file(path, &preferences).map_err(|error| error.to_string())
}

/// Consumes an explicitly confirmed backend-restart request. The replacement
/// process is spawned first; only a successful spawn is allowed to enter the
/// existing primary-window close path. A spawn failure is surfaced verbatim as
/// UI state and leaves `exit_confirmed` untouched, so it cannot by itself close
/// the application.
fn process_backend_restart_requests(
    mut shell: ResMut<ShellUiState>,
    backend_selection: Res<BackendSelectionResource>,
    restart_launcher: Res<BackendRestartLauncher>,
) {
    if !shell.backend_restart_confirmed {
        return;
    }
    shell.backend_restart_confirmed = false;
    shell.pending_backend_restart_confirmation = false;

    if !backend_restart_action_enabled(&shell, backend_selection.active) {
        shell.control_notice =
            Some(tr("app-backend-restart-not-needed-pending-backend-matches-active").to_owned());
        return;
    }

    if shell.pending_backend != backend_selection.active
        && let Err(error) = persist_restart_backend(&shell, Path::new(&default_preferences_path()))
    {
        shell.control_notice = Some(error);
        return;
    }
    match restart_launcher.spawn_replacement() {
        Ok(()) => {
            shell.exit_confirmed = true;
            shell.pending_exit_confirmation = false;
        }
        Err(error) => {
            shell.control_notice = Some(error);
        }
    }
}

fn handle_window_close_requests(
    mut commands: Commands,
    mut close_requests: MessageReader<WindowCloseRequested>,
    mut shell: ResMut<ShellUiState>,
    primary_windows: Query<Entity, With<PrimaryWindow>>,
    closing_windows: Query<Entity, With<ClosingWindow>>,
) {
    for window in closing_windows.iter() {
        commands.entity(window).despawn();
    }

    if shell.package_busy {
        if shell.exit_confirmed || close_requests.read().count() != 0 {
            shell.exit_confirmed = false;
            shell.control_notice = Some(tr("package-busy").to_owned());
        }
        return;
    }

    if shell.exit_confirmed {
        if let Ok(window) = primary_windows.single() {
            commands.entity(window).try_insert(ClosingWindow);
        }
        shell.exit_confirmed = false;
        shell.pending_exit_confirmation = false;
    }

    for event in close_requests.read() {
        if shell.scene_dirty {
            shell.pending_exit_confirmation = true;
            shell.persistence_notice = Some(
                tr("app-exit-exit-requires-confirmation-current-scene-has-unsaved").to_owned(),
            );
        } else {
            commands.entity(event.window).try_insert(ClosingWindow);
        }
    }
}

fn update_hidden_bond_hover(
    windows: Query<&Window, With<PrimaryWindow>>,
    input: HiddenBondHoverInput,
    session: Res<SessionResource>,
    shell: Res<ShellUiState>,
    placement_machine: Res<PlacementMachineResource>,
    mut hover: ResMut<HoverState>,
    camera: Single<(&Camera, &Transform), With<MainCamera>>,
) {
    let HiddenBondHoverInput {
        mouse_buttons,
        egui_wants_input,
        viewport_rect,
    } = input;
    let clear = |hover: &mut HoverState| hover.hidden_bond = None;
    let Ok(window) = windows.single() else {
        clear(hover.as_mut());
        return;
    };
    let Some(cursor_logical) = window.cursor_position() else {
        clear(hover.as_mut());
        return;
    };
    let cursor_egui_points = cursor_position_in_egui_points(
        cursor_logical,
        window.scale_factor(),
        viewport_rect.pixels_per_point,
    );
    let pointer_in_viewport = cursor_egui_points.x >= viewport_rect.min.x
        && cursor_egui_points.y >= viewport_rect.min.y
        && cursor_egui_points.x < viewport_rect.max.x
        && cursor_egui_points.y < viewport_rect.max.y;
    if shell.show_bonds
        || !window.focused
        || !pointer_in_viewport
        || egui_wants_input.wants_any_pointer_input()
        || shell.atom_placement_payload.is_some()
        || placement_machine.0.is_active()
        || mouse_buttons.pressed(MouseButton::Left)
        || mouse_buttons.pressed(MouseButton::Right)
        || mouse_buttons.pressed(MouseButton::Middle)
    {
        clear(hover.as_mut());
        return;
    }

    let (camera, camera_transform) = camera.into_inner();
    hover.hidden_bond = interaction_ray_from_viewport(camera, camera_transform, cursor_logical)
        .and_then(|ray| pick_hit(&session.0, ray, false))
        .and_then(|hit| match (hit.target, hit.visibility) {
            (HitTarget::Bond(bond), HitVisibility::HiddenBond) => Some(bond),
            _ => None,
        });
}

/// Computes the input gate and world ray for one keyboard-aim position.
///
/// The aim position is a crosshair the user controls explicitly, so the gate
/// is computed geometrically at that position exactly as it would be for a
/// pointer sample: UI capture uses the non-background egui layer test, and the
/// in-viewport bit tests the current viewport rectangle. Nothing here is a
/// fabricated pointer hit — picking/selection never consumes this data. The
/// ray is the camera projection ray through the crosshair, the same ray a
/// pointer at that position would produce.
#[allow(clippy::too_many_arguments)]
fn keyboard_aim_gate_and_ray(
    camera: &Camera,
    camera_transform: &Transform,
    position_physical: Vec2,
    window_scale_factor: f32,
    viewport_rect: &ViewportRect,
    egui_wants_input: &EguiWantsInput,
    egui_context: Option<&egui::Context>,
) -> (InputGate, Option<InteractionRay>) {
    let scale_valid = window_scale_factor.is_finite() && window_scale_factor > 0.0;
    let ppp = viewport_rect.pixels_per_point;
    let position_egui_points = if ppp.is_finite() && ppp > 0.0 && position_physical.is_finite() {
        position_physical / ppp
    } else {
        position_physical
    };
    // The aim state machine's inclusive bounds exactly match the viewport
    // rectangle edges, and resize clamping can put the crosshair precisely on
    // the maximum edge. The in-viewport test is therefore inclusive here —
    // unlike the half-open rasterized-pixel test used for pointer samples — so
    // a clamped crosshair on the edge remains a valid explicit aim position
    // rather than becoming a trap that can only cancel.
    let pointer_in_viewport = position_egui_points.is_finite()
        && position_egui_points.x >= viewport_rect.min.x
        && position_egui_points.y >= viewport_rect.min.y
        && position_egui_points.x <= viewport_rect.max.x
        && position_egui_points.y <= viewport_rect.max.y;
    let gate = InputGate {
        ui_captured: egui_pointer_over_area_in_viewport(
            Some(egui_wants_input),
            egui_context,
            position_egui_points,
        ),
        pointer_in_viewport,
    };
    let ray = if scale_valid && position_physical.is_finite() {
        interaction_ray_from_viewport(
            camera,
            camera_transform,
            position_physical / window_scale_factor,
        )
    } else {
        None
    };
    (gate, ray)
}

fn viewport_input(
    windows: Query<(Entity, &Window), With<PrimaryWindow>>,
    keyboard_input: ViewportKeyboardInput,
    environment: ViewportInputEnvironment,
    state_params: ViewportInputState,
    mut mouse_wheel: MessageReader<MouseWheel>,
    mut egui_contexts: EguiContexts,
    camera: Single<(&Camera, &Projection, &mut Transform), With<MainCamera>>,
) {
    let ViewportInputEnvironment {
        mouse_buttons,
        egui_wants_input,
        viewport_rect,
    } = environment;
    let ViewportInputState {
        mut session,
        mut shell,
        mut interaction,
        mut placement_right_click_tracker,
        mut rig,
        mut pan_indicator,
        mut context_menu,
        mut focus,
        mut left_click_tracker,
        mut placement_machine,
        mut placement_ghost,
        mut keyboard_aim,
        mut backend,
    } = state_params;
    let keyboard = keyboard_input.keys;
    let time = keyboard_input.time;
    let held_keyboard_navigation =
        keyboard_navigation_input_with_aim_override(&keyboard, keyboard_aim.0.is_active());
    pan_indicator.active = mouse_buttons.pressed(MouseButton::Right)
        || mouse_buttons.pressed(MouseButton::Middle)
        || held_keyboard_navigation.arrow_direction != Vec2::ZERO
        || held_keyboard_navigation.zoom_direction != 0;
    let Ok((window_entity, window)) = windows.single() else {
        reset_transient_input_on_loss(
            &mut interaction.0,
            left_click_tracker.as_mut(),
            &mut placement_machine.0,
            placement_ghost.as_mut(),
            shell.as_mut(),
            context_menu.as_mut(),
            &mut session.0,
            tr("app-viewport-input-primary-window-unavailable"),
            false,
            false,
        );
        keyboard_aim.0.deactivate();
        placement_right_click_tracker.0.reset();
        for _ in mouse_wheel.read() {}
        return;
    };
    let scale_factor = window.scale_factor();

    let keyboard_captured = egui_wants_input.wants_any_keyboard_input();
    let mut camera_changed = false;
    let mut placement_effect = None;
    if keyboard.just_pressed(KeyCode::Escape)
        && !keyboard_captured
        && !egui_wants_input.is_popup_open()
    {
        if placement_machine.0.is_active() {
            placement_effect = Some(
                placement_machine
                    .0
                    .handle_event(PlacementEvent::Cancel, InputGate::INSIDE_VIEWPORT),
            );
        } else if shell.atom_placement_payload.is_some() {
            shell.atom_placement_payload = None;
            placement_ghost.point = None;
            placement_ghost.overlap_invalid = false;
            shell.control_notice = Some(tr("app-placement-cancelled-user").to_owned());
        } else if shell.pending_exit_confirmation {
            shell.pending_exit_confirmation = false;
            shell.persistence_notice = Some(
                tr("app-viewport-input-exit-cancelled-current-scene-left-unchanged").to_owned(),
            );
        } else if shell.pending_backend_restart_confirmation {
            cancel_backend_restart_confirmation(shell.as_mut());
        } else if shell.pending_scene_clear_confirmation {
            shell.pending_scene_clear_confirmation = false;
            shell.control_notice =
                Some(tr("app-scene-clear-cancelled-scene-left-unchanged").to_owned());
        } else if shell.pending_scene_load.is_some() {
            shell.pending_scene_load = None;
            shell.persistence_notice = Some(
                tr("app-viewport-input-scene-load-cancelled-current-scene-left-unchanged")
                    .to_owned(),
            );
        } else if context_menu.requested_position_physical.is_some() {
            close_context_menu_state(&mut context_menu);
        } else if shell.add_form.is_some() {
            shell.add_form = None;
            shell.selected_element = None;
        } else if !shell.guidance_dismissed {
            shell.guidance_dismissed = true;
        } else if !focus.0.focus().is_empty() {
            focus.0.clear();
            shell.control_notice = Some(
                tr("app-viewport-input-object-focus-cleared-escape-keyboard-shortcut").to_owned(),
            );
        }
    }

    if !window.focused {
        if let Some(effect) = placement_effect.take() {
            handle_placement_effect(
                effect,
                &mut session.0,
                shell.as_mut(),
                placement_ghost.as_mut(),
                false,
            );
        }
        reset_transient_input_on_loss(
            &mut interaction.0,
            left_click_tracker.as_mut(),
            &mut placement_machine.0,
            placement_ghost.as_mut(),
            shell.as_mut(),
            context_menu.as_mut(),
            &mut session.0,
            tr("app-viewport-input-window-input-focus-lost"),
            false,
            false,
        );
        keyboard_aim.0.deactivate();
        placement_right_click_tracker.0.reset();
        for _ in mouse_wheel.read() {}
        return;
    }

    let (camera, projection, mut camera_transform) = camera.into_inner();
    let egui_context = egui_contexts.ctx_mut().ok().map(|ctx| &*ctx);

    // Keyboard aim must never outlive the placement it drives: any machine
    // termination (confirmation, cancellation, navigation interruption, scene
    // load) ends the mode. The machine already emitted the user-facing meaning
    // for those endings, so this reconciliation is a programmatic deactivation
    // rather than a cancellation.
    if keyboard_aim.0.is_active()
        && (!placement_machine.0.is_active() || shell.atom_placement_payload.is_none())
    {
        keyboard_aim.0.deactivate();
    }

    // Consume a keyboard-aim activation request from the atom configuration
    // panel. Activation is an explicit UI action rather than a shortcut, so
    // egui keyboard capture does not gate it; the in-flight input rules below
    // remain capture-gated. The placement machine and the payload are shared
    // with pointer drags, so activation is refused while any placement is in
    // progress rather than fabricating two simultaneous placements.
    let mut keyboard_aim_activated_this_frame = false;
    if let Some(form) = shell.keyboard_aim_request.take() {
        if placement_machine.0.is_active() || shell.atom_placement_payload.is_some() {
            shell.control_notice = Some(
                tr("app-viewport-input-keyboard-aim-placement-did-start-another-atom").to_owned(),
            );
        } else if let Some(bounds) = keyboard_aim_bounds_from_viewport_rect(
            viewport_rect.min,
            viewport_rect.max,
            viewport_rect.pixels_per_point,
        ) {
            keyboard_aim.0.set_bounds(bounds);
            let center = bounds.center();
            let center_physical = Vec2::new(center.x, center.y);
            let activation = keyboard_aim.0.activate(center);
            let (gate, ray) = keyboard_aim_gate_and_ray(
                camera,
                &camera_transform,
                center_physical,
                scale_factor,
                &viewport_rect,
                &egui_wants_input,
                egui_context,
            );
            match (activation, ray) {
                (Ok(Some(_)), Some(ray)) => {
                    let plane = PlacementPlane::camera_facing(&rig.0);
                    let effect = placement_machine.0.handle_event(
                        PlacementEvent::Begin {
                            position: center_physical,
                            ray,
                            plane,
                        },
                        gate,
                    );
                    if placement_machine.0.is_active() {
                        shell.atom_placement_payload = Some(form);
                        keyboard_aim_activated_this_frame = true;
                        // Keyboard focus conceptually moves into the viewport
                        // for aim mode: release any egui widget focus left over
                        // from activating the button so the arrow keys reach the
                        // crosshair instead of moving egui focus. The capture
                        // gate still blocks aim input whenever a text field,
                        // menu, or control later takes focus.
                        if let Some(ctx) = egui_context {
                            ctx.memory_mut(|memory| memory.stop_text_input());
                        }
                        shell.control_notice = Some(
                            tr("app-viewport-input-keyboard-aim-placement-active-arrow-keys-move")
                                .to_owned(),
                        );
                    } else {
                        keyboard_aim.0.deactivate();
                        shell.control_notice = Some(
                            tr("app-viewport-input-keyboard-aim-placement-could-start-viewport-center")
                                .to_owned(),
                        );
                    }
                    handle_placement_effect(
                        effect,
                        &mut session.0,
                        shell.as_mut(),
                        placement_ghost.as_mut(),
                        false,
                    );
                }
                _ => {
                    keyboard_aim.0.deactivate();
                    shell.control_notice = Some(
                        tr("app-viewport-input-keyboard-aim-placement-could-start-camera-projection")
                            .to_owned(),
                    );
                }
            }
        } else {
            shell.control_notice = Some(
                tr("app-viewport-input-keyboard-aim-placement-could-start-viewport-rectangle")
                    .to_owned(),
            );
        }
    }

    // Keyboard viewport operation is intentionally independent of the cursor's
    // geometric position. Requiring the pointer to remain inside the window
    // would make the keyboard alternatives unusable exactly when the user is
    // not using the pointer. The egui keyboard-capture gate above remains the
    // decisive focus check, so typing in a text field still cannot navigate,
    // open menus, delete atoms, or mutate history.
    if keyboard.just_pressed(KeyCode::KeyF) && !keyboard_captured {
        let positions = focus_world_positions(&session.0, focus.0.focus());
        if positions.is_empty() {
            shell.control_notice = Some(
                tr("app-viewport-input-focused-atom-molecule-derived-bond-available-frame")
                    .to_owned(),
            );
        } else {
            let (vertical_fov, projection_aspect) = match projection {
                Projection::Perspective(perspective) => (perspective.fov, perspective.aspect_ratio),
                _ => (std::f32::consts::FRAC_PI_4, 1.0),
            };
            let viewport_width = viewport_rect.max.x - viewport_rect.min.x;
            let viewport_height = viewport_rect.max.y - viewport_rect.min.y;
            let aspect_ratio = if viewport_width.is_finite()
                && viewport_height.is_finite()
                && viewport_width > 0.0
                && viewport_height > 0.0
            {
                viewport_width / viewport_height
            } else {
                projection_aspect
            };
            if rig.0.frame_points(&positions, vertical_fov, aspect_ratio) {
                let cancelled_placement = cancel_placement_for_camera_navigation(
                    &mut placement_machine.0,
                    &mut session.0,
                    shell.as_mut(),
                    placement_ghost.as_mut(),
                );
                camera_changed = true;
                shell.control_notice = Some(if cancelled_placement {
                    tr("app-viewport-input-framed-current-focus-keyboard-shortcut-atom-placement")
                        .to_owned()
                } else {
                    tr("app-viewport-input-framed-current-focus-keyboard-shortcut").to_owned()
                });
            } else {
                shell.control_notice = Some(
                    tr("app-viewport-input-current-focus-could-framed-its-bounds-projection")
                        .to_owned(),
                );
            }
        }
    }

    let ctrl_pressed =
        keyboard.pressed(KeyCode::ControlLeft) || keyboard.pressed(KeyCode::ControlRight);
    let shift_pressed =
        keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight);
    if ctrl_pressed && !keyboard_captured {
        let redo = keyboard.just_pressed(KeyCode::KeyY)
            || (keyboard.just_pressed(KeyCode::KeyZ) && shift_pressed);
        let undo = keyboard.just_pressed(KeyCode::KeyZ) && !shift_pressed;
        if redo {
            apply_undo_or_redo(&mut session.0, &mut focus.0, shell.as_mut(), true);
        } else if undo {
            apply_undo_or_redo(&mut session.0, &mut focus.0, shell.as_mut(), false);
        }
    }

    let keyboard_placement_active =
        shell.atom_placement_payload.is_some() || placement_machine.0.is_active();
    if !keyboard_captured {
        // Held-key camera navigation is translated by the tested pure adapter
        // and then applied through the same command/cancellation path as mouse
        // navigation. Unlike pointer gestures, this does not require the cursor
        // to be inside the window; keyboard focus and egui capture are the
        // relevant accessibility gate. While keyboard-aim placement is active
        // the arrow keys belong to the crosshair: their orbit/pan contribution
        // is removed by the pure override, while zoom keys still navigate and
        // therefore cancel placement through the shared path below.
        let navigation_input =
            keyboard_navigation_input_with_aim_override(&keyboard, keyboard_aim.0.is_active());
        for command in navigation_input.commands(time.delta_secs()) {
            cancel_placement_for_camera_navigation(
                &mut placement_machine.0,
                &mut session.0,
                shell.as_mut(),
                placement_ghost.as_mut(),
            );
            pan_indicator.active |= matches!(
                command,
                InteractionCommand::Orbit { .. }
                    | InteractionCommand::Pan { .. }
                    | InteractionCommand::Zoom { .. }
            );
            camera_changed |= apply_camera_command(&mut rig.0, command);
        }

        if ctrl_pressed && keyboard.just_pressed(KeyCode::Tab) {
            let direction = if shift_pressed {
                CycleDirection::Reverse
            } else {
                CycleDirection::Forward
            };
            let graph = graph_snapshot_from_session(&session.0);
            let transition = cycle_focus(
                &graph,
                focus.0.focus(),
                CyclingMode::ConcreteObjectsAndMolecules,
                direction,
            );
            if transition.target_count == 0 {
                shell.control_notice = Some(
                    tr("app-viewport-input-atoms-derived-bonds-multi-atom-molecules-currently-available")
                        .to_owned(),
                );
            } else {
                focus.0.set_focus(transition.current.clone());
                let index = transition.current_index.map(|index| index + 1).unwrap_or(0);
                shell.control_notice = Some(tr_args(
                    "app-viewport-input-keyboard-object-focus",
                    &crate::i18n_args!("index" => (index).to_string(), "value" => (transition.target_count).to_string(), "value-2" => (focus_summary(&transition.current)).to_string()),
                ));
            }
        }

        if keyboard_context_menu_requested(&keyboard) {
            if let Some(position) = viewport_center_physical(*viewport_rect) {
                let focused = focus.0.focus().clone();
                context_menu.requested_position_physical = Some(position);
                context_menu.target = Some(
                    context_menu_target_from_focus(&focused)
                        .unwrap_or(ShellContextMenuTarget::EmptySpace),
                );
                context_menu.opened_by_keyboard = true;
                context_menu.keyboard_focus_pending = true;
                context_menu.invocation_hit = None;
                context_menu.pre_invocation_focus = Some(focus.0.focus().clone());
                shell.control_notice = Some(
                    tr("app-viewport-input-viewport-menu-opened-viewport-center-current-keyboard")
                        .to_owned(),
                );
            } else {
                shell.control_notice = Some(
                    tr("app-viewport-input-viewport-menu-could-opened-viewport-rectangle-empty")
                        .to_owned(),
                );
            }
        }

        if keyboard.just_pressed(KeyCode::Delete) {
            if keyboard_placement_active {
                shell.control_notice = Some(
                    tr("app-viewport-input-delete-ignored-atom-placement-active-cancel-placement")
                        .to_owned(),
                );
            } else {
                match focused_deletion_target(&session.0, focus.0.focus()) {
                    Ok(Some(target)) => {
                        delete_focused_target_with_notice(
                            &mut session.0,
                            &mut focus.0,
                            shell.as_mut(),
                            backend.as_mut(),
                            target,
                        );
                    }
                    Ok(None) => {
                        shell.control_notice = Some(
                            tr("app-viewport-input-delete-applies-focused-single-atom-shift-click-atom")
                                .to_owned(),
                        );
                    }
                    Err(error) => {
                        shell.control_notice = Some(error.notice());
                    }
                }
            }
        }
    }

    // Explicit keyboard-aim placement, fully cursor-independent: resize
    // clamping, crosshair nudges, ghost preview, and confirmation all run even
    // when no cursor is inside the window. Every frame the active aim drives
    // the shared placement machine with the crosshair position and its camera
    // projection ray, so confirmation uses exactly the same placement plane,
    // drop validation, overlap guard, commit boundary, and cancellation rules
    // as a pointer drop. No picking or selection state ever consumes the aim
    // position, so no pointer hit is fabricated.
    if keyboard_aim.0.is_active() {
        if let Some(bounds) = keyboard_aim_bounds_from_viewport_rect(
            viewport_rect.min,
            viewport_rect.max,
            viewport_rect.pixels_per_point,
        ) {
            // A resize can move the viewport edges inward; the pure machine
            // clamps the active crosshair into the shrunken rectangle. While
            // the rectangle is momentarily empty (for example minimized) the
            // conversion yields no bounds and the previous ones are retained
            // rather than cancelling the mode.
            keyboard_aim.0.set_bounds(bounds);
        }
        if !keyboard_captured && !keyboard_aim_activated_this_frame {
            let delta_seconds = time.delta_secs().clamp(0.0, KEYBOARD_AIM_MAX_FRAME_SECONDS);
            // Direction, speed, and duration are finite by construction, so
            // the pure machine cannot reject this nudge; boundary clamping is
            // its documented behavior rather than an error.
            let _ = keyboard_aim.0.nudge(
                keyboard_aim_direction(&keyboard),
                delta_seconds,
                keyboard_aim_speed_pixels_per_second(&keyboard),
            );
        }
        let confirm_requested = !keyboard_captured
            && !keyboard_aim_activated_this_frame
            && keyboard_aim_confirm_requested(&keyboard);
        if placement_machine.0.is_active()
            && let Some(position) = keyboard_aim.0.position()
        {
            let position_physical = Vec2::new(position.x, position.y);
            let (aim_gate, aim_ray) = keyboard_aim_gate_and_ray(
                camera,
                &camera_transform,
                position_physical,
                scale_factor,
                &viewport_rect,
                &egui_wants_input,
                egui_context,
            );
            let effect = match (confirm_requested, aim_ray) {
                (true, Some(ray)) => Some(placement_machine.0.handle_event(
                    PlacementEvent::Drop {
                        position: position_physical,
                        ray,
                    },
                    aim_gate,
                )),
                // A confirmation whose projection is unavailable mirrors the
                // pointer path, which cancels a drop lacking a valid ray.
                (true, None) => Some(
                    placement_machine
                        .0
                        .handle_event(PlacementEvent::Cancel, aim_gate),
                ),
                (false, Some(ray)) => Some(placement_machine.0.handle_event(
                    PlacementEvent::Move {
                        position: position_physical,
                        ray,
                    },
                    aim_gate,
                )),
                (false, None) => None,
            };
            if let Some(effect) = effect {
                handle_placement_effect(
                    effect,
                    &mut session.0,
                    shell.as_mut(),
                    placement_ghost.as_mut(),
                    false,
                );
            }
            // Like a pointer drop, confirmation ends the placement in a single
            // shot whether it placed, was rejected by validation, or was
            // cancelled; the crosshair never outlives its machine.
            if confirm_requested {
                keyboard_aim.0.deactivate();
            }
        }
    }

    // If the cursor is outside the window the pointer-dependent half of this
    // system returns below. Apply keyboard-initiated camera movement first so
    // that cursor-independent keyboard navigation still takes effect.
    if camera_changed {
        apply_camera_to_transform(&rig.0, &mut camera_transform);
        camera_changed = false;
    }

    let Some(cursor_logical) = window.cursor_position() else {
        if let Some(effect) = placement_effect.take() {
            handle_placement_effect(
                effect,
                &mut session.0,
                shell.as_mut(),
                placement_ghost.as_mut(),
                false,
            );
        }
        reset_transient_input_on_loss(
            &mut interaction.0,
            left_click_tracker.as_mut(),
            &mut placement_machine.0,
            placement_ghost.as_mut(),
            shell.as_mut(),
            context_menu.as_mut(),
            &mut session.0,
            tr("app-viewport-input-cursor-left-window"),
            true,
            keyboard_aim.0.is_active(),
        );
        placement_right_click_tracker.0.reset();
        for _ in mouse_wheel.read() {}
        return;
    };

    let cursor_physical = logical_to_physical(cursor_logical, scale_factor);
    let cursor_egui_points = cursor_position_in_egui_points(
        cursor_logical,
        scale_factor,
        viewport_rect.pixels_per_point,
    );
    let pointer_in_viewport = cursor_egui_points.x >= viewport_rect.min.x
        && cursor_egui_points.y >= viewport_rect.min.y
        && cursor_egui_points.x < viewport_rect.max.x
        && cursor_egui_points.y < viewport_rect.max.y;
    // `input_gate_for_pointer` is deliberately not used here: it tests physical
    // pixels against the presentation physical-pixel viewport rectangle, while
    // this shell's `ViewportRect` is stored in egui points. The capture helpers
    // additionally exclude the passive background CentralPanel itself: egui
    // allocates that panel across the whole viewport, so treating its background
    // layer as UI capture suppresses every camera, selection and placement input.
    let gate = InputGate {
        ui_captured: egui_pointer_capture_in_viewport(
            Some(&*egui_wants_input),
            egui_context,
            cursor_egui_points,
        ),
        pointer_in_viewport,
    };
    let placement_gate = InputGate {
        ui_captured: egui_pointer_over_area_in_viewport(
            Some(&*egui_wants_input),
            egui_context,
            cursor_egui_points,
        ),
        pointer_in_viewport,
    };
    let current_ray = interaction_ray_from_viewport(camera, &camera_transform, cursor_logical);

    // Pointer-driven placement driving and reconciliation. While keyboard aim
    // owns the active placement none of this applies: the crosshair drives the
    // machine in the cursor-independent section above, and the left-button
    // invariant (pressed throughout the drag) does not exist for keyboard
    // placement. The payload itself is modality-neutral, so every gate here is
    // on the input modality rather than the payload.
    let pointer_driven_placement = !keyboard_aim.0.is_active();
    let continuation_active = placement_machine.0.is_continuation_active();
    if pointer_driven_placement
        && shell.atom_placement_payload.is_some()
        && (mouse_buttons.pressed(MouseButton::Left) || continuation_active)
        && let Some(ray) = current_ray
    {
        if !placement_machine.0.is_active() {
            let plane = PlacementPlane::camera_facing(&rig.0);
            placement_effect = Some(placement_machine.0.handle_event(
                PlacementEvent::Begin {
                    position: cursor_physical,
                    ray,
                    plane,
                },
                placement_gate,
            ));
        } else {
            placement_effect = Some(placement_machine.0.handle_event(
                PlacementEvent::Move {
                    position: cursor_physical,
                    ray,
                },
                placement_gate,
            ));
        }
    }

    if pointer_driven_placement && mouse_buttons.just_released(MouseButton::Left) {
        complete_pointer_placement_release(
            &mut placement_machine.0,
            current_ray,
            cursor_physical,
            placement_gate,
            &mut session.0,
            shell.as_mut(),
            placement_ghost.as_mut(),
        );
    }

    if pointer_driven_placement
        && shell.atom_placement_payload.is_some()
        && !mouse_buttons.pressed(MouseButton::Left)
        && !placement_machine.0.is_active()
    {
        shell.atom_placement_payload = None;
        placement_ghost.point = None;
        placement_ghost.overlap_invalid = false;
        shell.control_notice = Some(
            tr("app-viewport-input-atom-placement-cancelled-drag-released-entering-viewport")
                .to_owned(),
        );
    }

    if pointer_driven_placement
        && shell.atom_placement_payload.is_none()
        && placement_machine.0.is_active()
    {
        placement_machine.0.reset();
        placement_ghost.point = None;
        placement_ghost.overlap_invalid = false;
    }
    if pointer_driven_placement
        && !mouse_buttons.pressed(MouseButton::Left)
        && placement_machine.0.is_active()
        && !continuation_active
    {
        placement_effect = Some(
            placement_machine
                .0
                .handle_event(PlacementEvent::Cancel, placement_gate),
        );
    }
    if let Some(effect) = placement_effect {
        handle_placement_effect(
            effect,
            &mut session.0,
            shell.as_mut(),
            placement_ghost.as_mut(),
            false,
        );
    }

    let placement_active =
        shell.atom_placement_payload.is_some() || placement_machine.0.is_active();
    // Recompute after the placement effects above: the first successful
    // right-click activation is what turns an ordinary drag into continuation.
    let continuation_active = placement_machine.0.is_continuation_active();
    // Keyboard aim owns the shared machine but is not a pointer-right-click
    // modality, so it keeps its existing keyboard/menu behavior and is never
    // interpreted as continuation input.
    let pointer_placement_modal = placement_active && pointer_driven_placement;
    let mut commands = Vec::new();
    for mouse_button in [MouseButton::Right, MouseButton::Middle] {
        let Some(viewport_button) = viewport_button_from_bevy(mouse_button) else {
            continue;
        };
        if mouse_buttons.just_pressed(mouse_button) {
            commands.extend(interaction.0.handle_event(
                ViewportInputEvent::ButtonPressed {
                    button: viewport_button,
                    position: cursor_physical,
                },
                gate,
            ));
            if mouse_button == MouseButton::Right && pointer_placement_modal {
                placement_right_click_tracker
                    .0
                    .begin(cursor_physical, placement_gate);
            }
        }
    }

    commands.extend(interaction.0.handle_event(
        ViewportInputEvent::PointerMoved {
            position: cursor_physical,
        },
        gate,
    ));

    if pointer_placement_modal
        && placement_right_click_tracker
            .0
            .track(cursor_physical, placement_gate)
    {
        // Crossing the shared five-pixel click budget means this is no longer
        // a click-activation candidate. Treat it as navigation intent and end
        // placement before any atom can be placed from an ambiguous drag. The
        // ordinary right-drag interaction state remains active underneath, so
        // subsequent frames can orbit normally once placement is no longer
        // modal.
        cancel_placement_for_camera_navigation(
            &mut placement_machine.0,
            &mut session.0,
            shell.as_mut(),
            placement_ghost.as_mut(),
        );
    }

    // Process each wheel message with its own unit. Bevy's accumulated wheel
    // resource stores only one unit for the whole frame, so mixing line and
    // pixel sources can otherwise turn pixel deltas into enormous line deltas
    // or reduce line deltas to nearly nothing.
    for event in mouse_wheel.read() {
        if event.window != window_entity {
            continue;
        }
        commands.extend(interaction.0.handle_event(
            ViewportInputEvent::MouseWheel {
                delta: Vec2::new(event.x, event.y),
                unit: scroll_unit_from_bevy(event.unit),
                position: cursor_physical,
            },
            gate,
        ));
    }

    for mouse_button in [MouseButton::Right, MouseButton::Middle] {
        let Some(viewport_button) = viewport_button_from_bevy(mouse_button) else {
            continue;
        };
        if mouse_buttons.just_released(mouse_button) {
            commands.extend(interaction.0.handle_event(
                ViewportInputEvent::ButtonReleased {
                    button: viewport_button,
                    position: cursor_physical,
                },
                gate,
            ));
        }
    }

    if pointer_placement_modal && mouse_buttons.just_released(MouseButton::Right) {
        // Middle-drag pan and wheel zoom are never reclassified as click
        // activation. If one is pending in the same input frame, treat it as
        // navigation before accepting a right-click activation so an ambiguous
        // frame can never both navigate and place an atom. Right-button orbit
        // commands are deliberately excluded here: sub-threshold right motion
        // remains a click candidate during this modal gesture and is filtered
        // below rather than applied as navigation.
        let non_click_navigation_pending = commands.iter().any(|command| {
            matches!(
                command,
                InteractionCommand::Pan { .. } | InteractionCommand::Zoom { .. }
            )
        });
        match placement_right_click_tracker
            .0
            .finish(cursor_physical, placement_gate)
        {
            Some(RightClickRelease::Click { position }) => {
                if non_click_navigation_pending {
                    cancel_placement_for_camera_navigation(
                        &mut placement_machine.0,
                        &mut session.0,
                        shell.as_mut(),
                        placement_ghost.as_mut(),
                    );
                } else {
                    complete_right_click_placement_activation(
                        &mut placement_machine.0,
                        current_ray,
                        position,
                        placement_gate,
                        &mut session.0,
                        shell.as_mut(),
                        placement_ghost.as_mut(),
                    );
                }
            }
            Some(RightClickRelease::Drag { .. }) => {
                cancel_placement_for_camera_navigation(
                    &mut placement_machine.0,
                    &mut session.0,
                    shell.as_mut(),
                    placement_ghost.as_mut(),
                );
            }
            Some(RightClickRelease::Rejected { position }) => {
                cancel_rejected_right_click_activation(
                    &mut placement_machine.0,
                    current_ray,
                    position,
                    placement_gate,
                    &mut session.0,
                    shell.as_mut(),
                    placement_ghost.as_mut(),
                );
            }
            None => {}
        }
    }

    interaction.0.reconcile_released_buttons(
        mouse_buttons.pressed(MouseButton::Right),
        mouse_buttons.pressed(MouseButton::Middle),
    );
    if pointer_placement_modal {
        placement_right_click_tracker
            .0
            .reconcile_released_button(mouse_buttons.pressed(MouseButton::Right));
    } else {
        placement_right_click_tracker.0.reset();
    }

    // While placement is modal, right-button input means click-to-continue or
    // navigation-intent cancellation rather than a context menu. The ordinary
    // interaction machine still tracks the gesture so right-drag orbiting can
    // continue after cancellation, but its immediate orbit/menu commands are
    // suppressed for this modal frame. Middle-drag pan and wheel zoom are not
    // suppressed and therefore retain the established navigation-cancellation
    // path. Outside placement this filter is not applied at all.
    if pointer_placement_modal {
        commands.retain(|command| {
            !matches!(
                command,
                InteractionCommand::Orbit { .. } | InteractionCommand::RequestContextMenu { .. }
            )
        });
    }

    // Left-click selection hygiene is owned by the tested presentation tracker:
    // a click must begin inside the viewport without UI capture and outside
    // one-shot placement, must never be captured by UI during the drag, and must
    // stay within the shared five-physical-pixel displacement tolerance for the
    // whole drag rather than only at the release endpoint. Continuation is an
    // explicitly persistent mode: a valid viewport left-click is treated as the
    // user's selection action, so it is allowed to begin and cancels continuation
    // immediately before the normal pick/selection transition is applied.
    let placement_blocks_selection = placement_active && !continuation_active;
    if mouse_buttons.just_pressed(MouseButton::Left) {
        left_click_tracker.begin(cursor_physical, gate, placement_blocks_selection);
    }
    if mouse_buttons.pressed(MouseButton::Left) {
        left_click_tracker.track(
            cursor_physical,
            egui_pointer_capture_in_viewport(
                Some(&*egui_wants_input),
                egui_context,
                cursor_egui_points,
            ),
        );
    }
    if mouse_buttons.just_released(MouseButton::Left)
        && left_click_tracker.finish(cursor_physical, gate, placement_blocks_selection)
        && let Some(ray) = interaction_ray_from_viewport(camera, &camera_transform, cursor_logical)
    {
        if continuation_active {
            let effect = placement_machine
                .0
                .handle_event(PlacementEvent::Cancel, placement_gate);
            handle_placement_effect(
                effect,
                &mut session.0,
                shell.as_mut(),
                placement_ghost.as_mut(),
                false,
            );
        }
        let graph = graph_snapshot_from_session(&session.0);
        let hit = pick_target(&session.0, ray, shell.show_bonds);
        focus
            .0
            .apply_click(hit, pointer_modifiers(&keyboard), &graph);
    }

    for command in commands {
        if matches!(command, InteractionCommand::RequestContextMenu { .. }) {
            if let InteractionCommand::RequestContextMenu { position } = command {
                let position_logical = position / scale_factor;
                close_context_menu_state(&mut context_menu);
                if let Some(ray) =
                    interaction_ray_from_viewport(camera, &camera_transform, position_logical)
                {
                    let graph = graph_snapshot_from_session(&session.0);
                    let hit = pick_target(&session.0, ray, shell.show_bonds);
                    let pre_invocation_focus = focus.0.focus().clone();
                    let hit_was_object = hit.is_some();
                    focus.0.apply_context_menu_target(hit, &graph);
                    context_menu.invocation_hit = hit;
                    context_menu.pre_invocation_focus = Some(pre_invocation_focus);
                    let focused_object = focus.0.focus().clone();
                    let target = if hit_was_object {
                        context_menu_target_from_focus(&focused_object)
                    } else {
                        Some(ShellContextMenuTarget::EmptySpace)
                    };
                    if let Some(target) = target {
                        context_menu.requested_position_physical = Some(position);
                        context_menu.target = Some(target);
                    }
                }
            }
        } else {
            if matches!(
                command,
                InteractionCommand::Orbit { .. }
                    | InteractionCommand::Pan { .. }
                    | InteractionCommand::Zoom { .. }
            ) {
                cancel_placement_for_camera_navigation(
                    &mut placement_machine.0,
                    &mut session.0,
                    shell.as_mut(),
                    placement_ghost.as_mut(),
                );
            }
            pan_indicator.active |= matches!(
                command,
                InteractionCommand::Orbit { .. }
                    | InteractionCommand::Pan { .. }
                    | InteractionCommand::Zoom { .. }
            );
            camera_changed |= apply_camera_command(&mut rig.0, command);
        }
    }

    if camera_changed || rig.is_changed() {
        apply_camera_to_transform(&rig.0, &mut camera_transform);
    }
}

/// Human-visible startup availability/provenance lines. These lines deliberately
/// distinguish a successful local probe from scientific validation and do not
/// claim cross-platform coverage.
/// Compact non-validated backend availability summary for section headers.
/// Detailed provenance and caveats remain in the expanded backend section.
fn backend_compact_status_text(backend: &ActiveBackendResource) -> String {
    match &backend.state {
        ActiveBackendState::Probing { .. } => tr_args(
            "app-backend-status-probe-running",
            &crate::i18n_args!("value" => (backend.selected_kind.display_name()).to_string()),
        ),
        ActiveBackendState::Available { .. } => tr_args(
            "app-backend-status-probe-succeeded",
            &crate::i18n_args!("value" => (backend.selected_kind.display_name()).to_string()),
        ),
        ActiveBackendState::Unavailable { .. } => tr_args(
            "app-backend-status-unavailable",
            &crate::i18n_args!("backend" => backend.selected_kind.display_name()),
        ),
    }
}

fn backend_status_lines(backend: &ActiveBackendResource) -> Vec<String> {
    let mut lines = Vec::new();
    match &backend.state {
        ActiveBackendState::Probing { .. } => {
            lines.push(tr_args(
                "app-backend-status-active-backend-process-startup-probe-progress",
                &crate::i18n_args!("value" => (backend.selected_kind.display_name()).to_string()),
            ));
            lines.push(
                tr("app-backend-status-backend-discovery-real-subprocess-probe-running-off")
                    .to_owned(),
            );
        }
        ActiveBackendState::Available { descriptor, .. } => {
            lines.push(tr_args(
                "app-backend-status-active-backend-process-startup-probe-succeeded",
                &crate::i18n_args!("value" => (descriptor.kind().display_name()).to_string()),
            ));
            lines.push(tr_args(
                "app-backend-status-backend-version",
                &crate::i18n_args!("value" => (descriptor
                    .backend_version()
                    .map(str::to_owned)
                    .unwrap_or_else(|| tr("app-backend-status-reported-backend"))).to_string()),
            ));
            lines.push(tr_args(
                "app-backend-status-method",
                &crate::i18n_args!("method" => descriptor.method_name()),
            ));
            if let Some(method_version) = descriptor.method_version() {
                lines.push(tr_args(
                    "app-backend-status-method-implementation-provenance",
                    &crate::i18n_args!("method-version" => (method_version).to_string()),
                ));
            }
            lines.push(tr_args("app-backend-status-executable-interpreter", &crate::i18n_args!("value" => (descriptor
                    .executable()
                    .map(|path| path.display().to_string())
                    .unwrap_or_else(|| tr("app-backend-status-reported-adapter").to_owned())).to_string())));
            lines.push(
                tr("app-backend-status-startup-probe-evidences-local-installation-executed-reported")
                    .to_owned(),
            );
        }
        ActiveBackendState::Unavailable { error } => {
            lines.push(tr_args(
                "app-backend-status-active-backend-process-unavailable",
                &crate::i18n_args!("value" => (backend.selected_kind.display_name()).to_string()),
            ));
            lines.push(tr_args(
                "app-backend-status-exact-startup-availability-error",
                &crate::i18n_args!("error" => (error).to_string()),
            ));
            lines.push(
                tr("app-backend-status-fallback-other-quantum-backend-attempted-non-empty-dynamics")
                    .to_owned(),
            );
        }
    }
    lines
}

/// Honest force-calculation availability for the current scene and backend
/// state, constructed for the tested control-bar model.
///
/// This is the integration-owned availability fact the presentation layer
/// deliberately refuses to infer by itself. An empty scene is reported as
/// available because its ordered steps are exact zero-atom bookkeeping that
/// never requires a backend force evaluation; presenting such bookkeeping as
/// backend-blocked would be its own kind of false claim. A non-empty scene is
/// available only while the startup-fixed backend runtime exists, and the
/// description stays execution/provenance evidence rather than scientific
/// validation. Probe latency and exact probe failures are explicit
/// unavailability reasons, never silent absence.
fn shell_force_availability(
    session: &SessionState,
    backend: &ActiveBackendResource,
) -> ForceCalculationAvailability {
    if session.scene().atom_count() == 0 {
        return ForceCalculationAvailability::Available {
            description: tr("app-force-availability-scene-contains-atoms-so-ordered-steps-exact")
                .to_owned(),
        };
    }
    match &backend.state {
        ActiveBackendState::Available { descriptor, .. } => {
            ForceCalculationAvailability::Available {
                description: tr_args(
                    "app-force-availability-startup-probe-executed-reported-pinned-provenance-local",
                    &crate::i18n_args!("value" => (descriptor.kind().display_name()).to_string()),
                ),
            }
        }
        ActiveBackendState::Probing { .. } => ForceCalculationAvailability::Unavailable {
            explanation: tr_args(
                "app-force-availability-selected-backend-startup-probe-still-running-so",
                &crate::i18n_args!("value" => (backend.selected_kind.display_name()).to_string()),
            ),
        },
        ActiveBackendState::Unavailable { error } => ForceCalculationAvailability::Unavailable {
            explanation: tr_args(
                "app-force-availability-selected-backend-unavailable-fallback-backend-tried-forces",
                &crate::i18n_args!("value" => (backend.selected_kind.display_name()).to_string(), "error" => (error).to_string()),
            ),
        },
    }
}

/// Consumes the terminal asynchronous startup-probe outcome, when present.
///
/// This function performs no blocking wait. A ready runtime is accepted only
/// when its probed descriptor is for the startup-fixed backend family; failure
/// preserves the exact error and never constructs or probes the other backend.
fn finish_backend_probe_if_ready(
    backend: &mut ActiveBackendResource,
    shell: &mut ShellUiState,
) -> bool {
    let outcome = match &backend.state {
        ActiveBackendState::Probing { handle } => handle.poll(),
        ActiveBackendState::Available { .. } | ActiveBackendState::Unavailable { .. } => None,
    };
    let Some(outcome) = outcome else {
        return false;
    };

    match outcome {
        BackendProbeOutcome::Ready(runtime) => {
            let descriptor = runtime.backend_descriptor().clone();
            if descriptor.kind() != backend.selected_kind {
                let error = tr_args(
                    "app-backend-probe-internal-backend-probe-mismatch-startup-fixed-preference-produced",
                    &crate::i18n_args!("value" => (backend.selected_kind.display_name()).to_string(), "value-2" => (descriptor.kind().display_name()).to_string()),
                );
                backend.state = ActiveBackendState::Unavailable {
                    error: error.clone(),
                };
                shell.control_notice = Some(error);
            } else {
                shell.control_notice = Some(tr_args(
                    "app-backend-probe-startup-probe-succeeded-local-installation-execution-provenance",
                    &crate::i18n_args!("value" => (backend.selected_kind.display_name()).to_string()),
                ));
                let reanalysis_runtime =
                    BackendReanalysisRuntime::new(runtime.backend_handle(), descriptor.clone());
                backend.state = ActiveBackendState::Available {
                    runtime: Box::new(runtime),
                    reanalysis_runtime: Box::new(reanalysis_runtime),
                    descriptor,
                };
            }
        }
        BackendProbeOutcome::Failed { kind, error } => {
            let error_text = if kind == backend.selected_kind {
                tr_args(
                    "app-backend-probe-startup-discovery-probe-failed",
                    &crate::i18n_args!("value" => (kind.display_name()).to_string(), "error" => (error).to_string()),
                )
            } else {
                tr_args(
                    "app-backend-probe-internal-backend-probe-mismatch-startup-fixed-preference-reported",
                    &crate::i18n_args!("value" => (backend.selected_kind.display_name()).to_string(), "value-2" => (kind.display_name()).to_string(), "error" => (error).to_string()),
                )
            };
            shell.control_notice = Some(tr_args(
                "app-backend-probe-fallback-other-quantum-backend-attempted",
                &crate::i18n_args!("error-text" => (error_text).to_string()),
            ));
            backend.state = ActiveBackendState::Unavailable { error: error_text };
        }
    }
    true
}

fn poll_backend_probe(mut backend: ResMut<ActiveBackendResource>, mut shell: ResMut<ShellUiState>) {
    finish_backend_probe_if_ready(backend.as_mut(), shell.as_mut());
}

fn force_validation_failure_kind(error: &ForceValidationError) -> CalculationFailureKind {
    match error {
        ForceValidationError::WrongLength { .. } => CalculationFailureKind::ForceShapeMismatch,
        ForceValidationError::NonFiniteComponent { .. } => CalculationFailureKind::NonFiniteForce,
    }
}

fn gradient_conversion_failure_kind(error: &GradientConversionError) -> CalculationFailureKind {
    match error {
        GradientConversionError::GradientCountMismatch { .. }
        | GradientConversionError::DuplicateGradientAtomId { .. }
        | GradientConversionError::UnexpectedGradientAtomId { .. }
        | GradientConversionError::MissingGradientAtomId { .. } => {
            CalculationFailureKind::ForceShapeMismatch
        }
        GradientConversionError::NonFiniteGradientComponent { .. }
        | GradientConversionError::NonFiniteConvertedForceComponent { .. } => {
            CalculationFailureKind::NonFiniteForce
        }
        GradientConversionError::DuplicateExpectedAtomId { .. } => CalculationFailureKind::Other,
    }
}

fn integration_failure_kind(error: &IntegrationError) -> CalculationFailureKind {
    match error {
        IntegrationError::ForceCountMismatch { .. }
        | IntegrationError::DuplicateForceAtomId { .. }
        | IntegrationError::UnexpectedForceAtomId { .. }
        | IntegrationError::MissingForceAtomId { .. } => CalculationFailureKind::ForceShapeMismatch,
        IntegrationError::NonFiniteForceComponent { .. } => CalculationFailureKind::NonFiniteForce,
        IntegrationError::NonFiniteTimestep { .. }
        | IntegrationError::NonPositiveTimestep { .. }
        | IntegrationError::NonFiniteMass { .. }
        | IntegrationError::NonPositiveMass { .. }
        | IntegrationError::NonFiniteAccelerationComponent { .. }
        | IntegrationError::NonFinitePositionCalculation { .. }
        | IntegrationError::PositionConstructionRejected { .. }
        | IntegrationError::NonFiniteVelocityCalculation { .. }
        | IntegrationError::VelocityConstructionRejected { .. } => {
            CalculationFailureKind::IntegrationUnstable
        }
        IntegrationError::DuplicateInputAtomId { .. }
        | IntegrationError::EndPositionCountMismatch { .. }
        | IntegrationError::DuplicateEndPositionAtomId { .. }
        | IntegrationError::UnexpectedEndPositionAtomId { .. }
        | IntegrationError::MissingEndPositionAtomId { .. } => CalculationFailureKind::Other,
    }
}

/// Backend output-validation errors are strings at this boundary. Only map
/// messages that unambiguously describe the gradient/force payload to force
/// categories; ambiguous malformed output remains a backend failure rather
/// than pretending a more precise scientific diagnosis exists.
fn invalid_backend_output_failure_kind(message: &str) -> CalculationFailureKind {
    let lowercase = message.to_ascii_lowercase();
    let mentions_force_payload = lowercase.contains("gradient") || lowercase.contains("force");
    let mentions_nonfinite = lowercase.contains("non-finite")
        || lowercase.contains("not finite")
        || lowercase.contains("nan")
        || lowercase.contains("infinite");
    let mentions_shape = lowercase.contains("row")
        || lowercase.contains("shape")
        || lowercase.contains("length")
        || lowercase.contains("count")
        || lowercase.contains("dimension");

    if mentions_force_payload && mentions_nonfinite {
        CalculationFailureKind::NonFiniteForce
    } else if mentions_force_payload && mentions_shape {
        CalculationFailureKind::ForceShapeMismatch
    } else {
        CalculationFailureKind::BackendFailed
    }
}

fn backend_error_failure_kind(error: &BackendError) -> CalculationFailureKind {
    match error {
        BackendError::Unavailable(_) => CalculationFailureKind::BackendUnavailable,
        BackendError::Process(_)
        | BackendError::Timeout(_)
        | BackendError::BackendFailed(_)
        | BackendError::UnsupportedScene(_) => CalculationFailureKind::BackendFailed,
        BackendError::NonConverged(_) => CalculationFailureKind::ConvergenceFailed,
        BackendError::InvalidOutput(message) => invalid_backend_output_failure_kind(message),
        BackendError::Cancelled | BackendError::Adapter(_) => CalculationFailureKind::Other,
    }
}

/// Maps terminal worker errors to the controller's backend-independent failure
/// categories without suppressing the exact phase/source text in the message.
fn calculation_failure_from_verlet_error(error: &VerletStepError) -> CalculationFailure {
    let kind = match error {
        VerletStepError::Backend { source, .. } => backend_error_failure_kind(source),
        VerletStepError::GradientConversion { source, .. } => {
            gradient_conversion_failure_kind(source)
        }
        VerletStepError::Integration { source, .. } => integration_failure_kind(source),
        VerletStepError::ForceValidation { source, .. } => force_validation_failure_kind(source),
        VerletStepError::InvalidOutput { source, .. } => backend_error_failure_kind(source),
        VerletStepError::NonConverged { .. } => CalculationFailureKind::ConvergenceFailed,
        VerletStepError::Cancelled { .. } | VerletStepError::Internal(_) => {
            CalculationFailureKind::Other
        }
    };
    CalculationFailure::new(kind, error.to_string())
}

fn snapshot_failure_kind(_error: &SnapshotError) -> CalculationFailureKind {
    // Missing isotope masses/symbols, invalid masses and unsupported total
    // charge are input/provenance problems, not proof that the backend is
    // unavailable and not force data. The exact source string is preserved in
    // the held failure message.
    CalculationFailureKind::Other
}

fn start_failure_kind(error: &StartVerletStepError) -> CalculationFailureKind {
    match error {
        StartVerletStepError::StepAlreadyActive { .. } => CalculationFailureKind::Other,
        StartVerletStepError::SpawnFailed { .. } => CalculationFailureKind::BackendFailed,
    }
}

/// Exact liveness guard for an asynchronous terminal message. Token equality is
/// necessary but not sufficient: the worker's captured structure revision and
/// token generation must still describe the live authoritative state.
fn message_matches_live_pending(
    token: CalculationToken,
    expected_structure_revision: u64,
    status: &CalculationStatus,
    current_generation: u64,
    current_structure_revision: u64,
) -> bool {
    matches!(
        status,
        CalculationStatus::Pending {
            token: pending_token,
            ..
        } if *pending_token == token
    ) && token.authoritative_generation() == current_generation
        && expected_structure_revision == current_structure_revision
}

/// Whether an unfinished worker is superseded. A paused but otherwise current
/// pending worker is explicitly not stale: pause must never cancel in-flight
/// work merely because commits are temporarily forbidden.
fn active_worker_is_stale(
    active_token: CalculationToken,
    active_expected_structure_revision: u64,
    status: &CalculationStatus,
    current_generation: u64,
    current_structure_revision: u64,
) -> bool {
    match status {
        CalculationStatus::Pending { token, .. } if *token == active_token => {
            active_token.authoritative_generation() != current_generation
                || active_expected_structure_revision != current_structure_revision
        }
        _ => true,
    }
}

fn cancel_stale_active_backend_work(session: &SessionState, backend: &mut ActiveBackendResource) {
    let active = backend.runtime_mut().and_then(|runtime| {
        runtime
            .active_token()
            .zip(runtime.active_expected_structure_revision())
    });
    let Some((active_token, active_revision)) = active else {
        return;
    };

    if active_worker_is_stale(
        active_token,
        active_revision,
        &session.controller().calculation_status(),
        session.calculation_generation(),
        session.scene().structure_revision(),
    ) {
        let cancellation_requested = if let Some(runtime) = backend.runtime_mut() {
            // The public runtime API exposes cooperative cancellation but not
            // synchronous removal. Cancellation terminates subprocesses at the
            // adapter boundary; the terminal message is subsequently discarded
            // by token/revision guards and can never mutate the scene.
            runtime.cancel_active_token(active_token)
        } else {
            false
        };
        if cancellation_requested {
            backend.discard_pending_langevin_rng_for_token(active_token);
        }
    }
}

/// One deterministic iteration of exact zero-atom bookkeeping. This helper is
/// session-only so the final commit necessarily uses
/// [`SessionState::commit_zero_atom_step`] rather than controller internals.
#[derive(Clone, Debug, PartialEq)]
enum ZeroAtomBookkeepingProgress {
    NoWork,
    Began(CalculationToken),
    Finished(CalculationToken),
    Committed(StepCommit),
    Held,
    ReadyPaused,
}

fn advance_zero_atom_bookkeeping_once(
    session: &mut SessionState,
) -> Result<ZeroAtomBookkeepingProgress, String> {
    match session.controller().calculation_status() {
        CalculationStatus::Idle => {
            if !session.controller().calculation_needed() {
                return Ok(ZeroAtomBookkeepingProgress::NoWork);
            }
            session
                .controller_mut()
                .begin_next_calculation()
                .map(ZeroAtomBookkeepingProgress::Began)
                .map_err(|error| {
                    tr_args(
                        "app-zero-atom-bookkeeping-could-begin-zero-atom-bookkeeping",
                        &crate::i18n_args!("error" => (error).to_string()),
                    )
                })
        }
        CalculationStatus::Pending { token, .. } => {
            let forces =
                validate_cartesian_forces_electronvolt_per_angstrom(&[], 0).map_err(|error| {
                    tr_args("app-zero-atom-bookkeeping-internal-zero-atom-force-validation-invariant-failed", &crate::i18n_args!("error" => (error).to_string()))
                })?;
            session
                .controller_mut()
                .finish_calculation_with_validated_forces(token, &forces)
                .map(|()| ZeroAtomBookkeepingProgress::Finished(token))
                .map_err(|error| {
                    tr_args(
                        "app-zero-atom-bookkeeping-could-finish-zero-atom-bookkeeping-lifecycle",
                        &crate::i18n_args!("error" => (error).to_string()),
                    )
                })
        }
        CalculationStatus::ReadyToIntegrate { token, .. } => {
            if matches!(session.controller().playback_state(), PlaybackState::Paused) {
                return Ok(ZeroAtomBookkeepingProgress::ReadyPaused);
            }
            match session.commit_zero_atom_step(token) {
                Ok(commit) => Ok(ZeroAtomBookkeepingProgress::Committed(commit)),
                Err(error) => {
                    let failure = CalculationFailure::new(
                        CalculationFailureKind::IntegrationUnstable,
                        tr_args(
                            "app-zero-atom-bookkeeping-zero-atom-bookkeeping-commit-failed-step-remains-queued",
                            &crate::i18n_args!("error" => (error).to_string()),
                        ),
                    );
                    session
                        .controller_mut()
                        .fail_ready_calculation(token, failure)
                        .map(|()| ZeroAtomBookkeepingProgress::Held)
                        .map_err(|lifecycle_error| {
                            tr_args(
                                "app-zero-atom-bookkeeping-could-commit-zero-atom-bookkeeping-recording-ready-step-failure",
                                &crate::i18n_args!(
                                    "error" => error.to_string(),
                                    "lifecycle-error" => lifecycle_error.to_string(),
                                ),
                            )
                        })
                }
            }
        }
        CalculationStatus::Held { .. } => Ok(ZeroAtomBookkeepingProgress::Held),
    }
}

fn positions_match_bitwise(first: Position, second: Position) -> bool {
    first.x().value().to_bits() == second.x().value().to_bits()
        && first.y().value().to_bits() == second.y().value().to_bits()
        && first.z().value().to_bits() == second.z().value().to_bits()
}

/// Direct exact comparison between the end-position single-point input and the
/// live scene. Atom order matters because matrix rows are request-row aligned.
/// Position comparison uses IEEE bits rather than tolerance: reuse is never a
/// “close enough” geometry inference. Charge, multiplicity, solvation
/// environment, atomic number and stable IDs are included so a geometry-only
/// comparison cannot reuse output for different quantum input metadata.
fn single_point_request_matches_scene(request: &SinglePointRequest, scene: &ChemicalScene) -> bool {
    if request.atoms().len() != scene.atom_count()
        || i128::from(request.total_charge_e()) != scene.total_charge_e()
        || request.multiplicity() != scene.electronic_state().multiplicity().get()
        || request.solvation_environment() != scene.solvation_environment()
    {
        return false;
    }

    request
        .atoms()
        .iter()
        .zip(scene.atoms())
        .all(|(request_atom, scene_atom)| {
            request_atom.atom_id() == scene_atom.id()
                && request_atom.atomic_number() == scene_atom.species().z()
                && positions_match_bitwise(request_atom.position(), scene_atom.position())
        })
}

fn quantum_output_matches_scene(output: &CommittedQuantumOutput, scene: &ChemicalScene) -> bool {
    single_point_request_matches_scene(&output.request, scene)
}

fn quantum_connectivity_pending_notice(detail: impl AsRef<str>) -> String {
    tr_args(
        "app-quantum-connectivity-quantum-connectivity-pending-unavailable-existing-connectivity-cache",
        &crate::i18n_args!("detail" => detail.as_ref().to_string()),
    )
}

fn quantum_connectivity_update_notice(
    report: &crate::domain::QuantumConnectivityReport,
    conversion_diagnostics: &[String],
) -> String {
    if conversion_diagnostics.is_empty() {
        tr_args(
            "app-quantum-connectivity-quantum-connectivity-updated-reusing-end-position-single-point-output",
            &crate::i18n_args!(
                "formed" => report.formed_count().to_string(),
                "retained" => report.retained_count().to_string(),
                "removed-observed" => report.removed_observed_count().to_string(),
                "removed-unobserved" => report.removed_unobserved_count().to_string(),
                "total" => report.update().bond_count().to_string(),
            ),
        )
    } else {
        tr_args(
            "app-quantum-connectivity-updated-reusing-end-position-output-with-diagnostics",
            &crate::i18n_args!(
                "formed" => report.formed_count().to_string(),
                "retained" => report.retained_count().to_string(),
                "removed-observed" => report.removed_observed_count().to_string(),
                "removed-unobserved" => report.removed_unobserved_count().to_string(),
                "total" => report.update().bond_count().to_string(),
                "diagnostics" => conversion_diagnostics.join("; "),
            ),
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum ManualBondFormationDisabledReason {
    MissingDistinctCapturedEndpoints,
    InvalidCapturedEndpoint { endpoint: String, error: String },
    GeometryNotPlannable(String),
    BackendProbeInProgress,
    BackendUnavailable(String),
    PlacementActive,
    ReanalysisActiveOrBusy(String),
    VerletWorkerActiveOrBusy(String),
}

impl ManualBondFormationDisabledReason {
    fn text(&self) -> String {
        match self {
            Self::MissingDistinctCapturedEndpoints => {
                tr("app-quantum-connectivity-manual-bond-formation-requires-two-distinct-existing")
                    .to_owned()
            }
            Self::InvalidCapturedEndpoint { endpoint, error } => tr_args(
                "app-quantum-connectivity-captured-endpoint-valid-domain-atom-id",
                &crate::i18n_args!("endpoint" => (endpoint).to_string(), "error" => (error).to_string()),
            ),
            Self::GeometryNotPlannable(error) => tr_args(
                "app-quantum-connectivity-manual-bond-formation-geometry-cannot-planned-sourced-covalent",
                &crate::i18n_args!("error" => (error).to_string()),
            ),
            Self::BackendProbeInProgress => {
                tr("app-quantum-connectivity-selected-backend-startup-probe-still-running-so")
                    .to_owned()
            }
            Self::BackendUnavailable(error) => tr_args(
                "app-quantum-connectivity-selected-backend-unavailable",
                &crate::i18n_args!("error" => (error).to_string()),
            ),
            Self::PlacementActive => tr(
                "app-quantum-connectivity-atom-placement-active-cancel-placement-applying-two-atom",
            )
            .to_owned(),
            Self::ReanalysisActiveOrBusy(detail) => tr_args(
                "app-quantum-connectivity-single-point-reanalysis-worker-cannot-overlapped",
                &crate::i18n_args!("detail" => (detail).to_string()),
            ),
            Self::VerletWorkerActiveOrBusy(detail) => tr_args(
                "app-quantum-connectivity-velocity-verlet-backend-worker-cannot-overlapped",
                &crate::i18n_args!("detail" => (detail).to_string()),
            ),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ManualBondFormationGate {
    endpoints: Option<(crate::domain::AtomId, crate::domain::AtomId)>,
    enabled: bool,
    disabled_reason: Option<ManualBondFormationDisabledReason>,
}

fn manual_bond_endpoints_from_invocation(
    invocation_hit: Option<HitTarget>,
    pre_invocation_focus: Option<&Focus>,
) -> Option<(InteractionAtomId, InteractionAtomId)> {
    let (HitTarget::Atom(target), Some(Focus::Atom(focused))) =
        (invocation_hit?, pre_invocation_focus)
    else {
        return None;
    };
    (target != *focused).then_some((target, *focused))
}

fn backend_availability_disabled_reason(
    backend: &ActiveBackendResource,
) -> Option<ManualBondFormationDisabledReason> {
    match &backend.state {
        ActiveBackendState::Available { .. } => None,
        ActiveBackendState::Probing { .. } => {
            Some(ManualBondFormationDisabledReason::BackendProbeInProgress)
        }
        ActiveBackendState::Unavailable { error } => Some(
            ManualBondFormationDisabledReason::BackendUnavailable(error.clone()),
        ),
    }
}

fn reanalysis_busy_disabled_reason(
    backend: &ActiveBackendResource,
) -> Option<ManualBondFormationDisabledReason> {
    let runtime = backend.reanalysis_runtime()?;
    if let Some(job_id) = runtime.active_job_id() {
        let phase = runtime
            .active_phase()
            .map(|phase| phase.to_string())
            .unwrap_or_else(|| tr("app-manual-bond-unknown-phase"));
        return Some(ManualBondFormationDisabledReason::ReanalysisActiveOrBusy(
            tr_args(
                "app-manual-bond-disabled-job-active",
                &crate::i18n_args!("job-id" => (job_id).to_string(), "phase" => (phase).to_string()),
            ),
        ));
    }
    runtime.worker_thread_busy().then(|| {
        ManualBondFormationDisabledReason::ReanalysisActiveOrBusy(
            tr("app-manual-bond-disabled-previous-reanalysis-os-worker-still-physically-running")
                .to_owned(),
        )
    })
}

fn verlet_busy_disabled_reason(
    backend: &ActiveBackendResource,
) -> Option<ManualBondFormationDisabledReason> {
    let runtime = backend.runtime()?;
    if let Some(token) = runtime.active_token() {
        let phase = runtime
            .active_phase()
            .map(|phase| phase.to_string())
            .unwrap_or_else(|| tr("app-manual-bond-unknown-phase"));
        return Some(ManualBondFormationDisabledReason::VerletWorkerActiveOrBusy(
            tr_args(
                "app-manual-bond-disabled-calculation-token-active",
                &crate::i18n_args!("token" => format!("{:?}", token), "phase" => (phase).to_string()),
            ),
        ));
    }
    runtime.worker_thread_busy().then(|| {
        ManualBondFormationDisabledReason::VerletWorkerActiveOrBusy(
            tr("app-manual-bond-disabled-previous-velocity-verlet-os-worker-still-physically-running").to_owned(),
        )
    })
}

fn manual_bond_formation_gate_for_domain_endpoints(
    scene: &ChemicalScene,
    backend: &ActiveBackendResource,
    placement_active: bool,
    first: crate::domain::AtomId,
    second: crate::domain::AtomId,
) -> ManualBondFormationGate {
    let disabled_reason = if let Err(error) =
        scene.plan_manual_bond_formation_geometry(first, second, &ReferenceDataLookup)
    {
        Some(ManualBondFormationDisabledReason::GeometryNotPlannable(
            error.to_string(),
        ))
    } else if let Some(reason) = backend_availability_disabled_reason(backend) {
        Some(reason)
    } else if placement_active {
        Some(ManualBondFormationDisabledReason::PlacementActive)
    } else if let Some(reason) = reanalysis_busy_disabled_reason(backend) {
        Some(reason)
    } else {
        verlet_busy_disabled_reason(backend)
    };
    ManualBondFormationGate {
        endpoints: Some((first, second)),
        enabled: disabled_reason.is_none(),
        disabled_reason,
    }
}

fn manual_bond_formation_gate_for_context(
    scene: &ChemicalScene,
    backend: &ActiveBackendResource,
    placement_active: bool,
    invocation_hit: Option<HitTarget>,
    pre_invocation_focus: Option<&Focus>,
) -> ManualBondFormationGate {
    let missing = || ManualBondFormationGate {
        endpoints: None,
        enabled: false,
        disabled_reason: Some(ManualBondFormationDisabledReason::MissingDistinctCapturedEndpoints),
    };
    let Some((target, focused)) =
        manual_bond_endpoints_from_invocation(invocation_hit, pre_invocation_focus)
    else {
        return missing();
    };
    let first = match domain_atom_id(target) {
        Ok(atom_id) => atom_id,
        Err(error) => {
            return ManualBondFormationGate {
                endpoints: None,
                enabled: false,
                disabled_reason: Some(ManualBondFormationDisabledReason::InvalidCapturedEndpoint {
                    endpoint: tr("app-manual-bond-right-click-target"),
                    error: error.to_string(),
                }),
            };
        }
    };
    let second = match domain_atom_id(focused) {
        Ok(atom_id) => atom_id,
        Err(error) => {
            return ManualBondFormationGate {
                endpoints: None,
                enabled: false,
                disabled_reason: Some(ManualBondFormationDisabledReason::InvalidCapturedEndpoint {
                    endpoint: tr("app-manual-bond-pre-right-click-focus"),
                    error: error.to_string(),
                }),
            };
        }
    };
    manual_bond_formation_gate_for_domain_endpoints(scene, backend, placement_active, first, second)
}

#[derive(Clone, Debug, PartialEq)]
enum ManualBondFormationAttemptOutcome {
    RejectedBeforeEdit {
        reason: ManualBondFormationDisabledReason,
    },
    CommandRejected {
        error: String,
    },
    GeometryAppliedButReanalysisNotStarted {
        detail: String,
        generation: u64,
        structure_revision: u64,
    },
    Started {
        job_id: ReanalysisJobId,
        generation: u64,
        structure_revision: u64,
        first_atom_id: crate::domain::AtomId,
        second_atom_id: crate::domain::AtomId,
    },
}

fn discard_invalidated_verlet_work_exact(
    backend: &mut ActiveBackendResource,
    invalidated: &CalculationStatus,
) {
    match invalidated {
        CalculationStatus::Pending { token, .. } => {
            if let Some(runtime) = backend.runtime_mut() {
                runtime.cancel_active_token(*token);
            }
            backend.discard_pending_langevin_rng_for_token(*token);
        }
        CalculationStatus::ReadyToIntegrate { token, .. } => {
            if backend
                .ready_computation
                .as_ref()
                .is_some_and(|computation| computation.token() == *token)
            {
                backend.ready_computation = None;
            }
            backend.discard_pending_langevin_rng_for_token(*token);
        }
        CalculationStatus::Idle | CalculationStatus::Held { .. } => {}
    }
}

/// Revalidates, applies only the domain geometry command through the session,
/// and starts the exact post-edit backend reanalysis. This function deliberately
/// does not insert connectivity or treat user intent as chemical evidence.
fn attempt_manual_bond_formation(
    session: &mut SessionState,
    backend: &mut ActiveBackendResource,
    first_atom_id: crate::domain::AtomId,
    second_atom_id: crate::domain::AtomId,
    placement_active: bool,
) -> ManualBondFormationAttemptOutcome {
    let gate = manual_bond_formation_gate_for_domain_endpoints(
        session.scene(),
        backend,
        placement_active,
        first_atom_id,
        second_atom_id,
    );
    if !gate.enabled {
        return ManualBondFormationAttemptOutcome::RejectedBeforeEdit {
            reason: gate
                .disabled_reason
                .unwrap_or(ManualBondFormationDisabledReason::MissingDistinctCapturedEndpoints),
        };
    }

    session.controller_mut().pause();
    let command = match session.scene().plan_manual_bond_formation_geometry(
        first_atom_id,
        second_atom_id,
        &ReferenceDataLookup,
    ) {
        Ok(command) => command,
        Err(error) => {
            return ManualBondFormationAttemptOutcome::CommandRejected {
                error: tr_args(
                    "app-manual-bond-manual-bond-formation-geometry-replanning-failed-edit",
                    &crate::i18n_args!("error" => (error).to_string()),
                ),
            };
        }
    };

    let edit_outcome = match session.apply_command(command) {
        Ok(edit_outcome) => edit_outcome,
        Err(error) => {
            return ManualBondFormationAttemptOutcome::CommandRejected {
                error: tr_args(
                    "app-manual-bond-session-rejected-validated-manual-formation-geometry-command",
                    &crate::i18n_args!("error" => (error).to_string()),
                ),
            };
        }
    };
    let invalidated_calculation = edit_outcome
        .calculation_invalidation()
        .invalidated_calculation()
        .cloned();
    let structure_revision = edit_outcome.outcome().revision();
    if let Some(invalidated) = invalidated_calculation.as_ref() {
        discard_invalidated_verlet_work_exact(backend, invalidated);
    }
    // Defense in depth: if lifecycle invalidation and worker ownership ever
    // disagree, request cancellation by exact liveness rules before considering
    // another backend job. No result from the old worker can be committed.
    cancel_stale_active_backend_work(session, backend);

    let generation = session.calculation_generation();
    let structure_revision = if structure_revision == session.scene().structure_revision() {
        structure_revision
    } else {
        return ManualBondFormationAttemptOutcome::GeometryAppliedButReanalysisNotStarted {
            detail: tr_args(
                "app-manual-bond-internal-revision-inconsistency-applying-geometry-command-revision",
                &crate::i18n_args!("structure-revision" => (structure_revision).to_string(), "value" => (session.scene().structure_revision()).to_string()),
            ),
            generation,
            structure_revision: session.scene().structure_revision(),
        };
    };

    if backend.verlet_worker_busy_or_active() {
        return ManualBondFormationAttemptOutcome::GeometryAppliedButReanalysisNotStarted {
            detail: tr("app-manual-bond-geometry-edit-applied-playback-remains-paused-but")
                .to_owned(),
            generation,
            structure_revision,
        };
    }
    if backend.reanalysis_worker_busy_or_active() {
        return ManualBondFormationAttemptOutcome::GeometryAppliedButReanalysisNotStarted {
            detail: tr("app-manual-bond-geometry-edit-applied-playback-remains-paused-but-2")
                .to_owned(),
            generation,
            structure_revision,
        };
    }

    let request = match single_point_request_from_scene(session.scene(), &ReferenceDataLookup) {
        Ok(request) => request,
        Err(error) => {
            return ManualBondFormationAttemptOutcome::GeometryAppliedButReanalysisNotStarted {
                detail: tr_args(
                    "app-manual-bond-geometry-edit-applied-playback-remains-paused-but-4",
                    &crate::i18n_args!("error" => (error).to_string()),
                ),
                generation,
                structure_revision,
            };
        }
    };

    let Some(reanalysis_runtime) = backend.reanalysis_runtime_mut() else {
        return ManualBondFormationAttemptOutcome::GeometryAppliedButReanalysisNotStarted {
            detail: tr("app-manual-bond-geometry-edit-applied-playback-remains-paused-but-3")
                .to_owned(),
            generation,
            structure_revision,
        };
    };
    match reanalysis_runtime.start_job(generation, structure_revision, request) {
        Ok(job_id) => {
            backend.pending_manual_bond_reanalysis = Some(PendingManualBondReanalysis {
                job_id,
                first_atom_id,
                second_atom_id,
                generation,
                structure_revision,
            });
            ManualBondFormationAttemptOutcome::Started {
                job_id,
                generation,
                structure_revision,
                first_atom_id,
                second_atom_id,
            }
        }
        Err(error) => ManualBondFormationAttemptOutcome::GeometryAppliedButReanalysisNotStarted {
            detail: tr_args(
                "app-manual-bond-geometry-edit-applied-playback-remains-paused-but-5",
                &crate::i18n_args!("error" => (error).to_string()),
            ),
            generation,
            structure_revision,
        },
    }
}

fn manual_bond_reanalysis_update_notice(
    report: &crate::domain::QuantumConnectivityReport,
    conversion_diagnostics: &[String],
    first_atom_id: crate::domain::AtomId,
    second_atom_id: crate::domain::AtomId,
) -> String {
    if conversion_diagnostics.is_empty() {
        tr_args(
            "app-manual-bond-reanalysis-quantum-connectivity-updated-terminal-backend-single-point-reanalysis",
            &crate::i18n_args!(
                "first-atom-id" => first_atom_id.to_string(),
                "second-atom-id" => second_atom_id.to_string(),
                "formed" => report.formed_count().to_string(),
                "retained" => report.retained_count().to_string(),
                "removed-observed" => report.removed_observed_count().to_string(),
                "removed-unobserved" => report.removed_unobserved_count().to_string(),
                "total" => report.update().bond_count().to_string(),
            ),
        )
    } else {
        tr_args(
            "app-manual-bond-reanalysis-updated-terminal-reanalysis-with-diagnostics",
            &crate::i18n_args!(
                "first-atom-id" => first_atom_id.to_string(),
                "second-atom-id" => second_atom_id.to_string(),
                "formed" => report.formed_count().to_string(),
                "retained" => report.retained_count().to_string(),
                "removed-observed" => report.removed_observed_count().to_string(),
                "removed-unobserved" => report.removed_unobserved_count().to_string(),
                "total" => report.update().bond_count().to_string(),
                "diagnostics" => conversion_diagnostics.join("; "),
            ),
        )
    }
}

fn remember_manual_reanalysis_terminal_notice(
    shell: &mut ShellUiState,
    generation: u64,
    structure_revision: u64,
    text: String,
) {
    shell.analysis_notice = Some(text.clone());
    shell.manual_bond_reanalysis_terminal_notice = Some(ManualBondReanalysisTerminalNotice {
        generation,
        structure_revision,
        text,
    });
}

/// Cancels and clears exact pending manual-reanalysis state when generation or
/// structure revision no longer matches. The returned record lets a caller
/// place the user-facing notice in the channel appropriate to that edit path
/// without ever committing or reusing the stale job.
fn cancel_stale_manual_reanalysis_after_authoritative_change(
    session: &SessionState,
    backend: &mut ActiveBackendResource,
) -> Option<(PendingManualBondReanalysis, bool)> {
    let stale = backend.pending_manual_bond_reanalysis.filter(|pending| {
        pending.generation != session.calculation_generation()
            || pending.structure_revision != session.scene().structure_revision()
    });
    let pending = stale?;
    let cancellation_requested = backend
        .reanalysis_runtime_mut()
        .is_some_and(|runtime| runtime.cancel_job(pending.job_id));
    backend.pending_manual_bond_reanalysis = None;
    Some((pending, cancellation_requested))
}

fn manual_reanalysis_superseded_notice(
    pending: PendingManualBondReanalysis,
    cancellation_requested: bool,
) -> String {
    tr_args(
        "app-manual-bond-reanalysis-manual-bond-formation-reanalysis-atoms-superseded-authoritative-state",
        &crate::i18n_args!("value" => (pending.job_id).to_string(), "value-2" => (pending.first_atom_id).to_string(), "value-3" => (pending.second_atom_id).to_string(), "value-4" => (if cancellation_requested {
            tr("app-manual-bond-reanalysis-requested")
        } else {
            tr("app-manual-bond-reanalysis-could-requested-matching-worker-already-finished-absent")
        }).to_string()),
    )
}

/// Central periodic counterpart for every authoritative edit path, including
/// edit paths whose input system does not own the backend resource.
fn reconcile_manual_reanalysis_after_authoritative_change(
    session: &SessionState,
    backend: &mut ActiveBackendResource,
    shell: &mut ShellUiState,
) {
    let Some((pending, cancellation_requested)) =
        cancel_stale_manual_reanalysis_after_authoritative_change(session, backend)
    else {
        return;
    };
    shell.manual_bond_reanalysis_terminal_notice = None;
    shell.control_notice = Some(manual_reanalysis_superseded_notice(
        pending,
        cancellation_requested,
    ));
}

fn drain_manual_bond_reanalysis_messages(
    mut session: ResMut<SessionResource>,
    mut backend: ResMut<ActiveBackendResource>,
    mut shell: ResMut<ShellUiState>,
) {
    drain_manual_bond_reanalysis_messages_inner(&mut session.0, backend.as_mut(), shell.as_mut());
}

fn drain_manual_bond_reanalysis_messages_inner(
    session: &mut SessionState,
    backend: &mut ActiveBackendResource,
    shell: &mut ShellUiState,
) {
    reconcile_manual_reanalysis_after_authoritative_change(session, backend, shell);
    let messages = match backend.reanalysis_runtime_mut() {
        Some(runtime) => runtime.drain_messages(),
        None => Vec::new(),
    };

    for message in messages {
        if message.is_late_after_terminal() {
            // A late physical outcome after watchdog/supervision is diagnostic
            // bookkeeping by construction and never has a commit path.
            continue;
        }
        if !message.is_terminal() {
            continue;
        }
        let exact_pending = backend
            .pending_manual_bond_reanalysis
            .as_ref()
            .filter(|pending| pending.job_id == message.job_id())
            .copied();
        let Some(pending) = exact_pending else {
            // Cancelled, superseded or otherwise unknown jobs are drained but
            // never committed. The runtime orders messages exactly, so this is
            // not loss of evidence; it is explicit staleness bookkeeping.
            continue;
        };
        backend.pending_manual_bond_reanalysis = None;

        let identity_current = pending.generation == session.calculation_generation()
            && pending.structure_revision == session.scene().structure_revision()
            && message.generation() == pending.generation
            && message.structure_revision() == pending.structure_revision;
        let request_current =
            single_point_request_matches_scene(message.request(), session.scene());
        if !identity_current || !request_current {
            let detail = tr_args(
                "app-manual-bond-reanalysis-terminal-manual-bond-formation-reanalysis-rejected-stale-exact",
                &crate::i18n_args!("value" => (pending.job_id).to_string(), "identity-current" => (identity_current).to_string(), "request-current" => (request_current).to_string()),
            );
            shell.analysis_notice = Some(quantum_connectivity_pending_notice(&detail));
            continue;
        }

        match message {
            ReanalysisJobMessage::Succeeded(success) => {
                match quantum_connectivity_input_from_single_point(
                    success.backend_descriptor().kind(),
                    success.request(),
                    success.output(),
                    &session.bond_analysis_thresholds(),
                ) {
                    Ok(input) => {
                        let observations = input.observations().to_vec();
                        let conversion_diagnostics = input.diagnostics().to_vec();
                        let provenance = input.provenance().clone();
                        match session.update_quantum_connectivity(
                            observations,
                            CalculationGeneration(pending.generation),
                            provenance,
                        ) {
                            Ok(report) => {
                                shell.manual_bond_reanalysis_terminal_notice = None;
                                shell.analysis_notice = Some(manual_bond_reanalysis_update_notice(
                                    &report,
                                    &conversion_diagnostics,
                                    pending.first_atom_id,
                                    pending.second_atom_id,
                                ));
                                shell.scene_dirty = true;
                            }
                            Err(error) => {
                                let detail = tr_args(
                                    "app-manual-bond-reanalysis-manual-reanalysis-produced-convertible-observations-but-domain",
                                    &crate::i18n_args!(
                                        "job-id" => pending.job_id.to_string(),
                                        "error" => error.to_string(),
                                    ),
                                );
                                remember_manual_reanalysis_terminal_notice(
                                    shell,
                                    pending.generation,
                                    pending.structure_revision,
                                    quantum_connectivity_pending_notice(&detail),
                                );
                            }
                        }
                    }
                    Err(error) => {
                        let detail = tr_args(
                            "app-manual-bond-reanalysis-manual-reanalysis-output-could-converted-provenanced-quantum",
                            &crate::i18n_args!("value" => (pending.job_id).to_string(), "error" => (error).to_string()),
                        );
                        remember_manual_reanalysis_terminal_notice(
                            shell,
                            pending.generation,
                            pending.structure_revision,
                            quantum_connectivity_pending_notice(&detail),
                        );
                    }
                }
            }
            ReanalysisJobMessage::Failed(failure) => {
                let detail = if failure.error().is_cancellation() {
                    tr_args(
                        "app-manual-bond-reanalysis-manual-reanalysis-cooperatively-cancelled-during-cancellation-bookkeeping",
                        &crate::i18n_args!("value" => (pending.job_id).to_string(), "value-2" => (failure.error().phase()).to_string()),
                    )
                } else {
                    tr_args(
                        "app-manual-bond-reanalysis-manual-reanalysis-failed-during-existing-connectivity-left",
                        &crate::i18n_args!("value" => (pending.job_id).to_string(), "value-2" => (failure.error().phase()).to_string(), "value-3" => (failure.error()).to_string()),
                    )
                };
                remember_manual_reanalysis_terminal_notice(
                    shell,
                    pending.generation,
                    pending.structure_revision,
                    quantum_connectivity_pending_notice(&detail),
                );
            }
        }
    }
}

fn fail_pending_calculation(
    session: &mut SessionState,
    shell: &mut ShellUiState,
    token: CalculationToken,
    failure: CalculationFailure,
    context: impl AsRef<str>,
) {
    if let Err(error) = session.controller_mut().fail_calculation(token, failure) {
        shell.control_notice = Some(tr_args(
            "app-calculation-lifecycle-internal-calculation-lifecycle-inconsistency-recording-recovery-fabricated",
            &crate::i18n_args!("context" => context.as_ref().to_string(), "error" => (error).to_string()),
        ));
    }
}

fn drain_backend_verlet_messages(
    mut session: ResMut<SessionResource>,
    mut backend: ResMut<ActiveBackendResource>,
    mut shell: ResMut<ShellUiState>,
) {
    drain_backend_verlet_messages_inner(&mut session.0, backend.as_mut(), shell.as_mut());
}

fn drain_backend_verlet_messages_inner(
    session: &mut SessionState,
    backend: &mut ActiveBackendResource,
    shell: &mut ShellUiState,
) {
    let messages = match backend.runtime_mut() {
        Some(runtime) => runtime.drain_messages(),
        None => Vec::new(),
    };

    for message in messages {
        let token = message.token();
        let expected_structure_revision = message.expected_structure_revision();
        let live_pending = message_matches_live_pending(
            token,
            expected_structure_revision,
            &session.controller().calculation_status(),
            session.calculation_generation(),
            session.scene().structure_revision(),
        );
        if !live_pending {
            // Edits, undo/redo, load and invalidation can race a worker. Such
            // terminal messages are bookkeeping only and must never mutate the
            // scene, connectivity or simulation time. Their token-bound noise
            // candidate can never become committable and is discarded exactly
            // by token rather than overwriting a newer attempt's candidate.
            backend.discard_pending_langevin_rng_for_token(token);
            continue;
        }

        match message {
            VerletStepMessage::Succeeded { computation, .. } => {
                let computation = *computation;
                match session
                    .controller_mut()
                    .finish_calculation_with_validated_forces(
                        token,
                        computation.validated_end_forces(),
                    ) {
                    Ok(()) => {
                        backend.ready_computation = Some(computation);
                    }
                    Err(error) => {
                        backend.discard_pending_langevin_rng_for_token(token);
                        shell.control_notice = Some(tr_args(
                            "app-calculation-lifecycle-internal-calculation-lifecycle-inconsistency-live-pending-token",
                            &crate::i18n_args!("token" => format!("{:?}", token), "error" => (error).to_string()),
                        ));
                    }
                }
            }
            VerletStepMessage::Failed { error, .. } => {
                if error.is_cancellation() {
                    // Cancellation is cooperative bookkeeping, not a scientific
                    // failure. The ordered step remains queued and may be started
                    // again with a fresh nonce; no failure hold is fabricated.
                    if let Err(cancel_error) = session.controller_mut().cancel_calculation(token) {
                        shell.control_notice = Some(tr_args(
                            "app-calculation-lifecycle-internal-calculation-lifecycle-inconsistency-recording-cancellation-token",
                            &crate::i18n_args!("token" => format!("{:?}", token), "cancel-error" => (cancel_error).to_string()),
                        ));
                    }
                } else {
                    let failure = calculation_failure_from_verlet_error(&error);
                    fail_pending_calculation(
                        session,
                        shell,
                        token,
                        failure,
                        tr("app-calculation-lifecycle-backend-calculation-failure"),
                    );
                }
                backend.discard_pending_langevin_rng_for_token(token);
            }
        }
    }
}

fn commit_ready_backend_step_if_possible(
    session: &mut SessionState,
    backend: &mut ActiveBackendResource,
    shell: &mut ShellUiState,
) {
    let status = session.controller().calculation_status();

    // A ready computation is valid only while the controller still exposes the
    // exact same ready token. Invalidation caused by edits/load/undo/redo makes
    // the retained integrated states stale bookkeeping; dropping them here is
    // not recovery and does not mutate authoritative state.
    if let Some(ready_token) = backend
        .ready_computation
        .as_ref()
        .map(VerletStepComputation::token)
    {
        let still_live = matches!(
            &status,
            CalculationStatus::ReadyToIntegrate { token, .. } if *token == ready_token
        );
        if !still_live {
            backend.ready_computation = None;
            backend.discard_pending_langevin_rng_for_token(ready_token);
        }
    }

    let CalculationStatus::ReadyToIntegrate { token, .. } = status else {
        return;
    };

    let consistency_problem = match backend.ready_computation.as_ref() {
        None => Some(
            tr("app-integration-commit-controller-ready-but-retained-velocity-verlet-computation-missing")
                .to_owned(),
        ),
        Some(computation) if computation.token() != token => Some(tr_args("app-integration-commit-controller-ready-token-does-match-retained-computation", &crate::i18n_args!("token" => format!("{:?}", token), "value" => format!("{:?}", computation.token())))),
        Some(computation)
            if computation.expected_structure_revision()
                != session.scene().structure_revision() =>
        {
            Some(tr_args("app-integration-commit-retained-computation-structure-revision-does-match-live", &crate::i18n_args!("value" => (computation.expected_structure_revision()).to_string(), "value-2" => (session.scene().structure_revision()).to_string())))
        }
        Some(computation)
            if computation.token().authoritative_generation()
                != session.calculation_generation() =>
        {
            Some(tr_args("app-integration-commit-retained-computation-generation-does-match-live-authoritative", &crate::i18n_args!("value" => (computation.token().authoritative_generation()).to_string(), "value-2" => (session.calculation_generation()).to_string())))
        }
        Some(computation)
            if computation.langevin_settings().is_some()
                && !backend
                    .pending_langevin_rng
                    .as_ref()
                    .is_some_and(|(pending_token, _)| *pending_token == computation.token()) =>
        {
            Some(tr_args("app-integration-commit-retained-langevin-computation-token-has-matching-commit-only", &crate::i18n_args!("value" => format!("{:?}", computation.token()))))
        }
        Some(_) => None,
    };

    if let Some(problem) = consistency_problem {
        let failure = CalculationFailure::new(
            CalculationFailureKind::IntegrationUnstable,
            tr_args(
                "app-integration-commit-internal-integration-consistency-error-commit-step-remains",
                &crate::i18n_args!("problem" => (problem).to_string()),
            ),
        );
        match session
            .controller_mut()
            .fail_ready_calculation(token, failure)
        {
            Ok(()) => {
                shell.control_notice = Some(tr_args(
                    "app-integration-commit-internal-integration-consistency-error-playback-paused-step",
                    &crate::i18n_args!("problem" => (problem).to_string()),
                ));
            }
            Err(error) => {
                shell.control_notice = Some(tr_args(
                    "app-integration-commit-internal-integration-lifecycle-inconsistency-recording-ready-step-failure",
                    &crate::i18n_args!("problem" => (problem).to_string(), "error" => (error).to_string()),
                ));
            }
        }
        return;
    }

    // Pausing forbids time/state commitment but does not discard the ready
    // computation. It remains retained so a later resume or single-step mode
    // can commit exactly the validated worker output.
    if matches!(session.controller().playback_state(), PlaybackState::Paused) {
        return;
    }

    let commit_result = match backend.ready_computation.as_ref() {
        Some(computation) => session.commit_integrated_step(token, computation.integrated_states()),
        None => unreachable!("missing computation was handled above"),
    };

    match commit_result {
        Ok(outcome) => {
            let computation = backend
                .ready_computation
                .take()
                .expect("the ready computation was present before a successful commit");
            if computation.langevin_settings().is_some() {
                let (pending_token, candidate_rng) = backend
                    .pending_langevin_rng
                    .take()
                    .expect("the preflight consistency check required a Langevin RNG candidate");
                assert_eq!(
                    pending_token,
                    computation.token(),
                    "the preflight consistency check required a Langevin RNG candidate for this computation token"
                );
                *session.rng_mut() = candidate_rng;
            } else {
                backend.discard_pending_langevin_rng_for_token(computation.token());
            }
            let descriptor = computation.backend_descriptor().clone();
            backend.committed_quantum_output = Some(CommittedQuantumOutput {
                request: computation.end_single_point_request().clone(),
                output: computation.end_output().clone(),
                descriptor: descriptor.clone(),
            });
            let periodic_table_data_version = session
                .method_metadata()
                .periodic_table_data_version()
                .map(str::to_owned);
            let method_metadata = MethodMetadata::new(
                Some(descriptor.kind().as_str().to_owned()),
                descriptor.backend_version().map(str::to_owned),
                Some(descriptor.method_name().to_owned()),
                descriptor.method_version().map(str::to_owned),
                periodic_table_data_version,
            );
            if session.set_method_metadata(method_metadata) {
                shell.scene_dirty = true;
            }
            if session.bond_analysis_mode() == BondAnalysisMode::Quantum
                && let Some(quantum_output) = backend.committed_quantum_output.as_ref()
            {
                shell.analysis_notice = Some(refresh_quantum_connectivity_from_committed_output(
                    session,
                    quantum_output,
                ));
            } else if session.bond_analysis_mode() == BondAnalysisMode::DistanceFallback {
                shell.analysis_notice =
                    Some(refresh_distance_connectivity_from_current_geometry(session));
            }
            debug_assert_eq!(
                outcome.structure_revision(),
                session.scene().structure_revision()
            );
        }
        Err(error) => {
            let failure = CalculationFailure::new(
                CalculationFailureKind::IntegrationUnstable,
                tr_args(
                    "app-integration-commit-validated-backend-integration-could-committed-atomically-step",
                    &crate::i18n_args!("error" => (error).to_string()),
                ),
            );
            match session
                .controller_mut()
                .fail_ready_calculation(token, failure)
            {
                Ok(()) => {
                    shell.control_notice = Some(tr_args(
                        "app-integration-commit-integration-commit-failed-token-playback-paused-step",
                        &crate::i18n_args!("token" => format!("{:?}", token), "error" => (error).to_string()),
                    ));
                }
                Err(lifecycle_error) => {
                    shell.control_notice = Some(tr_args(
                        "app-integration-commit-internal-integration-lifecycle-inconsistency-token-commit-failed",
                        &crate::i18n_args!("token" => format!("{:?}", token), "error" => (error).to_string(), "lifecycle-error" => (lifecycle_error).to_string()),
                    ));
                }
            }
        }
    }
}

fn start_backend_calculation_if_needed(
    session: &mut SessionState,
    backend: &mut ActiveBackendResource,
    shell: &mut ShellUiState,
) {
    if !session.controller().calculation_needed()
        || !matches!(
            session.controller().calculation_status(),
            CalculationStatus::Idle
        )
    {
        return;
    }

    // A probe in progress is neither availability nor unavailability evidence.
    // Keep the oldest step queued and idle until the terminal probe outcome;
    // starting and immediately failing it now would create a spurious held
    // scientific failure for what is only startup scheduling latency.
    if backend.probe_in_progress() {
        return;
    }

    // A cancellation request is cooperative: a stale subprocess-backed worker
    // may still be winding down after the controller has returned to Idle. Do
    // not consume a fresh token and then misreport `StepAlreadyActive` as a
    // scientific/start failure. Leave the ordered step queued until the stale
    // worker's terminal cancellation message is drained and the runtime slot is
    // genuinely free. Physical occupancy counts even after logical terminal
    // supervision because Rust cannot force-kill the OS worker.
    if backend.verlet_worker_busy_or_active() {
        return;
    }

    // The reanalysis coordinator shares the same backend handle. Starting a
    // two-single-point Verlet worker while a standalone reanalysis is active
    // or physically winding down would hide overlapping quantum calculations,
    // so the ordered dynamics step stays queued without a failure hold.
    if backend.reanalysis_worker_busy_or_active() {
        return;
    }

    let structure_revision = session.scene().structure_revision();
    let token = match session.controller_mut().begin_next_calculation() {
        Ok(token) => token,
        Err(error) => {
            shell.control_notice = Some(tr_args(
                "app-backend-calculation-internal-scheduling-inconsistency-calculation-work-reported-needed",
                &crate::i18n_args!("error" => (error).to_string()),
            ));
            return;
        }
    };

    let step = match session.controller().calculation_status() {
        CalculationStatus::Pending {
            token: pending_token,
            step,
        } if pending_token == token => step,
        unexpected => {
            fail_pending_calculation(
                session,
                shell,
                token,
                CalculationFailure::new(
                    CalculationFailureKind::Other,
                    tr_args(
                        "app-backend-calculation-internal-scheduling-inconsistency-beginning-calculation-unexpected-lifecycle",
                        &crate::i18n_args!("unexpected" => format!("{:?}", unexpected)),
                    ),
                ),
                tr("app-backend-calculation-calculation-start-lifecycle-inconsistency"),
            );
            return;
        }
    };

    if let Some(error) = backend.unavailable_error() {
        fail_pending_calculation(
            session,
            shell,
            token,
            CalculationFailure::new(
                CalculationFailureKind::BackendUnavailable,
                tr_args(
                    "app-backend-calculation-selected-backend-unavailable-other-backend-tried-forces",
                    &crate::i18n_args!("value" => (backend.selected_kind.display_name()).to_string(), "error" => (error).to_string()),
                ),
            ),
            tr("app-backend-calculation-backend-unavailability"),
        );
        return;
    }

    let snapshot = match CalculationSnapshot::from_scene(
        session.scene(),
        token,
        step,
        &ReferenceDataLookup,
    ) {
        Ok(snapshot) => snapshot,
        Err(error) => {
            let kind = snapshot_failure_kind(&error);
            fail_pending_calculation(
                session,
                shell,
                token,
                CalculationFailure::new(
                    kind,
                    tr_args(
                        "app-backend-calculation-could-construct-immutable-quantum-calculation-snapshot-forces",
                        &crate::i18n_args!("error" => (error).to_string()),
                    ),
                ),
                tr("app-backend-calculation-snapshot-construction-failure"),
            );
            return;
        }
    };

    let (langevin_plan, langevin_rng_candidate) = match session.thermostat().langevin() {
        Some(settings) => {
            let atom_ids = snapshot
                .atoms()
                .iter()
                .map(|atom| atom.atom_id())
                .collect::<Vec<_>>();
            let expected_inputs = thermostat_inputs_for_snapshot(&snapshot);
            let mut candidate_rng = session.rng().clone();
            match sample_langevin_noise(&atom_ids, &mut candidate_rng) {
                Ok(noise) => (
                    Some(LangevinStepPlan::new(
                        token,
                        settings,
                        noise,
                        expected_inputs,
                    )),
                    Some(candidate_rng),
                ),
                Err(error) => {
                    fail_pending_calculation(
                        session,
                        shell,
                        token,
                        CalculationFailure::new(
                            CalculationFailureKind::Other,
                            tr_args(
                                "app-backend-calculation-could-sample-deterministic-token-bound-langevin-noise-backend",
                                &crate::i18n_args!("error" => error.to_string()),
                            ),
                        ),
                        tr("app-backend-calculation-langevin-noise-sampling-failure"),
                    );
                    return;
                }
            }
        }
        None => (None, None),
    };

    let start_result = {
        let Some(runtime) = backend.runtime_mut() else {
            fail_pending_calculation(
                session,
                shell,
                token,
                CalculationFailure::new(
                    CalculationFailureKind::BackendUnavailable,
                    tr(
                        "app-backend-calculation-selected-backend-runtime-unavailable-forces-fabricated",
                    ),
                ),
                tr("app-backend-calculation-missing-backend-runtime"),
            );
            return;
        };
        runtime.start_snapshot_with_langevin_plan(snapshot, structure_revision, langevin_plan)
    };

    match start_result {
        Ok(started_token) if started_token == token => {
            backend.pending_langevin_rng =
                langevin_rng_candidate.map(|candidate_rng| (token, candidate_rng));
        }
        Ok(started_token) => {
            if let Some(runtime) = backend.runtime_mut() {
                runtime.cancel_active_token(started_token);
            }
            backend.pending_langevin_rng = None;
            fail_pending_calculation(
                session,
                shell,
                token,
                CalculationFailure::new(
                    CalculationFailureKind::Other,
                    tr_args(
                        "app-backend-calculation-internal-backend-runtime-inconsistency-started-token-did",
                        &crate::i18n_args!("started-token" => format!("{:?}", started_token), "token" => format!("{:?}", token)),
                    ),
                ),
                tr("app-backend-calculation-backend-worker-token-mismatch"),
            );
        }
        Err(error) => {
            backend.pending_langevin_rng = None;
            let kind = start_failure_kind(&error);
            fail_pending_calculation(
                session,
                shell,
                token,
                CalculationFailure::new(
                    kind,
                    tr_args(
                        "app-backend-calculation-could-start-asynchronous-velocity-verlet-backend-worker-forces",
                        &crate::i18n_args!("error" => (error).to_string()),
                    ),
                ),
                tr("app-backend-calculation-backend-worker-start-failure"),
            );
        }
    }
}

fn simulation_tick(
    time: Res<Time>,
    mut session: ResMut<SessionResource>,
    mut backend: ResMut<ActiveBackendResource>,
    mut shell: ResMut<ShellUiState>,
) {
    let atom_count = session.0.scene().atom_count();
    let simulation_time_before = session.0.controller().simulation_time().as_f64();
    let tick_report = {
        let controller = session.0.controller_mut();
        controller.advance_wall_clock(time.delta())
    };
    record_rejected_simulation_time(shell.as_mut(), tick_report.rejected_simulation_fs);

    // Edit call sites intentionally do not carry invalidation reports into this
    // system. Re-derive staleness from the exact controller token, generation
    // and structure revision before any new work is started. Pausing alone is
    // not staleness and never triggers cancellation here.
    cancel_stale_active_backend_work(&session.0, backend.as_mut());

    if atom_count != 0 {
        commit_ready_backend_step_if_possible(&mut session.0, backend.as_mut(), shell.as_mut());
        start_backend_calculation_if_needed(&mut session.0, backend.as_mut(), shell.as_mut());
    } else {
        // A zero-atom vacuum has no positions or forces to integrate. The final
        // commit goes through the session aggregate so controller time
        // bookkeeping and scene invariants remain one consistent boundary.
        loop {
            match advance_zero_atom_bookkeeping_once(&mut session.0) {
                Ok(ZeroAtomBookkeepingProgress::Began(_))
                | Ok(ZeroAtomBookkeepingProgress::Finished(_))
                | Ok(ZeroAtomBookkeepingProgress::Committed(_)) => {}
                Ok(ZeroAtomBookkeepingProgress::NoWork)
                | Ok(ZeroAtomBookkeepingProgress::Held)
                | Ok(ZeroAtomBookkeepingProgress::ReadyPaused) => break,
                Err(error) => {
                    shell.control_notice = Some(tr_args(
                        "app-simulation-zero-atom-bookkeeping-inconsistency-recovery-fabricated",
                        &crate::i18n_args!("error" => (error).to_string()),
                    ));
                    break;
                }
            }
        }
    }

    if session.0.controller().simulation_time().as_f64() != simulation_time_before {
        shell.scene_dirty = true;
    }
}

/// Converts the exact committed end-position single-point output into the
/// session's quantum connectivity cache when that output still matches the
/// live scene. The returned text is presentation only; successful conversion
/// must happen at the commit boundary so rendering never passes through an
/// intermediate frame in which the post-commit generation invalidation has
/// hidden the previous connectivity but the matching end-point evidence has
/// not yet been converted.
fn refresh_quantum_connectivity_from_committed_output(
    session: &mut SessionState,
    quantum_output: &CommittedQuantumOutput,
) -> String {
    if !quantum_output_matches_scene(quantum_output, session.scene()) {
        return quantum_connectivity_pending_notice(tr(
            "app-connectivity-stored-end-position-output-does-exactly-match-current",
        ));
    }

    match quantum_connectivity_input_from_single_point(
        quantum_output.descriptor.kind(),
        &quantum_output.request,
        &quantum_output.output,
        &session.bond_analysis_thresholds(),
    ) {
        Ok(input) => {
            let observations = input.observations().to_vec();
            let conversion_diagnostics = input.diagnostics().to_vec();
            let provenance = input.provenance().clone();
            let generation = CalculationGeneration(session.calculation_generation());
            match session.update_quantum_connectivity(observations, generation, provenance) {
                Ok(report) => quantum_connectivity_update_notice(&report, &conversion_diagnostics),
                Err(error) => tr_args(
                    "app-connectivity-quantum-connectivity-conversion-succeeded-but-domain-cache",
                    &crate::i18n_args!("error" => error.to_string()),
                ),
            }
        }
        Err(error) => quantum_connectivity_pending_notice(tr_args(
            "app-connectivity-matching-end-position-single-point-output-could-converted",
            &crate::i18n_args!("error" => error.to_string()),
        )),
    }
}

/// Recomputes explicitly approximate distance connectivity from the live
/// scene geometry and the session's active thresholds. The caller chooses the
/// exact boundary at which this runs; rendering and interaction still treat
/// only a generation/mode/threshold-current cache as current.
fn refresh_distance_connectivity_from_current_geometry(session: &mut SessionState) -> String {
    let provenance = match AnalysisProvenance::distance_thresholds(tr_args(
        "app-connectivity-cordero-et-al-covalent-radii-adapted-packaged",
        &crate::i18n_args!("value" => (DATA_VERSION.dataset_release).to_string(), "value-2" => (DATA_VERSION.upstream_compilation).to_string(), "value-3" => (DATA_VERSION.upstream_release).to_string(), "value-4" => (DATA_VERSION.schema_major).to_string(), "value-5" => (DATA_VERSION.schema_minor).to_string(), "value-6" => (DATA_VERSION.schema_patch).to_string()),
    )) {
        Ok(provenance) => provenance,
        Err(error) => {
            return tr_args(
                "app-connectivity-distance-connectivity-provenance-could-constructed",
                &crate::i18n_args!("error" => (error).to_string()),
            );
        }
    };
    let generation = CalculationGeneration(session.calculation_generation());
    match session.update_distance_connectivity(&ReferenceDataLookup, generation, provenance) {
        Ok(report) => {
            if report.missing_radii().is_empty() {
                tr("app-connectivity-distance-connectivity-approximate-geometric-fallback-authoritative-chemistry")
                    .to_owned()
            } else {
                let missing = report
                    .missing_radii()
                    .iter()
                    .map(|missing| {
                        tr_args(
                            "app-connectivity-missing-radius-z-count",
                            &crate::i18n_args!(
                                "atomic-number" => missing.atomic_number().to_string(),
                                "atom-count" => atom_count_text(missing.atom_ids().len()),
                            ),
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                tr_args(
                    "app-connectivity-distance-connectivity-approximate-pairs-involving-missing-covalent-radius",
                    &crate::i18n_args!("missing" => (missing).to_string()),
                )
            }
        }
        Err(error) => tr_args(
            "app-connectivity-distance-connectivity-analysis-could-updated",
            &crate::i18n_args!("error" => (error).to_string()),
        ),
    }
}

/// Whether the deterministic distance-mode cache must be recomputed before it
/// may be presented as current. Keeping this predicate separate from the
/// recompute is important: the post-mutation barrier runs every frame, but the
/// O(atom-count²) pair analysis runs only when mode, generation, structure
/// revision, or thresholds actually make the cache non-current.
fn distance_connectivity_refresh_needed(session: &SessionState) -> bool {
    session.bond_analysis_mode() == BondAnalysisMode::DistanceFallback
        && !connectivity_is_current(session)
}

/// Post-mutation distance-connectivity barrier for the ordered `Update` chain.
///
/// `maintain_connectivity` deliberately remains before `viewport_input` so
/// picking, focus cycling, context menus, and deletion planning use connectivity
/// for the state visible at the start of input processing. Viewport placement,
/// deletion, undo/redo, and simulation commits can then mutate authoritative
/// state later in the same chain. Distance connectivity is deterministic local
/// analysis of the live geometry and explicit thresholds, so refreshing it here
/// is honest and avoids a one-frame render gap. Quantum connectivity is not
/// refreshed or reinterpreted here: without exact fresh backend evidence it
/// remains fail-closed.
fn refresh_stale_distance_connectivity_before_render(
    mut session: ResMut<SessionResource>,
    mut shell: ResMut<ShellUiState>,
    mut focus: ResMut<FocusResource>,
) {
    if !distance_connectivity_refresh_needed(&session.0) {
        return;
    }

    shell.analysis_notice = Some(refresh_distance_connectivity_from_current_geometry(
        &mut session.0,
    ));
    if connectivity_is_current(&session.0) {
        let graph = graph_snapshot_from_session(&session.0);
        focus.0.reconcile(&graph);
    }
}

fn maintain_connectivity(
    mut session: ResMut<SessionResource>,
    mut shell: ResMut<ShellUiState>,
    mut focus: ResMut<FocusResource>,
    backend: Res<ActiveBackendResource>,
) {
    let mode = session.0.bond_analysis_mode();
    if mode == BondAnalysisMode::Quantum {
        if !connectivity_is_current(&session.0) {
            let manual_pending = backend.pending_manual_bond_reanalysis;
            let manual_terminal_text = shell
                .manual_bond_reanalysis_terminal_notice
                .as_ref()
                .filter(|notice| {
                    notice.generation == session.0.calculation_generation()
                        && notice.structure_revision == session.0.scene().structure_revision()
                })
                .map(|notice| notice.text.clone());
            if let Some(pending) = manual_pending {
                let phase = backend
                    .reanalysis_runtime()
                    .and_then(|runtime| runtime.active_phase())
                    .map(|phase| phase.to_string())
                    .unwrap_or_else(|| tr("app-manual-bond-completion-or-worker-wind-down"));
                shell.analysis_notice = Some(quantum_connectivity_pending_notice(tr_args(
                    "app-connectivity-manual-bond-formation-reanalysis-atoms-user-imposed-geometry-proof",
                    &crate::i18n_args!("value" => (pending.job_id).to_string(), "value-2" => (pending.first_atom_id).to_string(), "value-3" => (pending.second_atom_id).to_string(), "phase" => (phase).to_string()),
                )));
            } else if let Some(terminal_text) = manual_terminal_text {
                shell.analysis_notice = Some(terminal_text);
            } else if let Some(quantum_output) = backend.committed_quantum_output.as_ref() {
                shell.analysis_notice = Some(refresh_quantum_connectivity_from_committed_output(
                    &mut session.0,
                    quantum_output,
                ));
            } else if let Some(error) = backend.unavailable_error() {
                shell.analysis_notice = Some(quantum_connectivity_pending_notice(tr_args(
                    "app-connectivity-selected-backend-unavailable",
                    &crate::i18n_args!("value" => (backend.selected_kind.display_name()).to_string(), "error" => (error).to_string()),
                )));
            } else if backend.probe_in_progress() {
                shell.analysis_notice = Some(quantum_connectivity_pending_notice(tr(
                    "app-connectivity-selected-backend-startup-probe-still-running-availability",
                )));
            } else {
                shell.analysis_notice = Some(quantum_connectivity_pending_notice(tr(
                    "app-connectivity-successfully-committed-dynamics-step-has-produced-end-position",
                )));
            }
        }
        let graph = graph_snapshot_from_session(&session.0);
        focus.0.reconcile(&graph);
        return;
    }

    // Recomputation is needed exactly when the cache may not be presented as
    // current analysis for the active mode, generation and thresholds; this is
    // the same predicate the rendering, picking and focus paths consult.
    if connectivity_is_current(&session.0) {
        let graph = graph_snapshot_from_session(&session.0);
        focus.0.reconcile(&graph);
        return;
    }

    shell.analysis_notice = Some(refresh_distance_connectivity_from_current_geometry(
        &mut session.0,
    ));
    if connectivity_is_current(&session.0) {
        let graph = graph_snapshot_from_session(&session.0);
        focus.0.reconcile(&graph);
    }
}

fn focus_world_positions(session: &SessionState, focus: &Focus) -> Vec<Vec3> {
    let scene = session.scene();
    match focus {
        Focus::Empty => Vec::new(),
        Focus::Atom(atom) => domain_atom_id(*atom)
            .ok()
            .and_then(|id| scene.atom(id))
            .and_then(|atom| atom_world_position(atom.position()).ok())
            .into_iter()
            .collect(),
        Focus::Molecule { members, .. } => {
            if !connectivity_is_current(session) {
                return Vec::new();
            }
            members
                .iter()
                .filter_map(|atom| {
                    domain_atom_id(*atom)
                        .ok()
                        .and_then(|id| scene.atom(id))
                        .and_then(|atom| atom_world_position(atom.position()).ok())
                })
                .collect()
        }
        Focus::Bond(bond) => {
            if !connectivity_is_current(session) {
                return Vec::new();
            }
            let Some(bond) = domain_bond_id(*bond)
                .ok()
                .and_then(|id| scene.derived_connectivity().bond(id))
            else {
                return Vec::new();
            };
            [bond.endpoints().first(), bond.endpoints().second()]
                .into_iter()
                .filter_map(|endpoint| {
                    scene
                        .atom(endpoint)
                        .and_then(|atom| atom_world_position(atom.position()).ok())
                })
                .collect()
        }
    }
}

fn focus_world_center(session: &SessionState, focus: &Focus) -> Option<Vec3> {
    let scene = session.scene();
    match focus {
        Focus::Empty => None,
        Focus::Atom(atom) => scene
            .atom(domain_atom_id(*atom).ok()?)
            .and_then(|atom| atom_world_position(atom.position()).ok()),
        Focus::Molecule { anchor, .. } => {
            if !connectivity_is_current(session) {
                return None;
            }
            scene
                .atom(domain_atom_id(*anchor).ok()?)
                .and_then(|atom| atom_world_position(atom.position()).ok())
        }
        Focus::Bond(bond) => {
            if !connectivity_is_current(session) {
                return None;
            }
            let bond = scene
                .derived_connectivity()
                .bond(domain_bond_id(*bond).ok()?)?;
            let first = scene.atom(bond.endpoints().first())?;
            let second = scene.atom(bond.endpoints().second())?;
            let first = atom_world_position(first.position()).ok()?;
            let second = atom_world_position(second.position()).ok()?;
            Some((first + second) * 0.5)
        }
    }
}

fn focus_contains_atom(focus: &Focus, atom_id: u64) -> bool {
    match focus {
        Focus::Empty => false,
        Focus::Atom(atom) => atom.raw() == atom_id,
        Focus::Molecule { members, .. } => members.iter().any(|atom| atom.raw() == atom_id),
        Focus::Bond(_) => false,
    }
}

fn focus_contains_bond(focus: &Focus, bond_id: u64) -> bool {
    match focus {
        Focus::Bond(bond) => bond.raw() == bond_id,
        _ => false,
    }
}

/// Compact legend fact for one element represented in the authoritative scene.
/// The color is presentation reference data only; the symbol/text remains the
/// non-color identification cue.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ElementLegendEntry {
    atomic_number: u16,
    symbol: String,
    name: String,
    color: Option<[u8; 3]>,
    atom_count: usize,
}

fn scene_element_legend_entries(scene: &ChemicalScene) -> Vec<ElementLegendEntry> {
    let mut by_atomic_number: BTreeMap<u16, (usize, Option<&'static crate::data::Element>)> =
        BTreeMap::new();
    for atom in scene.atoms() {
        let z = atom.species().z();
        let entry = by_atomic_number.entry(z).or_insert_with(|| {
            (
                0,
                u8::try_from(z)
                    .ok()
                    .and_then(|atomic_number| element_by_number(atomic_number)),
            )
        });
        entry.0 += 1;
    }

    by_atomic_number
        .into_iter()
        .map(
            |(atomic_number, (atom_count, element))| ElementLegendEntry {
                atomic_number,
                symbol: element
                    .map(|element| element.symbol.to_owned())
                    .unwrap_or_else(|| {
                        tr_args(
                            "app-element-legend-z",
                            &crate::i18n_args!("atomic-number" => (atomic_number).to_string()),
                        )
                    }),
                name: element
                    .map(|element| element.name.to_owned())
                    .unwrap_or_else(|| {
                        tr("app-element-legend-outside-represented-periodic-table-data").to_owned()
                    }),
                color: element.map(|element| element.color.as_array()),
                atom_count,
            },
        )
        .collect()
}

/// Text used for a non-interactive viewport atom label. This intentionally
/// identifies only the configured nuclear element; it does not encode charge,
/// isotope mass, energy, backend support, or any calculated property.
fn atom_element_label_text(atom: &crate::domain::AtomRecord) -> String {
    let z = atom.species().z();
    u8::try_from(z)
        .ok()
        .and_then(element_by_number)
        .map(|element| element.symbol.to_owned())
        .unwrap_or_else(|| format!("Z{z}"))
}

/// Draws non-interactive element-symbol labels over the central viewport.
///
/// The labels are egui painter output rather than scene entities. They are
/// therefore not pickable, do not participate in the mesh rebuild signature,
/// and cannot mutate or occlude authoritative geometry. Projection only culls
/// objects outside the camera frustum; no atom-against-atom occlusion or label
/// overlap resolution is claimed.
fn draw_atom_element_labels(
    ctx: &egui::Context,
    camera: &Camera,
    camera_transform: &Transform,
    session: &SessionState,
    central_rect: egui::Rect,
) {
    let Some(window_scale_factor) = camera.target_scaling_factor() else {
        return;
    };
    let pixels_per_point = ctx.pixels_per_point();
    if !pixels_per_point.is_finite() || pixels_per_point <= 0.0 {
        return;
    }
    let global_transform = GlobalTransform::from(*camera_transform);
    // Keep labels behind movable/help windows and context menus. The central
    // panel itself has no egui frame or content that would occlude them, and
    // the clip rectangle keeps them out of the side panels.
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::new("atom_element_symbol_labels"),
    ));
    let painter = painter.with_clip_rect(central_rect);
    let font = egui::FontId::proportional(12.0);

    for atom in session.scene().atoms() {
        let Ok(world_position) = atom_world_position(atom.position()) else {
            continue;
        };
        let Ok(screen_logical) = camera.world_to_viewport(&global_transform, world_position) else {
            continue;
        };
        let screen_egui_points =
            cursor_position_in_egui_points(screen_logical, window_scale_factor, pixels_per_point);
        let position =
            egui::pos2(screen_egui_points.x, screen_egui_points.y) + egui::vec2(9.0, -9.0);
        if !central_rect.expand(16.0).contains(position) {
            continue;
        }
        let text = atom_element_label_text(atom);
        // A black offset halo plus a light center gives the text a chance to
        // remain legible over both light and dark element colors without using
        // element color as the carrier of meaning.
        for offset in [
            egui::vec2(-1.0, 0.0),
            egui::vec2(1.0, 0.0),
            egui::vec2(0.0, -1.0),
            egui::vec2(0.0, 1.0),
        ] {
            painter.text(
                position + offset,
                egui::Align2::CENTER_CENTER,
                text.clone(),
                font.clone(),
                egui::Color32::BLACK,
            );
        }
        painter.text(
            position,
            egui::Align2::CENTER_CENTER,
            text,
            font.clone(),
            egui::Color32::WHITE,
        );
    }
}

/// One bond-order label selected for overlay drawing: the exact world-space
/// midpoint of the bond's endpoint atoms and the quantum order to format
/// there. This is a presentation snapshot only — it carries no chemical
/// meaning beyond the approximate backend-reported analysis value.
#[derive(Debug, Clone, Copy, PartialEq)]
struct BondOrderLabelCandidate {
    midpoint_world: Vec3,
    order: BondOrder,
}

/// Selects the bond-order labels that may honestly be drawn for the current
/// session, failing closed to no labels whenever the evidence is not exactly
/// current quantum-mode domain connectivity.
///
/// The gates are deliberately redundant defense-in-depth:
///
/// - the active analysis mode must be quantum, so distance-fallback analysis
///   is never labeled (distance bonds carry no order at all);
/// - the shell's thresholds-aware currentness predicate must hold, so stale,
///   generation mismatched, mode mismatched or threshold mismatched
///   connectivity is never labeled — with the active-mode check this also
///   pins the cache itself to quantum-mode provenance;
/// - each individual bond must still carry `Some` order, even though domain
///   validation already requires that of quantum-mode records;
/// - both endpoint atoms must exist and convert to finite world positions,
///   exactly as for cylinder rendering.
///
/// The session's display-only connectivity cache is never consulted: it is
/// retained approximate geometry for display while fresh analysis is pending,
/// not current analysis, so it must not acquire numeric order labels. Nothing
/// here reads meshes, entities or the render signature; the labels are pure
/// overlay output computed fresh every frame.
fn bond_order_label_candidates(session: &SessionState) -> Vec<BondOrderLabelCandidate> {
    if session.bond_analysis_mode() != BondAnalysisMode::Quantum
        || !connectivity_is_current(session)
    {
        return Vec::new();
    }
    let scene = session.scene();
    scene
        .derived_connectivity()
        .bonds()
        .filter_map(|bond| {
            let order = bond.order()?;
            let (first_world, second_world) =
                bond_endpoint_world_positions(scene, bond.endpoints()).ok()?;
            // The same midpoint expression the cylinder transform uses, so the
            // label anchors exactly where the rendered cylinder is centered.
            let midpoint_world = first_world * 0.5 + second_world * 0.5;
            if !midpoint_world.is_finite() {
                return None;
            }
            Some(BondOrderLabelCandidate {
                midpoint_world,
                order,
            })
        })
        .collect()
}

/// Draws non-interactive numeric bond-order labels over the central viewport.
///
/// Like the element-symbol labels, these are egui painter output rather than
/// scene entities: they are not pickable, do not participate in the mesh
/// rebuild signature, and cannot mutate or occlude authoritative geometry.
/// Each label is centered on the projected bond midpoint in a fixed screen
/// size that does not scale with zoom, using the same camera/viewport
/// conversion, clip rectangle and black-halo/white-core treatment as the
/// element labels. The text is the exact six-decimal backend-reported order
/// shared with the bond inspector. Projection only culls objects outside the
/// camera frustum; no occlusion or label overlap resolution is claimed.
fn draw_bond_order_labels(
    ctx: &egui::Context,
    camera: &Camera,
    camera_transform: &Transform,
    session: &SessionState,
    central_rect: egui::Rect,
) {
    let Some(window_scale_factor) = camera.target_scaling_factor() else {
        return;
    };
    let pixels_per_point = ctx.pixels_per_point();
    if !pixels_per_point.is_finite() || pixels_per_point <= 0.0 {
        return;
    }
    let global_transform = GlobalTransform::from(*camera_transform);
    // Same layering choice as the element labels: behind movable/help windows
    // and context menus, clipped out of the side panels.
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::new("bond_order_numeric_labels"),
    ));
    let painter = painter.with_clip_rect(central_rect);
    let font = egui::FontId::proportional(12.0);

    for candidate in bond_order_label_candidates(session) {
        let Ok(screen_logical) =
            camera.world_to_viewport(&global_transform, candidate.midpoint_world)
        else {
            continue;
        };
        let screen_egui_points =
            cursor_position_in_egui_points(screen_logical, window_scale_factor, pixels_per_point);
        let position = egui::pos2(screen_egui_points.x, screen_egui_points.y);
        if !central_rect.expand(16.0).contains(position) {
            continue;
        }
        let text = crate::presentation::ui_common::format_bond_order_value(candidate.order);
        // Same halo treatment as the element labels: black offset copies plus
        // a light center keep the digits legible over both the bond cylinders
        // and the viewport background without using color as the carrier of
        // meaning.
        for offset in [
            egui::vec2(-1.0, 0.0),
            egui::vec2(1.0, 0.0),
            egui::vec2(0.0, -1.0),
            egui::vec2(0.0, 1.0),
        ] {
            painter.text(
                position + offset,
                egui::Align2::CENTER_CENTER,
                text.clone(),
                font.clone(),
                egui::Color32::BLACK,
            );
        }
        painter.text(
            position,
            egui::Align2::CENTER_CENTER,
            text,
            font.clone(),
            egui::Color32::WHITE,
        );
    }
}

const ORBIT_CENTER_AXIS_LENGTH_PER_DISTANCE: f32 = 0.25;
const ORBIT_CENTER_AXIS_MIN_LENGTH_WORLD: f32 = 0.5;
const ORBIT_CENTER_AXIS_MAX_LENGTH_WORLD: f32 = 8.0;
const ORBIT_CENTER_MARKER_RADIUS_PER_AXIS_LENGTH: f32 = 0.035;
const ORBIT_CENTER_MARKER_MIN_RADIUS_WORLD: f32 = 0.03;
const ORBIT_CENTER_MARKER_MAX_RADIUS_WORLD: f32 = 0.2;
const ORBIT_CENTER_LABEL_HEIGHT_PER_AXIS_LENGTH: f32 = 0.11;
const ORBIT_CENTER_LABEL_MIN_HEIGHT_WORLD: f32 = 0.1;
const ORBIT_CENTER_LABEL_MAX_HEIGHT_WORLD: f32 = 0.5;

const X_LABEL_STROKES: &[(f32, f32, f32, f32)] =
    &[(-0.32, -0.5, 0.32, 0.5), (-0.32, 0.5, 0.32, -0.5)];
const Y_LABEL_STROKES: &[(f32, f32, f32, f32)] = &[
    (-0.32, 0.5, 0.0, 0.08),
    (0.32, 0.5, 0.0, 0.08),
    (0.0, 0.08, 0.0, -0.5),
];
const Z_LABEL_STROKES: &[(f32, f32, f32, f32)] = &[
    (-0.32, 0.5, 0.32, 0.5),
    (0.32, 0.5, -0.32, -0.5),
    (-0.32, -0.5, 0.32, -0.5),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrbitCenterAxis {
    X,
    Y,
    Z,
}

impl OrbitCenterAxis {
    const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    fn direction(self) -> Vec3 {
        match self {
            Self::X => Vec3::X,
            Self::Y => Vec3::Y,
            Self::Z => Vec3::Z,
        }
    }

    fn color(self) -> Color {
        match self {
            Self::X => Color::srgb_u8(230, 70, 70),
            Self::Y => Color::srgb_u8(80, 220, 80),
            Self::Z => Color::srgb_u8(80, 140, 255),
        }
    }

    fn label_strokes(self) -> &'static [(f32, f32, f32, f32)] {
        match self {
            Self::X => X_LABEL_STROKES,
            Self::Y => Y_LABEL_STROKES,
            Self::Z => Z_LABEL_STROKES,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct OrbitCenterIndicatorLayout {
    center: Vec3,
    axis_length_world: f32,
    center_marker_radius_world: f32,
    label_height_world: f32,
}

fn orbit_center_indicator_layout(center: Vec3, camera_distance: f32) -> OrbitCenterIndicatorLayout {
    let axis_length_world = (camera_distance * ORBIT_CENTER_AXIS_LENGTH_PER_DISTANCE).clamp(
        ORBIT_CENTER_AXIS_MIN_LENGTH_WORLD,
        ORBIT_CENTER_AXIS_MAX_LENGTH_WORLD,
    );
    OrbitCenterIndicatorLayout {
        center,
        axis_length_world,
        center_marker_radius_world: (axis_length_world
            * ORBIT_CENTER_MARKER_RADIUS_PER_AXIS_LENGTH)
            .clamp(
                ORBIT_CENTER_MARKER_MIN_RADIUS_WORLD,
                ORBIT_CENTER_MARKER_MAX_RADIUS_WORLD,
            ),
        label_height_world: (axis_length_world * ORBIT_CENTER_LABEL_HEIGHT_PER_AXIS_LENGTH).clamp(
            ORBIT_CENTER_LABEL_MIN_HEIGHT_WORLD,
            ORBIT_CENTER_LABEL_MAX_HEIGHT_WORLD,
        ),
    }
}

fn camera_plane_basis(rotation: Quat) -> (Vec3, Vec3) {
    let right = (rotation * Vec3::X).try_normalize().unwrap_or(Vec3::X);
    let up = (rotation * Vec3::Y).try_normalize().unwrap_or(Vec3::Y);
    (right, up)
}

fn orbit_axis_label_anchor(
    axis: OrbitCenterAxis,
    axis_end: Vec3,
    camera_up: Vec3,
    label_height_world: f32,
) -> Vec3 {
    axis_end
        + axis.direction() * (label_height_world * 0.45)
        + camera_up * (label_height_world * 0.45)
}

fn orbit_axis_label_segments(
    axis: OrbitCenterAxis,
    label_center: Vec3,
    camera_right: Vec3,
    camera_up: Vec3,
    label_height_world: f32,
) -> Vec<(Vec3, Vec3)> {
    axis.label_strokes()
        .iter()
        .map(|&(start_x, start_y, end_x, end_y)| {
            let start = label_center
                + camera_right * (start_x * label_height_world)
                + camera_up * (start_y * label_height_world);
            let end = label_center
                + camera_right * (end_x * label_height_world)
                + camera_up * (end_y * label_height_world);
            (start, end)
        })
        .collect()
}

/// Draws the transient orbit-target marker and world axes while camera navigation is active.
///
/// These are ordinary 3D gizmo line segments in camera/world space, not egui overlay output.
/// The dedicated [`OrbitCenterGizmoGroup`] configuration pins `depth_bias` to zero, so the
/// lines keep their real world-space depth: opaque scene geometry in front of them occludes
/// them through the normal depth test. The vector-stroke X/Y/Z labels use the same gizmo path
/// so they follow the same occlusion rule. This helper remains presentational only: it writes
/// no entities or domain state, is never pickable, and is never persisted.
fn draw_orbit_center_indicator_gizmos(
    mut gizmos: Gizmos<OrbitCenterGizmoGroup>,
    rig: Res<CameraRigResource>,
    pan_indicator: Res<CameraPanIndicator>,
    camera: Single<&Transform, With<MainCamera>>,
) {
    if !pan_indicator.active {
        return;
    }

    let layout = orbit_center_indicator_layout(rig.0.target(), rig.0.distance());
    let (camera_right, camera_up) = camera_plane_basis(camera.rotation);
    let center_color = Color::srgb_u8(135, 206, 250);

    gizmos
        .circle(
            Isometry3d::new(layout.center, camera.rotation),
            layout.center_marker_radius_world,
            center_color,
        )
        .resolution(24);
    let cross_radius = layout.center_marker_radius_world * 1.55;
    gizmos.line(
        layout.center - camera_right * cross_radius,
        layout.center + camera_right * cross_radius,
        center_color,
    );
    gizmos.line(
        layout.center - camera_up * cross_radius,
        layout.center + camera_up * cross_radius,
        center_color,
    );

    for axis in OrbitCenterAxis::ALL {
        let direction = axis.direction();
        let axis_end = layout.center + direction * layout.axis_length_world;
        let color = axis.color();
        gizmos.arrow(layout.center, axis_end, color);

        let label_center =
            orbit_axis_label_anchor(axis, axis_end, camera_up, layout.label_height_world);
        for (start, end) in orbit_axis_label_segments(
            axis,
            label_center,
            camera_right,
            camera_up,
            layout.label_height_world,
        ) {
            gizmos.line(start, end, color);
        }
    }
}

/// Draws the keyboard-aim crosshair and persistent placement-validity text
/// over the central viewport.
///
/// The crosshair is the visible aim marker for explicit keyboard placement. It
/// is drawn at the exact crosshair position whenever aim is active — even when
/// the ghost is hidden because the aim is over UI or the ray cannot intersect —
/// because hiding the only position indicator would strand keyboard users.
/// Like the element labels, the painter output is non-interactive, clipped to
/// the central viewport, and stays behind movable windows and menus; since a
/// drop/confirm over those layers is rejected by the same geometric capture
/// test, occluded crosshair state honestly matches the drop rules.
///
/// The overlap message is persistent state text drawn while the candidate
/// sphere touches or overlaps an existing atom. It is deliberately not a
/// color-only cue and deliberately not a repeated notice: it appears and
/// disappears with the invalid state itself, and confirmation still
/// revalidates at the commit boundary regardless of what the preview showed.
fn draw_placement_aim_overlay(
    ctx: &egui::Context,
    camera: &Camera,
    camera_transform: &Transform,
    central_rect: egui::Rect,
    keyboard_aim: &KeyboardAim,
    ghost: &PlacementGhostResource,
) {
    let pixels_per_point = ctx.pixels_per_point();
    if !pixels_per_point.is_finite() || pixels_per_point <= 0.0 {
        return;
    }
    let painter = ctx
        .layer_painter(egui::LayerId::new(
            egui::Order::Background,
            egui::Id::new("placement_aim_overlay"),
        ))
        .with_clip_rect(central_rect);

    let mut text_anchor = None;
    if keyboard_aim.is_active()
        && let Some(position) = keyboard_aim.position()
    {
        // Aim positions are physical pixels; egui painter coordinates are
        // points. The conversion divides by the same pixels-per-point that the
        // bounds conversion multiplied by.
        let crosshair = egui::pos2(position.x / pixels_per_point, position.y / pixels_per_point);
        if central_rect.contains(crosshair) {
            let halo = egui::Stroke::new(3.0_f32, egui::Color32::BLACK);
            let core = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);
            for stroke in [halo, core] {
                painter.line_segment(
                    [
                        egui::pos2(central_rect.left(), crosshair.y),
                        egui::pos2(central_rect.right(), crosshair.y),
                    ],
                    stroke,
                );
                painter.line_segment(
                    [
                        egui::pos2(crosshair.x, central_rect.top()),
                        egui::pos2(crosshair.x, central_rect.bottom()),
                    ],
                    stroke,
                );
                painter.circle_stroke(crosshair, 7.0, stroke);
            }
            text_anchor = Some(crosshair + egui::vec2(12.0, 12.0));
        }
    }

    if ghost.overlap_invalid
        && let Some(point) = ghost.point
    {
        if text_anchor.is_none() {
            // Pointer drags have no crosshair; anchor the message at the
            // projected ghost position when that projection succeeds.
            let global_transform = GlobalTransform::from(*camera_transform);
            if let Some(window_scale_factor) = camera.target_scaling_factor()
                && let Ok(screen_logical) = camera.world_to_viewport(&global_transform, point)
            {
                let screen_egui_points = cursor_position_in_egui_points(
                    screen_logical,
                    window_scale_factor,
                    pixels_per_point,
                );
                text_anchor = Some(
                    egui::pos2(screen_egui_points.x, screen_egui_points.y) + egui::vec2(12.0, 12.0),
                );
            }
        }
        let anchor =
            text_anchor.unwrap_or_else(|| central_rect.center_top() + egui::vec2(0.0, 24.0));
        let text = tr("app-placement-overlay-overlaps-existing-atom-placement-here-will-rejected");
        let font = egui::FontId::proportional(13.0);
        for offset in [
            egui::vec2(-1.0, 0.0),
            egui::vec2(1.0, 0.0),
            egui::vec2(0.0, -1.0),
            egui::vec2(0.0, 1.0),
        ] {
            painter.text(
                anchor + offset,
                egui::Align2::LEFT_TOP,
                text.clone(),
                font.clone(),
                egui::Color32::BLACK,
            );
        }
        painter.text(
            anchor,
            egui::Align2::LEFT_TOP,
            text,
            font,
            egui::Color32::WHITE,
        );
    }
}

/// Fully visible non-color text for one element legend entry. Tooltips repeat
/// caveats, but the symbol/name/atomic number/count themselves must not be
/// available only through a pointer-dependent tooltip.
fn element_legend_entry_text(entry: &ElementLegendEntry) -> String {
    format!(
        "{} {} (Z = {}): {}",
        entry.symbol,
        entry.name,
        entry.atomic_number,
        atom_count_text(entry.atom_count)
    )
}

fn show_element_legend(ui: &mut egui::Ui, scene: &ChemicalScene) {
    let entries = scene_element_legend_entries(scene);
    ui.label(tr("app-element-legend-element-legend"))
        .on_hover_text(tr(
            "app-element-legend-elements-currently-present-authoritative-scene-state-symbols",
        ));
    if entries.is_empty() {
        ui.small(tr("app-element-legend-atoms"));
        return;
    }
    for entry in entries {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if let Some([red, green, blue]) = entry.color {
                let (rect, response) = ui.allocate_exact_size(
                    egui::vec2(11.0, 11.0),
                    egui::Sense::hover(),
                );
                ui.painter().rect_filled(
                    rect,
                    2.0,
                    egui::Color32::from_rgb(red, green, blue),
                );
                ui.painter().rect_stroke(
                    rect,
                    2.0,
                    egui::Stroke::new(0.75_f32, egui::Color32::WHITE),
                    egui::StrokeKind::Inside,
                );
                response.on_hover_text(tr_args("app-element-legend-z-atom-swatch-sourced-display-color-text", &crate::i18n_args!("value" => (entry.name).to_string(), "value-2" => (entry.symbol).to_string(), "value-3" => (entry.atomic_number).to_string(), "value-4" => (entry.atom_count).to_string())));
            }
            ui.small(element_legend_entry_text(&entry))
                .on_hover_text(tr_args("app-element-legend-z-authoritative-scene-state-legend-does-encode", &crate::i18n_args!("value" => (entry.name).to_string(), "value-2" => (entry.symbol).to_string(), "value-3" => (entry.atomic_number).to_string(), "value-4" => (atom_count_text(entry.atom_count)).to_string())));
        });
    }
}

fn sync_scene_rendering(
    mut commands: Commands,
    state_params: SceneRenderingStateParams,
    render_assets: Option<Res<SceneRenderAssets>>,
    mut render_state: ResMut<SceneRenderState>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut material_caches: Local<SceneMaterialCaches>,
    visual_entities: Query<Entity, VisualEntityFilter>,
) {
    let SceneRenderingStateParams {
        session,
        mut shell,
        focus,
        hover,
        placement_ghost,
        placement_machine,
    } = state_params;
    let Some(render_assets) = render_assets else {
        return;
    };

    let scene = session.0.scene();
    let connectivity = scene.derived_connectivity();
    let connectivity_current = connectivity_is_current(&session.0);
    let display_cache = renderable_display_connectivity_cache(&session.0);
    let signature = RenderSignature {
        structure_revision: scene.structure_revision(),
        atom_positions: atom_position_signature(scene),
        connectivity_generation: connectivity
            .last_generation()
            .map(|generation| generation.0),
        connectivity_len: connectivity.len(),
        connectivity_bond_orders: connectivity
            .bonds()
            .map(|bond| {
                (
                    bond.id().get(),
                    bond.order().map(|order| order.value().to_bits()),
                )
            })
            .collect(),
        connectivity_mode: connectivity.last_mode(),
        active_analysis_mode: session.0.bond_analysis_mode(),
        connectivity_current,
        display_cache_current: display_cache.is_some(),
        display_cache_generation: display_cache.map(|cache| cache.generation()),
        display_cache_len: display_cache.map_or(0, |cache| cache.len()),
        display_cache_endpoints: display_cache.map_or_else(Vec::new, |cache| {
            cache
                .bonds()
                .iter()
                .map(|bond| {
                    (
                        bond.endpoints().first().get(),
                        bond.endpoints().second().get(),
                    )
                })
                .collect()
        }),
        show_bonds: shell.show_bonds,
        color_bonds: shell.color_bonds,
        focus: focus.0.focus().clone(),
        hidden_bond_hover: hover.hidden_bond,
        placement_ghost: placement_ghost.point,
        placement_ghost_radius_world: placement_ghost.radius_world,
        placement_ghost_overlap_invalid: placement_ghost.overlap_invalid,
        placement_plane: placement_machine.0.active_plane(),
    };
    if render_state.signature.as_ref() == Some(&signature) {
        return;
    }
    render_state.signature = Some(signature.clone());

    // Objects that cannot be rendered are never swallowed silently: every skip
    // records an exact reason here, is logged once per re-render, and is
    // aggregated into `shell.render_notice` so the bottom bar can show that
    // missing geometry is not evidence of absent atoms or absent bonding.
    let mut skipped_render_diagnostics = Vec::<String>::new();

    for entity in &visual_entities {
        commands.entity(entity).despawn();
    }

    let radius_policy = AtomDisplayRadiusPolicy::default();

    if let Some(plane) = placement_machine.0.active_plane() {
        commands.spawn((
            Mesh3d(render_assets.bond_mesh.clone()),
            MeshMaterial3d(render_assets.placement_plane_material.clone()),
            Transform {
                translation: plane.point,
                rotation: Quat::from_rotation_arc(Vec3::Y, plane.normal),
                scale: Vec3::new(0.75, 0.015, 0.75),
            },
            PlacementGhostVisual,
        ));
    }

    if let Some(point) = placement_ghost.point {
        // The ghost sphere uses the candidate element's display radius — the
        // exact sphere the placement overlap rule tests — rather than a
        // shrunken generic marker, so the preview spatially shows what must
        // not overlap. Overlap-invalid state is communicated by the persistent
        // egui text cue drawn in the shell overlay rather than by color.
        commands.spawn((
            Mesh3d(render_assets.atom_mesh.clone()),
            MeshMaterial3d(render_assets.placement_ghost_material.clone()),
            Transform {
                translation: point,
                scale: Vec3::splat(placement_ghost.radius_world),
                ..default()
            },
            PlacementGhostVisual,
        ));
    }

    for atom in scene.atoms() {
        let Ok(world_position) = atom_world_position(atom.position()) else {
            skipped_render_diagnostics.push(tr_args(
                "app-render-atom-position-outside-representable-viewport-range-atom",
                &crate::i18n_args!("value" => (atom.id()).to_string()),
            ));
            continue;
        };
        let z = atom.species().z();
        let radius = match radius_policy.radius_for_atomic_number(z) {
            Ok(radius) => radius.radius_world,
            Err(error) => {
                skipped_render_diagnostics.push(tr_args("app-render-atom-display-radius-unavailable-atom-rendered", &crate::i18n_args!("value" => (atom.id()).to_string(), "error" => (error).to_string())));
                continue;
            }
        };
        let material = material_caches.atom.entry(z).or_insert_with(|| {
            let color = u8::try_from(z)
                .ok()
                .and_then(element_by_number)
                .map(|element| {
                    Color::srgb_u8(element.color.red, element.color.green, element.color.blue)
                })
                .unwrap_or(Color::srgb(0.55, 0.55, 0.58));
            materials.add(StandardMaterial {
                base_color: color,
                perceptual_roughness: 0.55,
                metallic: 0.0,
                ..default()
            })
        });

        commands.spawn((
            Mesh3d(render_assets.atom_mesh.clone()),
            MeshMaterial3d(material.clone()),
            Transform {
                translation: world_position,
                scale: Vec3::splat(radius),
                ..default()
            },
            AtomVisual,
        ));

        if focus_contains_atom(focus.0.focus(), atom.id().get())
            && let Ok(outline_radius) = selected_atom_outline_radius(radius)
        {
            commands.spawn((
                Mesh3d(render_assets.atom_mesh.clone()),
                MeshMaterial3d(render_assets.atom_outline_material.clone()),
                Transform {
                    translation: world_position,
                    scale: Vec3::splat(outline_radius),
                    ..default()
                },
                SelectionCue,
            ));
        }
    }

    if shell.show_bonds && connectivity_is_current(&session.0) {
        for bond in connectivity.bonds() {
            let (first_world, second_world) = match bond_endpoint_world_positions(
                scene,
                bond.endpoints(),
            ) {
                Ok(endpoints) => endpoints,
                Err(error) => {
                    skipped_render_diagnostics.push(tr_args("app-render-derived-bond-rendered", &crate::i18n_args!("value" => (bond.id()).to_string(), "error" => (error).to_string())));
                    continue;
                }
            };
            let radius = crate::presentation::geometry::DEFAULT_BOND_DISPLAY_RADIUS_WORLD;
            let cylinder = match bond_cylinder_transform(first_world, second_world, radius) {
                Ok(cylinder) => cylinder,
                Err(error) => {
                    skipped_render_diagnostics.push(tr_args("app-render-derived-bond-rendered-cylinder-geometry-representable", &crate::i18n_args!("value" => (bond.id()).to_string(), "error" => (error).to_string())));
                    continue;
                }
            };
            let bond_material = bond_order_material(
                &mut materials,
                &mut material_caches.bond_order,
                &render_assets.bond_material,
                bond.order(),
                shell.color_bonds,
            );
            commands.spawn((
                Mesh3d(render_assets.bond_mesh.clone()),
                MeshMaterial3d(bond_material),
                Transform {
                    translation: cylinder.midpoint,
                    rotation: cylinder.rotation,
                    scale: cylinder.scale,
                },
                BondVisual,
            ));

            if focus_contains_bond(focus.0.focus(), bond.id().get())
                && let Ok(outline_radius) = selected_bond_outline_radius(radius)
                && let Ok(outline) =
                    bond_cylinder_transform(first_world, second_world, outline_radius)
            {
                commands.spawn((
                    Mesh3d(render_assets.bond_mesh.clone()),
                    MeshMaterial3d(render_assets.bond_outline_material.clone()),
                    Transform {
                        translation: outline.midpoint,
                        rotation: outline.rotation,
                        scale: outline.scale,
                    },
                    SelectionCue,
                ));
            }
        }
    }

    if shell.show_bonds
        && !connectivity_current
        && let Some(cache) = display_cache
    {
        for cached_bond in cache.bonds() {
            let (first_world, second_world) = match bond_endpoint_world_positions(
                scene,
                cached_bond.endpoints(),
            ) {
                Ok(endpoints) => endpoints,
                Err(error) => {
                    skipped_render_diagnostics.push(tr_args("app-render-cached-display-bond-rendered", &crate::i18n_args!("value" => (cached_bond.endpoints().first().get()).to_string(), "value-2" => (cached_bond.endpoints().second().get()).to_string(), "error" => (error).to_string())));
                    continue;
                }
            };
            let radius = crate::presentation::geometry::DEFAULT_BOND_DISPLAY_RADIUS_WORLD * 0.55;
            let cylinder = match bond_cylinder_transform(first_world, second_world, radius) {
                Ok(cylinder) => cylinder,
                Err(error) => {
                    skipped_render_diagnostics.push(tr_args("app-render-cached-display-bond-rendered-cylinder-geometry-representable", &crate::i18n_args!("value" => (cached_bond.endpoints().first().get()).to_string(), "value-2" => (cached_bond.endpoints().second().get()).to_string(), "error" => (error).to_string())));
                    continue;
                }
            };
            commands.spawn((
                Mesh3d(render_assets.bond_mesh.clone()),
                MeshMaterial3d(render_assets.cached_bond_material.clone()),
                Transform {
                    translation: cylinder.midpoint,
                    rotation: cylinder.rotation,
                    scale: cylinder.scale,
                },
                BondVisual,
            ));
        }
    }

    if !shell.show_bonds
        && connectivity_is_current(&session.0)
        && let Focus::Bond(selected_bond) = focus.0.focus()
        && let Some(bond) = domain_bond_id(*selected_bond)
            .ok()
            .and_then(|id| connectivity.bond(id))
    {
        match bond_endpoint_world_positions(scene, bond.endpoints()) {
            Ok((first_world, second_world)) => {
                match bond_cylinder_transform(
                    first_world,
                    second_world,
                    HIDDEN_BOND_HIT_RADIUS_WORLD,
                ) {
                    Ok(cue) => {
                        commands.spawn((
                            Mesh3d(render_assets.bond_mesh.clone()),
                            MeshMaterial3d(render_assets.bond_outline_material.clone()),
                            Transform {
                                translation: cue.midpoint,
                                rotation: cue.rotation,
                                scale: cue.scale,
                            },
                            SelectionCue,
                        ));
                    }
                    Err(error) => skipped_render_diagnostics.push(tr_args("app-render-selection-cue-hidden-derived-bond-rendered-cylinder", &crate::i18n_args!("value" => (bond.id()).to_string(), "error" => (error).to_string()))),
                }
            }
            Err(error) => skipped_render_diagnostics.push(tr_args("app-render-selection-cue-hidden-derived-bond-rendered", &crate::i18n_args!("value" => (bond.id()).to_string(), "error" => (error).to_string()))),
        }
    }

    if connectivity_is_current(&session.0)
        && let Some(hovered_bond) = hover.hidden_bond
        && let Some(bond) = domain_bond_id(hovered_bond)
            .ok()
            .and_then(|id| connectivity.bond(id))
    {
        match bond_endpoint_world_positions(scene, bond.endpoints()) {
            Ok((first_world, second_world)) => {
                match bond_cylinder_transform(
                    first_world,
                    second_world,
                    HIDDEN_BOND_HIT_RADIUS_WORLD,
                ) {
                    Ok(cue) => {
                        commands.spawn((
                            Mesh3d(render_assets.bond_mesh.clone()),
                            MeshMaterial3d(
                                render_assets.hidden_bond_hover_material.clone(),
                            ),
                            Transform {
                                translation: cue.midpoint,
                                rotation: cue.rotation,
                                scale: cue.scale,
                            },
                            SelectionCue,
                        ));
                    }
                    Err(error) => skipped_render_diagnostics.push(tr_args("app-render-hover-cue-hidden-derived-bond-rendered-cylinder", &crate::i18n_args!("value" => (bond.id()).to_string(), "error" => (error).to_string()))),
                }
            }
            Err(error) => skipped_render_diagnostics.push(tr_args("app-render-hover-cue-hidden-derived-bond-rendered", &crate::i18n_args!("value" => (bond.id()).to_string(), "error" => (error).to_string()))),
        }
    }

    match render_skip_notice(&skipped_render_diagnostics) {
        None => {
            if shell.render_notice.is_some() {
                shell.render_notice = None;
            }
        }
        Some(notice) => {
            for diagnostic in &skipped_render_diagnostics {
                warn!("{diagnostic}");
            }
            if shell.render_notice.as_deref() != Some(notice.as_str()) {
                shell.render_notice = Some(notice);
            }
        }
    }
}

fn backend_support_text(support: BackendSupport) -> String {
    match support {
        BackendSupport::NotEvaluated { reason } => tr_args(
            "app-backend-support-backend-support-evaluated",
            &crate::i18n_args!("reason" => (reason).to_string()),
        ),
        BackendSupport::Supported { backend } => tr_args(
            "app-backend-support-backend-support-supported",
            &crate::i18n_args!("backend" => (backend).to_string()),
        ),
        BackendSupport::Unsupported { backend, reason } => tr_args(
            "app-backend-support-backend-support-unsupported",
            &crate::i18n_args!("backend" => (backend).to_string(), "reason" => (reason).to_string()),
        ),
    }
}

fn pinned_method_name_for_backend(kind: BackendKind) -> &'static str {
    match kind {
        BackendKind::Pyscf => PYSCF_METHOD_NAME,
        BackendKind::Xtb => XTB_METHOD_NAME,
        BackendKind::Tblite => TBLITE_METHOD_NAME,
    }
}

fn backend_choice_color(kind: BackendKind) -> Option<egui::Color32> {
    (kind == BackendKind::Tblite).then_some(egui::Color32::YELLOW)
}

fn backend_choice_label(kind: BackendKind) -> egui::RichText {
    if kind == BackendKind::Tblite {
        egui::RichText::new(tr_args(
            "app-scene-preferences-backend-choice-tblite-feature-differences",
            &crate::i18n_args!("name" => (kind.display_name()).to_string()),
        ))
        .color(backend_choice_color(kind).expect("tblite has a supplementary color"))
    } else {
        egui::RichText::new(kind.display_name())
    }
}

fn backend_element_contract_text(kind: BackendKind, atomic_number: u8) -> String {
    let backend = kind.display_name();
    let method = pinned_method_name_for_backend(kind);
    match element_backend_verdict(kind, u16::from(atomic_number)) {
        ElementBackendVerdict::Excluded { reason } => tr_args(
            "app-backend-contract-static-input-exclusion-definite-adapter-input-rejection-calculation",
            &crate::i18n_args!("backend" => (backend).to_string(), "method" => (method).to_string(), "reason" => (reason).to_string()),
        ),
        ElementBackendVerdict::NoKnownExclusion => tr_args(
            "app-backend-contract-static-input-exclusions-none-known-z-support",
            &crate::i18n_args!("backend" => (backend).to_string(), "method" => (method).to_string(), "atomic-number" => (atomic_number).to_string()),
        ),
    }
}

fn active_and_pending_backend_element_text(
    active: BackendKind,
    pending: BackendKind,
    atomic_number: u8,
) -> String {
    let active_text = backend_element_contract_text(active, atomic_number);
    if pending == active {
        tr_args(
            "app-backend-contract-active-process-backend",
            &crate::i18n_args!("active-text" => (active_text).to_string()),
        )
    } else {
        tr_args(
            "app-backend-contract-active-process-backend-pending-restart-preference-pending",
            &crate::i18n_args!("value" => (active_text).to_string(), "value-2" => (backend_element_contract_text(pending, atomic_number)).to_string()),
        )
    }
}

fn element_hover_text(
    element: &'static crate::data::Element,
    active_backend: BackendKind,
    pending_backend: BackendKind,
) -> String {
    let quick = match element.quick_add {
        QuickAddAvailability::Available {
            default_mass_number,
        } => tr_args(
            "app-element-hover-quick-add-default-mass-number-most-abundant",
            &crate::i18n_args!("default-mass-number" => (default_mass_number).to_string()),
        ),
        QuickAddAvailability::Unavailable { reason } => tr_args(
            "app-element-hover-quick-add-unavailable",
            &crate::i18n_args!("reason" => (reason).to_string()),
        ),
    };
    tr_args(
        "app-element-hover-z-reference-data-availability-never-implies-backend-support",
        &crate::i18n_args!("value" => (element.name).to_string(), "value-2" => (element.symbol).to_string(), "value-3" => (element.atomic_number).to_string(), "quick" => (quick).to_string(), "value-4" => (backend_support_text(element.backend_support)).to_string(), "value-5" => (active_and_pending_backend_element_text(
            active_backend,
            pending_backend,
            element.atomic_number
        )).to_string()),
    )
}

fn select_element_for_configuration(state: &mut ShellUiState, atomic_number: u8) {
    if let Some(element) = element_by_number(atomic_number) {
        state.selected_element = Some(atomic_number);
        state.add_form = Some(AddAtomForm::detailed_add(element));
    }
}

fn element_button(
    ui: &mut egui::Ui,
    element: &'static crate::data::Element,
    active_backend: BackendKind,
    pending_backend: BackendKind,
) -> egui::Response {
    let quick_available = element.quick_add.is_available();
    let active_excluded =
        element_backend_verdict(active_backend, u16::from(element.atomic_number)).is_excluded();
    let marker = match (quick_available, active_excluded) {
        (true, true) => " ×",
        (false, true) => " !×",
        (true, false) => "",
        (false, false) => " !",
    };
    let text = format!("{}\n{}{marker}", element.atomic_number, element.symbol);
    let fill = egui::Color32::from_rgb(element.color.red, element.color.green, element.color.blue);
    let fill = if quick_available {
        fill
    } else {
        fill.gamma_multiply(0.45)
    };
    let stroke_color = if active_excluded {
        egui::Color32::from_rgb(220, 50, 47)
    } else if quick_available {
        egui::Color32::BLACK
    } else {
        egui::Color32::YELLOW
    };
    let stroke_width = if active_excluded { 2.0_f32 } else { 1.0_f32 };
    let button = egui::Button::new(text)
        .fill(fill)
        .stroke(egui::Stroke::new(stroke_width, stroke_color));
    let response = ui
        .add_sized([42.0, 48.0], button)
        .interact(egui::Sense::click_and_drag());
    response.on_hover_text(element_hover_text(element, active_backend, pending_backend))
}

fn atom_preview_response(ui: &mut egui::Ui, form: &AddAtomForm) -> egui::Response {
    let response = ui.allocate_response(egui::vec2(112.0, 112.0), egui::Sense::click_and_drag());
    let element = form.element();
    let fill = egui::Color32::from_rgb(element.color.red, element.color.green, element.color.blue);
    let center = response.rect.center();
    let painter = ui.painter_at(response.rect);
    painter.circle_filled(center, 34.0, fill);
    painter.circle_stroke(
        center,
        34.0,
        egui::Stroke::new(2.0_f32, egui::Color32::WHITE),
    );
    painter.text(
        center,
        egui::Align2::CENTER_CENTER,
        element.symbol,
        egui::FontId::proportional(24.0),
        egui::Color32::BLACK,
    );

    let mass_text = match form.mode() {
        AddAtomMode::Quick => match form.quick_add_availability() {
            QuickAddAvailability::Available {
                default_mass_number,
            } => default_mass_number.to_string(),
            QuickAddAvailability::Unavailable { .. } => "unavailable".to_owned(),
        },
        AddAtomMode::Detailed => {
            let text = form.mass_number_text().trim();
            if text.is_empty() {
                "unset".to_owned()
            } else {
                text.to_owned()
            }
        }
    };
    let electron_text = match form.mode() {
        AddAtomMode::Quick => form.atomic_number().to_string(),
        AddAtomMode::Detailed => form.electron_count_text().trim().to_owned(),
    };
    let charge_text = electron_text.parse::<i64>().ok().map_or_else(
        || tr("app-atom-preview-charge-unavailable").to_owned(),
        |electrons| {
            tr_args("app-atom-preview-input-charge", &crate::i18n_args!("value" => format!("{:+}", i64::from(form.atomic_number()) - electrons)))
        },
    );
    painter.text(
        center + egui::vec2(0.0, 45.0),
        egui::Align2::CENTER_CENTER,
        tr_args("app-atom-preview-a", &crate::i18n_args!("mass-text" => (mass_text).to_string(), "charge-text" => (charge_text).to_string())),
        egui::FontId::proportional(11.0),
        egui::Color32::LIGHT_GRAY,
    );
    response.on_hover_text(tr(
        "app-atom-preview-illustrative-configured-atom-preview-circle-symbol-do-depict",
    ))
}

/// Shell search predicate for the periodic-table panel.
///
/// Name/symbol matching is owned by the tested presentation helper. The shell
/// additionally keeps its exact atomic-number equality match, so typing "79"
/// still finds gold; the presentation helper deliberately does not implement
/// numeric matching. Empty and whitespace-only queries match nothing here
/// because the shell renders the full canonical grid in that state instead of
/// a result list.
fn element_matches_shell_search(element: &crate::data::Element, raw_query: &str) -> bool {
    let query = raw_query.trim().to_ascii_lowercase();
    !query.is_empty()
        && (element_matches_search(element, &query) || element.atomic_number.to_string() == query)
}

fn periodic_table_header(ui: &mut egui::Ui, state: &mut ShellUiState, active_backend: BackendKind) {
    ui.heading(tr("app-periodic-table-title"));
    ui.label(tr(
        "app-periodic-table-drag-element-cell-viewport-quick-add-click",
    ));
    ui.label(tr(
        "app-periodic-table-dimmed-cells-marked-have-defensible-natural-quick-add",
    ));
    ui.label(tr_args("app-periodic-table-red-border-mark-definite-static-input-exclusion", &crate::i18n_args!("value" => (active_backend.display_name()).to_string(), "value-2" => (pinned_method_name_for_backend(active_backend)).to_string())));
    if state.pending_backend != active_backend {
        ui.label(tr_args(
            "app-periodic-table-pending-restart-preference-does-change-cell-markers",
            &crate::i18n_args!("value" => (state.pending_backend.display_name()).to_string()),
        ));
    }
    ui.horizontal(|ui| {
        let search_label = ui.label(tr("app-periodic-table-search-label"));
        ui.add(
            egui::TextEdit::singleline(&mut state.element_search)
                .id_salt("shell_periodic_table_search")
                .desired_width(160.0)
                .hint_text(tr("app-periodic-table-name-symbol-z")),
        )
        .labelled_by(search_label.id)
        .on_hover_text(tr(
            "app-periodic-table-filters-elements-name-symbol-exact-atomic-number",
        ));
    });
}

#[derive(Clone, Copy, Debug)]
struct AtomPlacementPanelInput {
    placement_point: Option<Vec3>,
    active_backend: BackendKind,
    keyboard_aim_active: bool,
    placement_continuation_active: bool,
}

fn periodic_table_contents(
    ui: &mut egui::Ui,
    state: &mut ShellUiState,
    session: &mut crate::session::SessionState,
    placement_input: AtomPlacementPanelInput,
    supersede_placement: &mut bool,
) {
    let AtomPlacementPanelInput {
        placement_point: _,
        active_backend,
        keyboard_aim_active,
        placement_continuation_active,
    } = placement_input;
    let pending_backend = state.pending_backend;
    let query = state.element_search.trim().to_ascii_lowercase();
    if query.is_empty() {
        // Only the canonical element grid needs horizontal scrolling. Keeping
        // horizontal scroll local to the grid lets all explanatory/configuration
        // text outside it wrap at the finite side-panel width.
        egui::ScrollArea::horizontal()
            .id_salt("periodic_table_grid_horizontal_scroll")
            .auto_shrink([false, true])
            .show(ui, |ui| {
                egui::Grid::new("periodic_table_grid")
                    .num_columns(usize::from(PERIODIC_TABLE_LAYOUT.columns))
                    .spacing([2.0, 2.0])
                    .show(ui, |ui| {
                // The tested presentation layout projection owns the canonical
                // row-major element/placeholder/empty arrangement; this shell
                // keeps only the per-cell rendering and drag/click wiring.
                for row in table_layout_cells() {
                    for cell in row {
                        match cell {
                            TableCell::Element(element) => {
                                let response = element_button(ui, element, active_backend, pending_backend);
                                if response.clicked() || response.has_focus() {
                                    state.backend_detail_element = Some(element.atomic_number);
                                }
                                if response.clicked() {
                                    select_element_for_configuration(state, element.atomic_number);
                                }
                                if response.drag_started()
                                    && element.quick_add.is_available()
                                {
                                    if keyboard_aim_active {
                                        state.control_notice = Some(
                                            tr("app-periodic-table-pointer-drag-placement-did-start-keyboard-aim")
                                                .to_owned(),
                                        );
                                    } else {
                                        if placement_continuation_active {
                                            *supersede_placement = true;
                                        }
                                        state.atom_placement_payload = Some(AddAtomForm::quick_add(element));
                                        state.control_notice = Some(
                                            tr("app-periodic-table-dragging-quick-add-atom-release-inside-viewport-place")
                                                .to_owned(),
                                        );
                                    }
                                }
                            }
                            TableCell::Placeholder(placeholder) => {
                                ui.add_sized(
                                    [42.0, 48.0],
                                    egui::Label::new(placeholder.label).sense(egui::Sense::hover()),
                                )
                                .on_hover_text(tr_args(
                                    "app-periodic-table-placeholder-elements-detached-rows",
                                    &crate::i18n_args!(
                                        "first" => placeholder.first_atomic_number.to_string(),
                                        "last" => placeholder.last_atomic_number.to_string(),
                                    ),
                                ));
                            }
                            TableCell::Empty { .. } => {
                                ui.allocate_space(egui::vec2(42.0, 48.0));
                            }
                        }
                    }
                    ui.end_row();
                }
                    });
        });
    } else {
        ui.label(tr("app-periodic-table-matching-elements"));
        let matching_elements = elements()
            .iter()
            .filter(|element| element_matches_shell_search(element, &state.element_search))
            .collect::<Vec<_>>();
        if matching_elements.is_empty() {
            ui.label(tr(
                "app-periodic-table-elements-match-search-clear-shorten-query-restore",
            ));
        } else {
            ui.horizontal_wrapped(|ui| {
                for element in matching_elements {
                    let response = element_button(ui, element, active_backend, pending_backend);
                    if response.clicked() || response.has_focus() {
                        state.backend_detail_element = Some(element.atomic_number);
                    }
                    if response.clicked() {
                        select_element_for_configuration(state, element.atomic_number);
                    }
                    if response.drag_started() && element.quick_add.is_available() {
                        if keyboard_aim_active {
                            state.control_notice = Some(
                                tr("app-periodic-table-pointer-drag-placement-did-start-keyboard-aim")
                                    .to_owned(),
                            );
                        } else {
                            if placement_continuation_active {
                                *supersede_placement = true;
                            }
                            state.atom_placement_payload = Some(AddAtomForm::quick_add(element));
                        }
                    }
                }
            });
        }
    }

    if let Some(atomic_number) = state.backend_detail_element.or(state.selected_element) {
        if let Some(element) = element_by_number(atomic_number) {
            ui.label(tr_args("app-periodic-table-static-backend-input-details-z-shown-requiring", &crate::i18n_args!("value" => (element.name).to_string(), "value-2" => (element.symbol).to_string(), "value-3" => (element.atomic_number).to_string())));
            ui.label(active_and_pending_backend_element_text(
                active_backend,
                pending_backend,
                atomic_number,
            ));
        }
    } else {
        ui.label(tr(
            "app-periodic-table-focus-click-element-show-its-active-pending",
        ));
    }

    ui.separator();
    atom_configuration_contents(ui, state, session, placement_input, supersede_placement);
}

/// Atom-configuration controls for the element selected in the periodic table.
///
/// These controls are rendered inline beneath the periodic-table content. All
/// validation, drag, keyboard-aim, and retained focus-plane placement behavior
/// is unchanged.
fn atom_configuration_contents(
    ui: &mut egui::Ui,
    state: &mut ShellUiState,
    session: &mut crate::session::SessionState,
    placement_input: AtomPlacementPanelInput,
    supersede_placement: &mut bool,
) {
    let AtomPlacementPanelInput {
        placement_point,
        active_backend,
        keyboard_aim_active,
        placement_continuation_active,
    } = placement_input;
    let existing_total_electron_count = session.scene().electronic_state().total_electron_count();
    let pending_backend = state.pending_backend;
    if let Some(form) = state.add_form.as_mut() {
        ui.heading(tr_args("app-atom-configuration-configure-z", &crate::i18n_args!("value" => (form.element().name).to_string(), "value-2" => (form.element().symbol).to_string(), "value-3" => (form.atomic_number()).to_string())));
        ui.label(backend_support_text(form.backend_support()));
        ui.label(active_and_pending_backend_element_text(
            active_backend,
            pending_backend,
            form.atomic_number(),
        ));
        ui.horizontal(|ui| {
            let mut mode = form.mode();
            if ui
                .selectable_value(&mut mode, AddAtomMode::Quick, tr("app-atom-configuration-quick-add"))
                .on_hover_text(tr("app-atom-configuration-uses-packaged-representative-natural-isotope-default-where-one"))
                .changed()
            {
                form.set_mode(mode);
            }
            if ui
                .selectable_value(&mut mode, AddAtomMode::Detailed, tr("app-atom-configuration-detailed-add"))
                .on_hover_text(tr("app-atom-configuration-allows-explicit-isotope-electron-count-multiplicity-input-every"))
                .changed()
            {
                form.set_mode(mode);
            }
        });

        match form.quick_add_availability() {
            QuickAddAvailability::Available {
                default_mass_number,
            } => {
                ui.label(tr_args(
                    "app-atom-configuration-quick-add-uses-mass-number-neutral-input",
                    &crate::i18n_args!("default-mass-number" => (default_mass_number).to_string()),
                ));
            }
            QuickAddAvailability::Unavailable { reason } => {
                ui.label(tr_args(
                    "app-atom-configuration-quick-add-unavailable",
                    &crate::i18n_args!("reason" => (reason).to_string()),
                ));
            }
        }

        if form.mode() == AddAtomMode::Detailed {
            ui.label(tr_args(
                "app-atom-configuration-tabulated-isotope-rows-presence-ame2020-mass-row",
                &crate::i18n_args!("value" => (form.tabulated_isotopes().len()).to_string()),
            ));
            ui.horizontal(|ui| {
                let mass_label = ui.label(tr("app-atom-configuration-mass-number"));
                let mut text = form.mass_number_text().to_owned();
                if ui
                    .add(egui::TextEdit::singleline(&mut text).desired_width(70.0))
                    .labelled_by(mass_label.id)
                    .on_hover_text(tr(
                        "app-atom-configuration-mass-number-protons-plus-neutrons-configured-input",
                    ))
                    .changed()
                {
                    form.set_mass_number_text(text);
                }
                let neutron_label = ui.label(tr("app-atom-configuration-neutron-count"));
                let mut text = form.neutron_count_text().to_owned();
                if ui
                    .add(egui::TextEdit::singleline(&mut text).desired_width(70.0))
                    .labelled_by(neutron_label.id)
                    .on_hover_text(tr(
                        "app-atom-configuration-neutron-count-configured-input-isotope-must-agree",
                    ))
                    .changed()
                {
                    form.set_neutron_count_text(text);
                }
            });
            if !form.tabulated_isotopes().is_empty() {
                let min_mass = form
                    .tabulated_isotopes()
                    .iter()
                    .map(|isotope| isotope.mass_number)
                    .min()
                    .expect("non-empty isotope rows have a minimum");
                let max_mass = form
                    .tabulated_isotopes()
                    .iter()
                    .map(|isotope| isotope.mass_number)
                    .max()
                    .expect("non-empty isotope rows have a maximum");
                let min_neutrons = form
                    .tabulated_isotopes()
                    .iter()
                    .map(|isotope| isotope.neutron_count)
                    .min()
                    .expect("non-empty isotope rows have a minimum");
                let max_neutrons = form
                    .tabulated_isotopes()
                    .iter()
                    .map(|isotope| isotope.neutron_count)
                    .max()
                    .expect("non-empty isotope rows have a maximum");
                ui.horizontal(|ui| {
                    let fallback_mass = min_mass;
                    let mut mass_value = form
                        .mass_number_text()
                        .trim()
                        .parse::<u16>()
                        .ok()
                        .filter(|value| (min_mass..=max_mass).contains(value))
                        .unwrap_or(fallback_mass);
                    let mass_slider_label = ui.label(tr("app-atom-configuration-slider"));
                    if ui
                        .add(egui::Slider::new(&mut mass_value, min_mass..=max_mass))
                        .labelled_by(mass_slider_label.id)
                        .on_hover_text(tr("app-atom-configuration-selects-mass-number-within-packaged-ame2020-rows"))
                        .changed()
                    {
                        form.set_mass_number_text(mass_value.to_string());
                    }
                    let fallback_neutrons = min_neutrons;
                    let mut neutron_value = form
                        .neutron_count_text()
                        .trim()
                        .parse::<u16>()
                        .ok()
                        .filter(|value| (min_neutrons..=max_neutrons).contains(value))
                        .unwrap_or(fallback_neutrons);
                    let neutron_slider_label = ui.label(tr("app-atom-configuration-slider-2"));
                    if ui
                        .add(egui::Slider::new(
                            &mut neutron_value,
                            min_neutrons..=max_neutrons,
                        ))
                        .labelled_by(neutron_slider_label.id)
                        .on_hover_text(tr("app-atom-configuration-selects-neutron-count-within-packaged-ame2020-rows"))
                        .changed()
                    {
                        form.set_neutron_count_text(neutron_value.to_string());
                    }
                });
                ui.label(tr(
                    "app-atom-configuration-isotope-slider-bounds-packaged-ame2020-rows-element",
                ));
            }
            ui.horizontal(|ui| {
                let electrons_label = ui.label(tr("app-atom-configuration-input-electrons"));
                let mut text = form.electron_count_text().to_owned();
                if ui
                    .add(egui::TextEdit::singleline(&mut text).desired_width(90.0))
                    .labelled_by(electrons_label.id)
                    .on_hover_text(tr("app-atom-configuration-configured-electron-count-atom-fragment-exact-input"))
                    .changed()
                {
                    form.set_electron_count_text(text);
                }
                if ui
                    .button(tr("app-atom-configuration-neutral-z"))
                    .on_hover_text(tr("app-atom-configuration-resets-fragment-electron-count-input-neutrality-configuration-convenience"))
                    .clicked()
                {
                    form.reset_electron_count_to_neutral();
                }
            });
            let z_electrons = u32::from(form.atomic_number());
            let electron_slider_max = z_electrons.saturating_mul(2).max(z_electrons + 10);
            let mut electron_value = form
                .electron_count_text()
                .trim()
                .parse::<u32>()
                .ok()
                .filter(|value| *value <= electron_slider_max)
                .unwrap_or(z_electrons);
            ui.horizontal(|ui| {
                let electron_slider_label = ui.label(tr("app-atom-configuration-slider-3"));
                if ui
                    .add(egui::Slider::new(
                        &mut electron_value,
                        0..=electron_slider_max,
                    ))
                    .labelled_by(electron_slider_label.id)
                    .on_hover_text(tr("app-atom-configuration-selects-configured-input-electrons-within-narrow-interface-convenience"))
                    .changed()
                {
                    form.set_electron_count_text(electron_value.to_string());
                }
            });
            ui.label(tr(
                "app-atom-configuration-electron-slider-range-narrow-interface-convenience-around",
            ));
            ui.label(tr(
                "app-atom-configuration-configured-input-bookkeeping-z-input-ion-charge",
            ));

            let (mode_change, text_change) = multiplicity_editor(
                ui,
                tr("app-atom-configuration-atom-fragment-multiplicity"),
                form.fragment_multiplicity_mode(),
                form.fragment_multiplicity_text(),
            );
            if let Some(mode) = mode_change {
                form.set_fragment_multiplicity_mode(mode);
            }
            if let Some(text) = text_change {
                form.set_fragment_multiplicity_text(text);
            }
            ui.label(tr(
                "app-atom-configuration-fragment-multiplicity-input-intent-backend-may-unable",
            ));
            let (mode_change, text_change) = multiplicity_editor(
                ui,
                tr("app-atom-configuration-total-system-multiplicity"),
                form.total_multiplicity_mode(),
                form.total_multiplicity_text(),
            );
            if let Some(mode) = mode_change {
                form.set_total_multiplicity_mode(mode);
            }
            if let Some(text) = text_change {
                form.set_total_multiplicity_text(text);
            }
            ui.label(tr("app-atom-configuration-total-system-multiplicity-controls-combined-calculation-automatic-means"));
        }

        let errors = form.validation_errors(existing_total_electron_count);
        if errors.has_errors() {
            ui.colored_label(egui::Color32::LIGHT_RED, errors.to_string());
        }
        let preview_response = atom_preview_response(ui, form);
        if preview_response.drag_started() {
            if errors.has_errors() {
                state.control_notice = Some(
                    tr("app-atom-configuration-correct-displayed-validation-errors-dragging-atom")
                        .to_owned(),
                );
            } else if keyboard_aim_active {
                state.control_notice = Some(
                    tr("app-atom-configuration-pointer-drag-placement-did-start-keyboard-aim")
                        .to_owned(),
                );
            } else {
                if placement_continuation_active {
                    *supersede_placement = true;
                }
                state.atom_placement_payload = Some(form.clone());
                state.control_notice = Some(
                    tr("app-atom-configuration-dragging-atom-preview-release-inside-viewport-place")
                        .to_owned(),
                );
            }
        }
        ui.label(tr(
            "app-atom-configuration-preview-illustrative-atom-exact-electron-orbits-molecular",
        ));
        let drag_response = ui
            .add_enabled(
                !errors.has_errors(),
                egui::Button::new(tr("app-atom-configuration-drag-configured-atom-viewport")),
            )
            .interact(egui::Sense::click_and_drag());
        let drag_response = if errors.has_errors() {
            drag_response.on_disabled_hover_text(tr(
                "app-atom-configuration-correct-displayed-validation-errors-dragging-atom",
            ))
        } else {
            drag_response.on_hover_text(tr(
                "app-atom-configuration-drag-central-viewport-translucent-placement-marker-shows",
            ))
        };
        if drag_response.drag_started() {
            if keyboard_aim_active {
                state.control_notice = Some(
                    tr("app-atom-configuration-pointer-drag-placement-did-start-keyboard-aim")
                        .to_owned(),
                );
            } else {
                if placement_continuation_active {
                    *supersede_placement = true;
                }
                state.atom_placement_payload = Some(form.clone());
                state.control_notice = Some(
                    tr("app-atom-configuration-dragging-configured-atom-release-inside-viewport-place")
                        .to_owned(),
                );
            }
        }
        let aim_response = ui.add_enabled(
            !errors.has_errors() && !keyboard_aim_active,
            egui::Button::new(tr("app-atom-configuration-aim-configured-atom-viewport")),
        );
        let aim_response = if errors.has_errors() {
            aim_response.on_disabled_hover_text(tr(
                "app-atom-configuration-correct-displayed-validation-errors-aiming-atom",
            ))
        } else if keyboard_aim_active {
            aim_response.on_disabled_hover_text(tr(
                "app-atom-configuration-keyboard-aim-placement-already-active-confirm-enter",
            ))
        } else {
            aim_response.on_hover_text(
                tr("app-atom-configuration-keyboard-accessible-explicit-placement-activates-viewport-crosshair-controlled"),
            )
        };
        if aim_response.clicked() {
            if placement_continuation_active {
                *supersede_placement = true;
                state.atom_placement_payload = None;
            }
            state.keyboard_aim_request = Some(form.clone());
        }
        let add_at_focus_response = ui.add_enabled(
            !errors.has_errors() && placement_point.is_some(),
            egui::Button::new(tr("app-atom-configuration-add-configured-atom-focus-plane")),
        );
        let add_at_focus_response = if errors.has_errors() {
            add_at_focus_response.on_disabled_hover_text(tr(
                "app-atom-configuration-correct-displayed-validation-errors-adding-atom",
            ))
        } else if placement_point.is_none() {
            add_at_focus_response.on_disabled_hover_text(tr(
                "app-atom-configuration-finite-non-coincident-placement-point-found-focus-plane",
            ))
        } else {
            add_at_focus_response.on_hover_text(
                tr("app-atom-configuration-keyboard-accessible-alternative-dragging-places-validated-atom-camera-facing"),
            )
        };
        if add_at_focus_response.clicked()
            && let Some(point) = placement_point
        {
            if placement_continuation_active {
                *supersede_placement = true;
                state.atom_placement_payload = None;
            }
            let revision_before = session.scene().structure_revision();
            let notice = finish_atom_placement(session, form, point);
            if session.scene().structure_revision() != revision_before {
                state.scene_dirty = true;
            }
            state.control_notice = Some(notice);
        }
        if ui
            .button(tr("app-atom-configuration-close-configuration"))
            .on_hover_text(tr(
                "app-atom-configuration-closes-configuration-panel-adding-atom-existing-scene",
            ))
            .clicked()
        {
            state.add_form = None;
            state.selected_element = None;
        }
    } else {
        ui.label(tr(
            "app-atom-configuration-click-element-configure-atom-drag-element-cell",
        ));
    }
}

fn multiplicity_editor(
    ui: &mut egui::Ui,
    label: impl AsRef<str>,
    mode: MultiplicityInputMode,
    text: &str,
) -> (Option<MultiplicityInputMode>, Option<String>) {
    let mut mode_change = None;
    let mut text_change = None;
    ui.horizontal(|ui| {
        let field_label = ui.label(tr_args("app-multiplicity-message", &crate::i18n_args!("label" => label.as_ref().to_string())));
        let mut selected = mode;
        if ui
            .radio_value(
                &mut selected,
                MultiplicityInputMode::AutomaticLowestValid,
                tr("app-multiplicity-automatic-lowest-valid"),
            )
            .on_hover_text(tr_args("app-multiplicity-uses-mathematically-lowest-valid-multiplicity-configured-electron", &crate::i18n_args!("label" => label.as_ref().to_string())))
            .changed()
        {
            mode_change = Some(selected);
        }
        if ui
            .radio_value(&mut selected, MultiplicityInputMode::Manual, tr("app-multiplicity-manual"))
            .on_hover_text(tr_args("app-multiplicity-allows-exact-validated-positive-integer-multiplicity-input-manual", &crate::i18n_args!("label" => label.as_ref().to_string())))
            .changed()
        {
            mode_change = Some(selected);
        }
        if selected == MultiplicityInputMode::Manual {
            let mut edit = text.to_owned();
            if ui
                .add(egui::TextEdit::singleline(&mut edit).desired_width(60.0))
                .labelled_by(field_label.id)
                .on_hover_text(tr_args("app-multiplicity-exact-positive-integer-multiplicity-input-validation-may-reject", &crate::i18n_args!("label" => label.as_ref().to_string())))
                .changed()
            {
                text_change = Some(edit);
            }
        }
    });
    (mode_change, text_change)
}

fn atom_position_editor(
    ui: &mut egui::Ui,
    session: &mut crate::session::SessionState,
    atom: crate::domain::AtomRecord,
) -> Option<String> {
    ui.separator();
    ui.label(tr(
        "app-atom-position-reposition-nucleus-external-intervention-velocity-unchanged-calculation",
    ));
    let mut x = atom.position().x().value();
    let mut y = atom.position().y().value();
    let mut z = atom.position().z().value();
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        let x_label = ui.label(tr("app-atom-position-x-position"));
        changed |= ui
            .add(egui::DragValue::new(&mut x).speed(0.02).suffix(" Å"))
            .labelled_by(x_label.id)
            .on_hover_text(tr(
                "app-atom-position-authoritative-nuclear-x-coordinate-angstroms-editing-external",
            ))
            .changed();
        let y_label = ui.label(tr("app-atom-position-y-position"));
        changed |= ui
            .add(egui::DragValue::new(&mut y).speed(0.02).suffix(" Å"))
            .labelled_by(y_label.id)
            .changed();
        let z_label = ui.label(tr("app-atom-position-z-position"));
        changed |= ui
            .add(egui::DragValue::new(&mut z).speed(0.02).suffix(" Å"))
            .labelled_by(z_label.id)
            .changed();
    });
    if !changed {
        return None;
    }
    Some(match Position::new(x, y, z) {
        Ok(position) => {
            match session.apply_command(DomainCommand::move_atom(atom.id(), position)) {
                Ok(_) => tr_args(
                    "app-atom-position-moved-external-intervention-velocity-unchanged-simulation-time",
                    &crate::i18n_args!("value" => (atom.id()).to_string()),
                ),
                Err(error) => tr_args(
                    "app-atom-position-move-rejected-atomically",
                    &crate::i18n_args!("error" => (error).to_string()),
                ),
            }
        }
        Err(error) => tr_args(
            "app-atom-position-move-rejected-editing-scene",
            &crate::i18n_args!("error" => (error).to_string()),
        ),
    })
}

/// Validates one manual total-multiplicity text input against the exact live
/// total electron count. Parsing never clamps or snaps across parity-invalid
/// candidates: invalid text remains verbatim in the editor and the domain rule
/// is reported exactly.
fn validate_total_multiplicity_text(
    text: &str,
    electron_count: u64,
) -> Result<Multiplicity, String> {
    let trimmed = text.trim_ascii();
    if trimmed.is_empty() {
        return Err(tr("app-total-multiplicity-error-empty").to_owned());
    }
    let value = trimmed
        .parse::<u32>()
        .map_err(|_| tr("app-total-multiplicity-error-positive-whole-number").to_owned())?;
    let multiplicity = Multiplicity::new(value).map_err(|error| error.to_string())?;
    validate_multiplicity(electron_count, multiplicity).map_err(|error| error.to_string())?;
    Ok(multiplicity)
}

/// xTB's integer `--uhf` count is derived, never independently editable.
fn xtb_uhf_unpaired_electrons(multiplicity: Multiplicity) -> u32 {
    multiplicity.get() - 1
}

/// Explicit editor for the authoritative total spin multiplicity. Applying a
/// valid value uses `DomainCommand::SetTotalMultiplicity`; invalid input never
/// mutates the scene. Successful edits undergo the same session/backend
/// invalidation cleanup as other authoritative shell edits.
fn total_multiplicity_editor(
    ui: &mut egui::Ui,
    session: &mut crate::session::SessionState,
    state: &mut ShellUiState,
    backend: &mut ActiveBackendResource,
) {
    let electronic_state = session.scene().electronic_state();
    let electron_count = electronic_state.total_electron_count();
    let authoritative_multiplicity = electronic_state.multiplicity();
    let editor = state.total_multiplicity_editor.get_or_insert_with(|| {
        TotalMultiplicityEditorState::new(electron_count, authoritative_multiplicity)
    });
    editor.reset_for(electron_count, authoritative_multiplicity);

    let mut apply_requested = false;
    ui.horizontal_wrapped(|ui| {
        let label = ui.label(tr("app-total-multiplicity-label"));
        let text_response = ui
            .add(egui::TextEdit::singleline(&mut editor.text).desired_width(58.0))
            .labelled_by(label.id)
            .on_hover_text(tr("app-total-multiplicity-input-hover"));
        if text_response.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter)) {
            apply_requested = true;
        }
        if ui
            .button(tr("app-total-multiplicity-apply"))
            .on_hover_text(tr("app-total-multiplicity-apply-hover"))
            .clicked()
        {
            apply_requested = true;
        }
    });
    ui.label(tr_args(
        "app-total-multiplicity-total-charge",
        &crate::i18n_args!("charge" => session.scene().total_charge_e().to_string()),
    ));
    ui.label(tr_args(
        "app-total-multiplicity-derived-xtb-uhf",
        &crate::i18n_args!(
            "multiplicity" => authoritative_multiplicity.get().to_string(),
            "uhf" => xtb_uhf_unpaired_electrons(authoritative_multiplicity).to_string(),
        ),
    ));
    ui.small(tr("app-total-multiplicity-validation-rules"));
    if xtb_uhf_unpaired_electrons(authoritative_multiplicity) > 0 {
        ui.small(tr("app-total-multiplicity-open-shell-xtb-caveat"));
    }

    if !apply_requested {
        return;
    }
    let input_text = editor.text.clone();
    let multiplicity = match validate_total_multiplicity_text(&input_text, electron_count) {
        Ok(multiplicity) => multiplicity,
        Err(error) => {
            state.control_notice = Some(tr_args(
                "app-total-multiplicity-rejected-invalid-input",
                &crate::i18n_args!("error" => error),
            ));
            return;
        }
    };
    if multiplicity == authoritative_multiplicity {
        state.control_notice = Some(tr("app-total-multiplicity-unchanged").to_owned());
        return;
    }

    match session.apply_command(DomainCommand::set_total_multiplicity(multiplicity)) {
        Ok(edit_outcome) => {
            let invalidation = edit_outcome.calculation_invalidation().clone();
            let manual_reanalysis =
                reconcile_backend_after_authoritative_edit(session, backend, &invalidation);
            state.scene_dirty = true;
            editor.text = multiplicity.get().to_string();
            editor.electron_count = electron_count;
            editor.authoritative_multiplicity = multiplicity.get();
            state.control_notice = Some(tr_args(
                "app-total-multiplicity-applied",
                &crate::i18n_args!(
                    "multiplicity" => multiplicity.get().to_string(),
                    "uhf" => xtb_uhf_unpaired_electrons(multiplicity).to_string(),
                ),
            ));
            if let Some((pending, cancellation_requested)) = manual_reanalysis {
                state.manual_bond_reanalysis_terminal_notice = None;
                state.analysis_notice = Some(manual_reanalysis_superseded_notice(
                    pending,
                    cancellation_requested,
                ));
            }
        }
        Err(error) => {
            state.control_notice = Some(tr_args(
                "app-total-multiplicity-rejected-domain",
                &crate::i18n_args!("error" => error.to_string()),
            ));
        }
    }
}

fn inspector_header(ui: &mut egui::Ui) {
    ui.heading(tr("app-inspector-title"));
    ui.small(tr(
        "app-inspector-rows-explicitly-labeled-authoritative-input-bookkeeping-derived",
    ));
}

fn inspector_contents(
    ui: &mut egui::Ui,
    session: &mut crate::session::SessionState,
    focus: &Focus,
    state: &mut ShellUiState,
    backend: &mut ActiveBackendResource,
) {
    let connectivity_current = connectivity_is_current(session);
    let inspector_model = build_inspector_model(session.scene(), focus, connectivity_current);
    show_inspector_panel(ui, &inspector_model);

    // The tested inspector model is deliberately read-only. Keep the
    // existing authoritative-position intervention as a separate,
    // explicitly labeled editor rather than hiding that mutation inside
    // the presentation model.
    if let Focus::Atom(atom_id) = focus
        && let Some(atom) = domain_atom_id(*atom_id)
            .ok()
            .and_then(|id| session.scene().atom(id))
            .copied()
    {
        let revision_before = session.scene().structure_revision();
        if let Some(message) = atom_position_editor(ui, session, atom) {
            if session.scene().structure_revision() != revision_before {
                state.scene_dirty = true;
            }
            state.control_notice = Some(message);
        }
    }

    ui.separator();
    ui.label(tr_args("app-inspector-total-electronic-state-authoritative-input-electrons-multiplicity", &crate::i18n_args!("value" => (session.scene().electronic_state().total_electron_count()).to_string(), "value-2" => (session.scene().electronic_state().multiplicity()).to_string())));
    total_multiplicity_editor(ui, session, state, backend);
    if let Some(cache) = renderable_display_connectivity_cache(session) {
        ui.label(tr_args(
            "app-inspector-displaying-persisted-cached-connection-thin-translucent-cylinders",
            &crate::i18n_args!("value" => (cache.len()).to_string()),
        ));
    }
    if let Some(quantum_output) = backend.committed_quantum_output.as_ref()
        && quantum_output_matches_scene(quantum_output, session.scene())
    {
        ui.label(tr_args("app-inspector-latest-committed-single-point-total-energy-hartree", &crate::i18n_args!("value" => (quantum_output.descriptor.kind().display_name()).to_string(), "value-2" => format!("{:.12}", quantum_output.output.energy_hartree()), "value-3" => (quantum_output
                        .descriptor
                        .backend_version()
                        .map(str::to_owned)
                        .unwrap_or_else(|| tr("app-inspector-version-unavailable"))).to_string(), "value-4" => (quantum_output.descriptor.method_name()).to_string())));
        ui.label(tr(
            "app-inspector-one-backend-result-matching-committed-geometry-scientific",
        ));
    } else if let Some(error) = backend.unavailable_error() {
        ui.label(tr_args("app-inspector-calculated-energies-forces-connectivity-unavailable-selected-backend", &crate::i18n_args!("value" => (backend.selected_kind.display_name()).to_string(), "error" => (error).to_string())));
    } else if backend.probe_in_progress() {
        ui.label(tr(
            "app-inspector-calculated-backend-properties-unavailable-startup-probe-running",
        ));
    } else {
        ui.label(tr(
            "app-inspector-successfully-committed-backend-calculation-exactly-matches-current",
        ));
    }
}

/// Deletion target derived ephemerally from the single interaction focus.
///
/// This is not a second selection model and is never stored as selection
/// state: every press/context-menu click rederives it from `Focus` and the
/// current connectivity graph immediately before constructing the domain
/// command. `Molecule` means the complete current connected component, not
/// merely the cached member list captured when focus was created.
#[derive(Clone, Debug, Eq, PartialEq)]
enum FocusedDeletionTarget {
    Atom {
        atom_id: crate::domain::AtomId,
    },
    Molecule {
        atom_ids: Vec<crate::domain::AtomId>,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum FocusedDeletionError {
    InvalidAtomId(String),
    MoleculeAnchorMissing,
    MoleculeConnectivityNotCurrent(Option<String>),
}

impl FocusedDeletionError {
    fn notice(&self) -> String {
        match self {
            Self::InvalidAtomId(error) => tr_args(
                "app-viewport-input-focused-atom-id-invalid-cannot-deleted",
                &crate::i18n_args!("error" => error.clone()),
            ),
            Self::MoleculeAnchorMissing => {
                tr("app-delete-focused-molecule-anchor-missing").to_owned()
            }
            Self::MoleculeConnectivityNotCurrent(warning) => tr_args(
                "app-delete-molecule-connectivity-not-current",
                &crate::i18n_args!("warning" => warning.clone().unwrap_or_else(|| tr("app-delete-molecule-connectivity-currentness-unavailable").to_owned())),
            ),
        }
    }
}

/// Resolves focused atom/molecule deletion intent against the live scene and
/// current connectivity. Bond and empty focus have no deletion target; they
/// are represented as `Ok(None)` so keyboard and menu paths share one gate.
fn focused_deletion_target(
    session: &SessionState,
    focus: &Focus,
) -> Result<Option<FocusedDeletionTarget>, FocusedDeletionError> {
    match focus {
        Focus::Atom(atom) => domain_atom_id(*atom)
            .map(|atom_id| Some(FocusedDeletionTarget::Atom { atom_id }))
            .map_err(|error| FocusedDeletionError::InvalidAtomId(error.to_string())),
        Focus::Molecule { anchor, .. } => {
            if !connectivity_is_current(session) {
                return Err(FocusedDeletionError::MoleculeConnectivityNotCurrent(
                    shell_connectivity_currentness_warning(session),
                ));
            }
            let graph = graph_snapshot_from_session(session);
            let Some(component) = graph.connected_component(*anchor) else {
                return Err(FocusedDeletionError::MoleculeAnchorMissing);
            };
            let mut atom_ids = Vec::with_capacity(component.len());
            for atom in component {
                atom_ids.push(
                    domain_atom_id(atom)
                        .map_err(|error| FocusedDeletionError::InvalidAtomId(error.to_string()))?,
                );
            }
            Ok(Some(FocusedDeletionTarget::Molecule { atom_ids }))
        }
        Focus::Bond(_) | Focus::Empty => Ok(None),
    }
}

/// Applies the backend-facing invalidation cleanup that must accompany any
/// authoritative edit initiated in the shell. Session invalidation is the
/// correctness boundary; this additional exact-token cleanup stops/discards
/// shell-owned workers and cached computations immediately rather than waiting
/// for their stale results to be rejected at a later commit boundary.
fn reconcile_backend_after_authoritative_edit(
    session: &SessionState,
    backend: &mut ActiveBackendResource,
    invalidation: &AuthoritativeEditInvalidation,
) -> Option<(PendingManualBondReanalysis, bool)> {
    if let Some(invalidated) = invalidation.invalidated_calculation() {
        discard_invalidated_verlet_work_exact(backend, invalidated);
    }
    cancel_stale_active_backend_work(session, backend);
    cancel_stale_manual_reanalysis_after_authoritative_change(session, backend)
}

/// Shared deletion execution boundary. The domain command is planned and
/// validated before any mutation; only after `SessionState::apply_command`
/// succeeds are dirty state, notices, focus reconciliation, and shell-owned
/// backend invalidation cleanup applied.
fn execute_authoritative_deletion(
    session: &mut SessionState,
    focus_model: &mut FocusModel,
    state: &mut ShellUiState,
    backend: &mut ActiveBackendResource,
    command: DomainCommand,
    success_notice: impl FnOnce() -> String,
    failure_notice: impl FnOnce(&crate::domain::DomainError) -> String,
) -> bool {
    match session.apply_command(command) {
        Ok(edit_outcome) => {
            let invalidation = edit_outcome.calculation_invalidation().clone();
            let manual_reanalysis =
                reconcile_backend_after_authoritative_edit(session, backend, &invalidation);
            state.scene_dirty = true;
            state.control_notice = Some(success_notice());
            if let Some((pending, cancellation_requested)) = manual_reanalysis {
                state.manual_bond_reanalysis_terminal_notice = None;
                state.analysis_notice = Some(manual_reanalysis_superseded_notice(
                    pending,
                    cancellation_requested,
                ));
            }
            let graph = graph_snapshot_from_session(session);
            focus_model.reconcile(&graph);
            true
        }
        Err(error) => {
            state.control_notice = Some(failure_notice(&error));
            false
        }
    }
}

/// Applies focused single-atom or connected-component deletion through one
/// validated domain command. A molecule deletion is never expanded into a loop
/// of independent single-atom history entries.
fn delete_focused_target_with_notice(
    session: &mut SessionState,
    focus_model: &mut FocusModel,
    state: &mut ShellUiState,
    backend: &mut ActiveBackendResource,
    target: FocusedDeletionTarget,
) -> bool {
    match target {
        FocusedDeletionTarget::Atom { atom_id } => execute_authoritative_deletion(
            session,
            focus_model,
            state,
            backend,
            DomainCommand::delete_atom(atom_id, MultiplicitySelection::AutomaticLowestValid),
            || {
                tr_args(
                    "app-atom-delete-deleted-resulting-total-multiplicity-used-automatic-lowest-valid",
                    &crate::i18n_args!("atom-id" => (atom_id).to_string()),
                )
            },
            |error| {
                tr_args(
                    "app-atom-delete-could-delete",
                    &crate::i18n_args!("atom-id" => (atom_id).to_string(), "error" => (error).to_string()),
                )
            },
        ),
        FocusedDeletionTarget::Molecule { atom_ids } => {
            let atom_count = atom_ids.len();
            execute_authoritative_deletion(
                session,
                focus_model,
                state,
                backend,
                DomainCommand::delete_atoms(atom_ids, MultiplicitySelection::AutomaticLowestValid),
                || {
                    tr_args(
                        "app-molecule-delete-deleted-resulting-total-multiplicity-used-automatic-lowest-valid",
                        &crate::i18n_args!("atom-count" => atom_count.to_string()),
                    )
                },
                |error| {
                    tr_args(
                        "app-molecule-delete-could-delete",
                        &crate::i18n_args!("error" => (error).to_string()),
                    )
                },
            )
        }
    }
}

/// Clears the complete scene as one atomic multi-atom deletion. The caller's
/// confirmation dialog is mandatory UI policy; this helper still validates the
/// live preconditions at execution time so a stale confirmation cannot mutate
/// a scene that has become empty or enter a placement-interaction conflict.
fn clear_authoritative_scene_with_notice(
    session: &mut SessionState,
    focus_model: &mut FocusModel,
    state: &mut ShellUiState,
    backend: &mut ActiveBackendResource,
    placement_active: bool,
) -> bool {
    if placement_active {
        state.control_notice = Some(tr("app-scene-clear-unavailable-placement-active").to_owned());
        return false;
    }
    let atom_ids = session
        .scene()
        .atoms()
        .map(|atom| atom.id())
        .collect::<Vec<_>>();
    if atom_ids.is_empty() {
        state.control_notice = Some(tr("app-scene-clear-scene-already-empty").to_owned());
        return false;
    }
    let atom_count = atom_ids.len();
    execute_authoritative_deletion(
        session,
        focus_model,
        state,
        backend,
        DomainCommand::delete_atoms(atom_ids, MultiplicitySelection::AutomaticLowestValid),
        || {
            tr_args(
                "app-scene-clear-cleared-resulting-total-multiplicity-used-automatic-lowest-valid",
                &crate::i18n_args!("atom-count" => atom_count.to_string()),
            )
        },
        |error| {
            tr_args(
                "app-scene-clear-could-not-clear",
                &crate::i18n_args!("error" => (error).to_string()),
            )
        },
    )
}

// The undo/redo enabled gate and disabled-reason wording are owned by the
// tested presentation helpers `undo_redo_control_enabled` and
// `undo_redo_disabled_explanation` in `presentation::ui_common`, imported at
// the top of this file, so the bottom bar, the context menu and the keyboard
// shortcut cannot drift apart.

fn apply_undo_or_redo(
    session: &mut crate::session::SessionState,
    focus: &mut FocusModel,
    state: &mut ShellUiState,
    redo: bool,
) {
    let result = if redo { session.redo() } else { session.undo() };
    match result {
        Ok(_) => {
            state.scene_dirty = true;
            state.control_notice = Some(if redo {
                tr("app-undo-redo-redid-authoritative-edit-simulation-time-rewound").to_owned()
            } else {
                tr("app-undo-redo-undid-latest-authoritative-edit-simulation-time-rewound")
                    .to_owned()
            });
            let graph = graph_snapshot_from_session(session);
            focus.reconcile(&graph);
        }
        Err(error) => {
            state.control_notice = Some(tr_args(
                "app-undo-redo-failed",
                &crate::i18n_args!("value" => (if redo { tr("app-redo-label") } else { tr("app-undo-label") }).to_string(), "error" => (error).to_string()),
            ));
        }
    }
}

fn set_bond_thresholds(
    session: &mut crate::session::SessionState,
    state: &mut ShellUiState,
    quantum_formation: f64,
    quantum_removal: f64,
    distance_formation: f64,
    distance_removal: f64,
) {
    let thresholds = BondOrder::new(quantum_formation).and_then(|quantum_formation_order| {
        BondOrder::new(quantum_removal).and_then(|quantum_removal_order| {
            UnitlessRatio::new(distance_formation).and_then(|distance_formation_ratio| {
                UnitlessRatio::new(distance_removal).and_then(|distance_removal_ratio| {
                    crate::domain::BondAnalysisThresholds::new(
                        quantum_formation_order,
                        quantum_removal_order,
                        distance_formation_ratio,
                        distance_removal_ratio,
                    )
                })
            })
        })
    });
    match thresholds {
        Ok(thresholds) => {
            if session.set_bond_analysis_thresholds(thresholds) {
                state.scene_dirty = true;
                state.analysis_notice = Some(
                    tr("app-bond-thresholds-connectivity-hysteresis-thresholds-changed-derived-connectivity-will")
                        .to_owned(),
                );
            }
        }
        Err(error) => {
            state.analysis_notice = Some(tr_args(
                "app-bond-thresholds-connectivity-thresholds-rejected-quantum-removal-must-below",
                &crate::i18n_args!("error" => (error).to_string()),
            ));
        }
    }
}

fn bond_threshold_controls(
    ui: &mut egui::Ui,
    session: &mut crate::session::SessionState,
    state: &mut ShellUiState,
) {
    let thresholds = session.bond_analysis_thresholds();
    ui.label(tr("app-bond-thresholds-thresholds"));
    let mut quantum_formation = thresholds.quantum_formation_order().value();
    let quantum_formation_label = ui.label(tr("app-bond-thresholds-quantum-formation"));
    if ui
        .add(egui::DragValue::new(&mut quantum_formation).speed(0.01))
        .labelled_by(quantum_formation_label.id)
        .on_hover_text(tr("app-bond-thresholds-quantum-analysis-formation-threshold-backend-derived-bond-order-candidate-must"))
        .changed()
    {
        set_bond_thresholds(
            session,
            state,
            quantum_formation,
            thresholds.quantum_removal_order().value(),
            thresholds.distance_formation_ratio().value(),
            thresholds.distance_removal_ratio().value(),
        );
    }
    let mut quantum_removal = thresholds.quantum_removal_order().value();
    let quantum_removal_label = ui.label(tr("app-bond-thresholds-quantum-removal"));
    if ui
        .add(egui::DragValue::new(&mut quantum_removal).speed(0.01))
        .labelled_by(quantum_removal_label.id)
        .on_hover_text(tr("app-bond-thresholds-quantum-analysis-removal-threshold-cached-quantum-connection-removed"))
        .changed()
    {
        set_bond_thresholds(
            session,
            state,
            thresholds.quantum_formation_order().value(),
            quantum_removal,
            thresholds.distance_formation_ratio().value(),
            thresholds.distance_removal_ratio().value(),
        );
    }
    let mut distance_formation = thresholds.distance_formation_ratio().value();
    let distance_formation_label = ui.label(tr("app-bond-thresholds-distance-formation"));
    if ui
        .add(egui::DragValue::new(&mut distance_formation).speed(0.01))
        .labelled_by(distance_formation_label.id)
        .on_hover_text(tr("app-bond-thresholds-distance-fallback-formation-threshold-multiple-summed-sourced-covalent"))
        .changed()
    {
        set_bond_thresholds(
            session,
            state,
            thresholds.quantum_formation_order().value(),
            thresholds.quantum_removal_order().value(),
            distance_formation,
            thresholds.distance_removal_ratio().value(),
        );
    }
    let mut distance_removal = thresholds.distance_removal_ratio().value();
    let distance_removal_label = ui.label(tr("app-bond-thresholds-distance-removal"));
    if ui
        .add(egui::DragValue::new(&mut distance_removal).speed(0.01))
        .labelled_by(distance_removal_label.id)
        .on_hover_text(tr("app-bond-thresholds-distance-fallback-removal-threshold-larger-multiple-summed-sourced"))
        .changed()
    {
        set_bond_thresholds(
            session,
            state,
            thresholds.quantum_formation_order().value(),
            thresholds.quantum_removal_order().value(),
            thresholds.distance_formation_ratio().value(),
            distance_removal,
        );
    }
}

fn kinetic_temperature_inputs(
    scene: &ChemicalScene,
) -> Result<Vec<KineticTemperatureAtomInput>, String> {
    let mut inputs = Vec::with_capacity(scene.atom_count());
    for atom in scene.atoms() {
        let z = u8::try_from(atom.species().z()).map_err(|_| {
            tr_args(
                "app-kinetic-temperature-atomic-number-outside-packaged-element-table-range",
                &crate::i18n_args!("value" => (atom.species().z()).to_string()),
            )
        })?;
        let mass_number = u16::try_from(atom.species().mass_number()).map_err(|_| {
            tr_args(
                "app-kinetic-temperature-mass-number-outside-packaged-isotope-table-range",
                &crate::i18n_args!("value" => (atom.species().mass_number()).to_string()),
            )
        })?;
        let isotope = isotope_by_mass_number(z, mass_number)
            .ok_or_else(|| tr_args("app-kinetic-temperature-packaged-ame2020-row-exists-z", &crate::i18n_args!("z" => (z).to_string(), "mass-number" => (mass_number).to_string())))?;
        let mass = AtomicMass::new(isotope.atomic_mass.mass_u).map_err(|error| {
            tr_args("app-kinetic-temperature-packaged-neutral-atomic-mass-z-invalid", &crate::i18n_args!("z" => (z).to_string(), "mass-number" => (mass_number).to_string(), "error" => (error).to_string()))
        })?;
        inputs.push(KineticTemperatureAtomInput::from_atom_record(atom, mass));
    }
    Ok(inputs)
}

fn kinetic_temperature_lines(scene: &ChemicalScene) -> Vec<String> {
    if scene.atom_count() == 0 {
        return vec![
            tr("app-kinetic-temperature-instantaneous-kinetic-temperature-unavailable-scene-empty")
                .to_owned(),
        ];
    }
    let inputs = match kinetic_temperature_inputs(scene) {
        Ok(inputs) => inputs,
        Err(error) => {
            return vec![tr_args(
                "app-kinetic-temperature-instantaneous-kinetic-temperature-unavailable-sourced-neutral-isotope",
                &crate::i18n_args!("error" => (error).to_string()),
            )];
        }
    };

    let mut lines = Vec::new();
    match instantaneous_kinetic_temperature(&inputs, CenterOfMassMotion::Include) {
        Ok(diagnostics) => lines.push(tr_args("app-kinetic-temperature-instantaneous-kinetic-incl-com-cartesian-dof", &crate::i18n_args!("value" => format!("{:.3}", diagnostics.temperature_kelvin()), "value-2" => (diagnostics.degrees_of_freedom()).to_string()))),
        Err(error) => lines.push(tr_args("app-kinetic-temperature-instantaneous-kinetic-incl-com-unavailable", &crate::i18n_args!("error" => (error).to_string()))),
    }
    if scene.atom_count() >= 2 {
        match instantaneous_kinetic_temperature(&inputs, CenterOfMassMotion::Subtract) {
            Ok(diagnostics) => lines.push(tr_args("app-kinetic-temperature-com-subtracted-kinetic-cartesian-dof", &crate::i18n_args!("value" => format!("{:.3}", diagnostics.temperature_kelvin()), "value-2" => (diagnostics.degrees_of_freedom()).to_string()))),
            Err(error) => lines.push(tr_args("app-kinetic-temperature-com-subtracted-kinetic-unavailable", &crate::i18n_args!("error" => (error).to_string()))),
        }
    } else {
        lines.push(
            tr("app-kinetic-temperature-com-subtracted-kinetic-unavailable-one-atom-degrees-freedom")
                .to_owned(),
        );
    }
    lines
}

fn thermostat_controls(
    ui: &mut egui::Ui,
    session: &mut crate::session::SessionState,
    state: &mut ShellUiState,
) {
    ui.separator();
    ui.label(tr("app-thermostat-thermostat"));
    let current = session.thermostat();
    let mut enabled = !current.is_off();
    if ui
        .checkbox(&mut enabled, tr("app-thermostat-langevin"))
        .on_hover_text(tr("app-thermostat-enables-exact-dt-vv-dt-dt-langevin"))
        .changed()
    {
        let replacement = if enabled {
            ThermostatSettings::Langevin(current.langevin().unwrap_or_default())
        } else {
            ThermostatSettings::Off
        };
        if replacement != current {
            session.set_thermostat(replacement);
            state.scene_dirty = true;
        }
    }

    if let Some(settings) = session.thermostat().langevin() {
        ui.horizontal(|ui| {
            let temperature_label = ui.label(tr("app-thermostat-target-temperature"));
            let mut temperature = settings.target_temperature().as_f64();
            if ui
                .add(
                    egui::DragValue::new(&mut temperature)
                        .speed(1.0)
                        .suffix(" K"),
                )
                .labelled_by(temperature_label.id)
                .on_hover_text(tr("app-thermostat-target-langevin-temperature-kelvin-parameterizes-exact-ornstein-uhlenbeck"))
                .changed()
            {
                match Kelvin::new(temperature) {
                    Ok(temperature) => {
                        session.set_thermostat(ThermostatSettings::Langevin(LangevinSettings::new(
                            temperature,
                            settings.friction(),
                        )));
                        state.scene_dirty = true;
                    }
                    Err(error) => {
                        state.control_notice =
                            Some(tr_args("app-thermostat-langevin-temperature-rejected", &crate::i18n_args!("error" => (error).to_string())));
                    }
                }
            }
        });

        ui.horizontal(|ui| {
            let friction_label = ui.label(tr("app-thermostat-friction"));
            let mut friction = settings.friction().as_per_ps();
            if ui
                .add(
                    egui::DragValue::new(&mut friction)
                        .speed(0.05)
                        .suffix(" ps⁻¹"),
                )
                .labelled_by(friction_label.id)
                .on_hover_text(tr("app-thermostat-langevin-friction-inverse-picoseconds-parameterizes-exact-ornstein-uhlenbeck"))
                .changed()
            {
                match Friction::from_per_ps(friction) {
                    Ok(friction) => {
                        session.set_thermostat(ThermostatSettings::Langevin(LangevinSettings::new(
                            settings.target_temperature(),
                            friction,
                        )));
                        state.scene_dirty = true;
                    }
                    Err(error) => {
                        state.control_notice =
                            Some(tr_args("app-thermostat-langevin-friction-rejected", &crate::i18n_args!("error" => (error).to_string())));
                    }
                }
            }
        });
        ui.label(tr("app-thermostat-langevin-active-exact-dt-vv-dt-dt"));
    } else {
        ui.label(tr("app-thermostat-off-state"));
    }
    for line in kinetic_temperature_lines(session.scene()) {
        ui.label(line);
    }
    ui.label(tr("app-thermostat-kinetic-temperatures-instantaneous-finite-system-mechanical-diagnostics-thermodynamic"));
}

fn request_menu_focus_if_pending(
    response: &egui::Response,
    enabled: bool,
    focus_request_pending: &mut bool,
) {
    if *focus_request_pending && enabled {
        response.request_focus();
        *focus_request_pending = false;
    }
}

fn wrapped_label(ui: &mut egui::Ui, text: impl Into<egui::WidgetText>) -> egui::Response {
    ui.add(egui::Label::new(text).wrap())
}

fn show_live_notice(ui: &mut egui::Ui, notice: &str) {
    let response = wrapped_label(ui, notice);
    let _ = ui.ctx().accesskit_node_builder(response.id, |node| {
        node.set_live(egui::accesskit::Live::Polite);
        node.set_live_atomic();
    });
}

fn force_availability_status_text(availability: &ForceCalculationAvailability) -> String {
    match availability {
        ForceCalculationAvailability::NoValidatedBackend => {
            tr("app-force-availability-validated-quantum-chemistry-backend-configured-so-force-calculation").to_owned()
        }
        ForceCalculationAvailability::Unavailable { explanation }
        | ForceCalculationAvailability::Available {
            description: explanation,
        } => explanation.clone(),
    }
}

fn calculation_detail_text_without_diagnostic_tail(
    calculation_status: &CalculationStatus,
    held_failure_parts: Option<&crate::presentation::backend_feedback::BackendFailureMessageParts>,
) -> String {
    match calculation_status {
        CalculationStatus::Idle => {
            tr("app-calculation-detail-calculation-status-idle-calculation-attempt-active-oldest")
                .to_owned()
        }
        CalculationStatus::Pending { token, step } => tr_args(
            "app-calculation-detail-calculation-status-pending-step-calculated-attempt-nonce",
            &crate::i18n_args!("value" => (step.sequence()).to_string(), "value-2" => (token.nonce()).to_string(), "value-3" => (token.authoritative_generation()).to_string()),
        ),
        CalculationStatus::ReadyToIntegrate {
            token,
            step,
            force_count,
        } => tr_args(
            "app-calculation-detail-calculation-status-ready-integrate-step-has-backend-computed",
            &crate::i18n_args!("value" => (step.sequence()).to_string(), "value-2" => (force_count).to_string(), "value-3" => (token.nonce()).to_string()),
        ),
        CalculationStatus::Held { token, step, .. } => tr_args(
            "app-calculation-detail-calculation-status-held-failure-step-held-attempt",
            &crate::i18n_args!("value" => (step.sequence()).to_string(), "value-2" => (held_failure_parts
                .map(|parts| parts.primary())
                .map(str::to_owned)
                .unwrap_or_else(|| tr("app-calculation-detail-backend-calculation-failure"))).to_string(), "value-3" => (token.nonce()).to_string()),
        ),
    }
}

/// Compact always-visible playback, editing-history, scheduling-input, time,
/// and achieved-rate controls. These are the essential controls retained in
/// the bottom bar; less frequent model/display/file/backend controls live in
/// explicit disclosures below rather than being mixed into this row.
fn show_playback_time_controls(
    ui: &mut egui::Ui,
    session: &mut SessionState,
    focus: &mut FocusModel,
    state: &mut ShellUiState,
    control_bar_model: &ControlBarModel,
) {
    ui.horizontal_wrapped(|ui| {
        let playback = session.controller().playback_state();
        // Playback/resume and single-step enablement plus their disabled
        // reasons are computed by the tested presentation control-bar model so
        // the live controls cannot drift from the library policy. In particular
        // the model requires explicit force availability for the current scene
        // before single-step is enabled, not merely paused unheld playback:
        // requesting a step that cannot be calculated honestly would produce a
        // guaranteed failure hold.
        let playback_label = match playback {
            PlaybackState::Running => tr("app-bottom-pause-label"),
            PlaybackState::Paused => tr("app-bottom-run-label"),
            PlaybackState::SingleStep => tr("app-bottom-pause-after-step-label"),
        };
        let resume_available = matches!(playback, PlaybackState::Paused);
        let playback_response = ui
            .add_enabled(
                !resume_available || control_bar_model.resume_enabled,
                egui::Button::new(playback_label),
            )
            .on_hover_text(tr("app-playback-toggles-continuous-playback-real-simulation-controller-non-empty"));
        if resume_available && !control_bar_model.resume_enabled {
            playback_response
                .clone()
                .on_disabled_hover_text(&control_bar_model.resume_explanation);
        }
        if playback_response.clicked() {
            match playback {
                PlaybackState::Running | PlaybackState::SingleStep => {
                    session.controller_mut().pause();
                    state.control_notice = None;
                }
                PlaybackState::Paused => match session.controller_mut().resume() {
                    Ok(()) => state.control_notice = None,
                    Err(error) => {
                        state.control_notice = Some(tr_args("app-playback-cannot-resume-resolve-retry-held-calculation-first", &crate::i18n_args!("error" => (error).to_string())));
                    }
                },
            }
        }

        let simulation_time_fs = session.controller().simulation_time().as_f64();
        let undo_history_available = session.scene().can_undo();
        if ui
            .add_enabled(
                undo_redo_control_enabled(undo_history_available, simulation_time_fs),
                egui::Button::new(tr("app-undo-label")),
            )
            .on_hover_text(tr("app-playback-undo-reapplies-inverse-latest-stored-authoritative-edit"))
            .on_disabled_hover_text(undo_redo_disabled_explanation(
                undo_history_available,
                simulation_time_fs,
                false,
            ))
            .clicked()
        {
            apply_undo_or_redo(session, focus, state, false);
        }
        let redo_history_available = session.scene().can_redo();
        if ui
            .add_enabled(
                undo_redo_control_enabled(redo_history_available, simulation_time_fs),
                egui::Button::new(tr("app-redo-label")),
            )
            .on_hover_text(tr("app-playback-redo-reapplies-stored-forward-edit-new-validated"))
            .on_disabled_hover_text(undo_redo_disabled_explanation(
                redo_history_available,
                simulation_time_fs,
                true,
            ))
            .clicked()
        {
            apply_undo_or_redo(session, focus, state, true);
        }

        let single_step_hover = tr_args("app-playback-failure-held-honestly-forces-fabricated", &crate::i18n_args!("value" => (control_bar_model.single_step_explanation).to_string()));
        if ui
            .add_enabled(
                control_bar_model.single_step_enabled,
                egui::Button::new(tr("app-single-step-label")),
            )
            .on_hover_text(single_step_hover)
            .on_disabled_hover_text(&control_bar_model.single_step_explanation)
            .clicked()
        {
            match session.controller_mut().request_single_step() {
                Ok(step) => {
                    state.control_notice = Some(tr_args("app-playback-single-step-requested-ordered-step-will-commit-validated", &crate::i18n_args!("value" => (step.sequence()).to_string())));
                }
                Err(error) => {
                    state.control_notice =
                        Some(tr_args("app-playback-single-step-request-rejected", &crate::i18n_args!("error" => (error).to_string())));
                }
            }
        }

        let speed_label = ui.label(tr("app-speed-label"));
        let mut requested_speed = session.controller().requested_speed().as_f64();
        if ui
            .add(
                egui::DragValue::new(&mut requested_speed)
                    .speed(0.1)
                    .range(0.01..=1000.0)
                    .suffix("×"),
            )
            .labelled_by(speed_label.id)
            .on_hover_text(tr("app-playback-requested-simulation-speed-ratio-scheduling-request-achieved"))
            .changed()
        {
            match session
                .controller_mut()
                .set_requested_speed_ratio(requested_speed)
            {
                Ok(()) => state.scene_dirty = true,
                Err(error) => {
                    state.control_notice = Some(tr_args("app-playback-requested-speed-rejected", &crate::i18n_args!("error" => (error).to_string())));
                }
            }
        }

        let timestep_label = ui.label(tr("app-timestep-label"));
        let mut timestep_fs = session.controller().timestep().as_femtoseconds();
        if ui
            .add(
                egui::DragValue::new(&mut timestep_fs)
                    .speed(0.01)
                    .range(0.001..=100.0)
                    .suffix(" fs"),
            )
            .labelled_by(timestep_label.id)
            .on_hover_text(tr("app-playback-fixed-integration-timestep-femtoseconds-configuration-input-validated"))
            .changed()
        {
            match session.controller_mut().set_timestep_fs(timestep_fs) {
                Ok(()) => state.scene_dirty = true,
                Err(error) => {
                    state.control_notice = Some(tr_args("app-playback-timestep-rejected", &crate::i18n_args!("error" => (error).to_string())));
                }
            }
        }

        ui.separator();
        ui.label(tr_args("app-playback-simulated-time-fs", &crate::i18n_args!("value" => format!("{:.3}", session.controller().simulation_time().as_f64()))));
        let achieved_text = match session
            .controller()
            .achieved_speed()
            .simulated_time_per_wall_time()
        {
            Some(ratio) => tr_args("app-playback-achieved", &crate::i18n_args!("ratio" => format!("{:.2}", ratio))),
            None => tr("app-playback-achieved-yet-measured").to_owned(),
        };
        ui.label(achieved_text);
        if ui
            .small_button(tr("app-playback-reset-measurement"))
            .on_hover_text(tr("app-playback-resets-cumulative-achieved-speed-measurement-bookkeeping-real-controller"))
            .clicked()
        {
            session.controller_mut().reset_achieved_speed_measurement();
            state.control_notice = Some(
                tr("app-playback-achieved-speed-measurement-reset-simulation-time-ordered-work")
                    .to_owned(),
            );
        }
    });
}

/// Concise calculation/backlog status and recovery actions. Read-only lifecycle
/// detail and exact backlog arithmetic are behind the explicit details menu so
/// ordinary playback does not allocate bottom-bar height to diagnostics.
fn show_calculation_and_backlog_status(
    ui: &mut egui::Ui,
    session: &mut SessionState,
    state: &mut ShellUiState,
    backend: &mut ActiveBackendResource,
    control_bar_model: &ControlBarModel,
    force_availability: &ForceCalculationAvailability,
) {
    let calculation_status = session.controller().calculation_status();
    let held_failure_parts = match &calculation_status {
        CalculationStatus::Held { failure, .. } => {
            Some(split_backend_failure_message(failure.message()))
        }
        _ => None,
    };
    let calculation_text = match &calculation_status {
        CalculationStatus::Idle => {
            let queued = session.controller().uncommitted_step_count();
            if queued == 0 {
                tr("app-calculation-backlog-calculation-none-pending").to_owned()
            } else {
                tr_args(
                    "app-calculation-backlog-calculation-idle-step-queued",
                    &crate::i18n_args!("queued" => (queued).to_string()),
                )
            }
        }
        CalculationStatus::Pending { step, .. } => tr_args(
            "app-calculation-backlog-calculation-pending-step",
            &crate::i18n_args!("value" => (step.sequence()).to_string()),
        ),
        CalculationStatus::ReadyToIntegrate { step, .. } => tr_args(
            "app-calculation-backlog-calculation-ready-integrate-step",
            &crate::i18n_args!("value" => (step.sequence()).to_string()),
        ),
        CalculationStatus::Held { .. } => tr_args(
            "app-calculation-backlog-held-primary",
            &crate::i18n_args!(
                "primary" => held_failure_parts
                    .as_ref()
                    .expect("held failure parts exist for held status")
                    .primary(),
            ),
        ),
    };
    let calculation_is_held = matches!(calculation_status, CalculationStatus::Held { .. });

    ui.horizontal_wrapped(|ui| {
        if calculation_is_held {
            show_live_notice(ui, &calculation_text);
        } else {
            ui.label(&calculation_text);
        }


        if let CalculationStatus::Pending { token, step } = calculation_status.clone()
            && ui
                .button(tr("app-calculation-backlog-cancel-pending-calculation"))
                .on_hover_text(tr("app-calculation-backlog-requests-cooperative-cancellation-in-flight-backend-attempt-real"))
                .clicked()
        {
            let cancellation_requested = backend
                .runtime_mut()
                .is_some_and(|runtime| runtime.cancel_active_token(token));
            state.control_notice = Some(if cancellation_requested {
                tr_args("app-calculation-backlog-cooperative-cancellation-requested-calculation-attempt-step-attempt", &crate::i18n_args!("value" => (step.sequence()).to_string(), "value-2" => (token.nonce()).to_string()))
            } else {
                tr_args("app-calculation-backlog-matching-active-backend-worker-exists-pending-calculation", &crate::i18n_args!("value" => (step.sequence()).to_string(), "value-2" => (token.nonce()).to_string()))
            });
        }
        if calculation_is_held
            && ui
                .button(tr("app-calculation-backlog-release-held-step"))
                .on_hover_text(tr("app-calculation-backlog-clears-failed-calculation-hold-skipping-queued-step-so"))
                .clicked()
        {
            match session.controller_mut().retry_held_step() {
                Ok(step) => {
                    state.control_notice = Some(tr_args("app-calculation-backlog-released-held-step-step-remains-queued-playback", &crate::i18n_args!("value" => (step.sequence()).to_string())));
                }
                Err(error) => {
                    state.control_notice = Some(tr_args("app-calculation-backlog-could-release-held-step", &crate::i18n_args!("error" => (error).to_string())));
                }
            }
        }

        ui.separator();
        ui.label(tr_args("app-calculation-backlog-accepted-queue-maximum", &crate::i18n_args!("value" => (ordered_step_count_text(control_bar_model.uncommitted_step_count)).to_string(), "value-2" => (control_bar_model.backlog_capacity).to_string())));
        ui.menu_button(tr("app-calculation-backlog-calculation-backlog-details"), |ui| {
            ui.set_max_width(560.0);
            wrapped_label(
                ui,
                tr_args("app-calculation-backlog-force-calculation-availability", &crate::i18n_args!("value" => (force_availability_status_text(force_availability)).to_string())),
            );
            wrapped_label(
                ui,
                calculation_detail_text_without_diagnostic_tail(
                    &calculation_status,
                    held_failure_parts.as_ref(),
                ),
            );
            if calculation_is_held
                && held_failure_parts
                    .as_ref()
                    .and_then(|parts| parts.technical_details())
                    .is_some()
            {
                ui.label(tr("app-solver-details-below"));
            }
            ui.separator();
            ui.label(tr_args("app-calculation-backlog-accepted-ordered-queue-maximum-step-equivalents", &crate::i18n_args!("value" => (control_bar_model.uncommitted_step_count).to_string(), "value-2" => (control_bar_model.backlog_capacity).to_string())));
            ui.label(tr_args("app-calculation-backlog-fractional-accumulator-remainder-fs", &crate::i18n_args!("value" => format!("{:.6}", control_bar_model.accumulator_remainder_fs))));
            if state.rejected_simulation_fs_total != 0.0 {
                wrapped_label(
                    ui,
                    exact_rejected_simulation_time_detail_text(
                        state.rejected_simulation_fs_total,
                    ),
                );
            } else {
                ui.label(tr("app-calculation-backlog-rejected-requested-simulation-time-has-accumulated-session"));
            }
            wrapped_label(
                ui,
                tr("app-calculation-backlog-queued-step-count-rejected-requested-femtoseconds-different-measures"),
            );
            ui.separator();
            if control_bar_model.oldest_work.is_empty() {
                ui.label(tr("app-calculation-backlog-oldest-ordered-uncommitted-work-none"));
            } else {
                ui.label(tr("app-calculation-backlog-oldest-ordered-uncommitted-work"));
                for step in &control_bar_model.oldest_work {
                    ui.label(format!("  {step}"));
                }
                if control_bar_model.uncommitted_step_count > control_bar_model.oldest_work.len() {
                    ui.small(tr_args("app-calculation-backlog-plus-additional-ordered-steps", &crate::i18n_args!("value" => (control_bar_model.uncommitted_step_count - control_bar_model.oldest_work.len()).to_string())));
                }
            }
        });
    });

    if let Some(details) = held_failure_parts
        .as_ref()
        .and_then(|parts| parts.technical_details())
    {
        egui::CollapsingHeader::new(tr("app-solver-show-more"))
            .id_salt("solver_error_details")
            .show(ui, |ui| {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    egui::ScrollArea::both().max_height(260.0).show(ui, |ui| {
                        ui.add(
                            egui::Label::new(egui::RichText::new(details).monospace())
                                .wrap_mode(egui::TextWrapMode::Extend),
                        );
                    });
                });
            });
    }
    if calculation_is_held {
        show_live_notice(ui, &held_failure_recovery_guidance());
    }
    if state.rejected_simulation_fs_total != 0.0 {
        wrapped_label(
            ui,
            rejected_backlog_explanation_text(
                state.rejected_simulation_fs_total,
                control_bar_model.uncommitted_step_count,
                control_bar_model.backlog_capacity,
            ),
        );
    }
}

fn show_bond_order_color_scale(ui: &mut egui::Ui) {
    ui.horizontal_wrapped(|ui| {
        ui.small(tr(
            "app-connectivity-display-bond-order-color-scale-low-high",
        ));
        for [red, green, blue] in BOND_ORDER_COLOR_BAND_RGBS {
            let (rect, _response) =
                ui.allocate_exact_size(egui::vec2(12.0, 10.0), egui::Sense::hover());
            ui.painter()
                .rect_filled(rect, 1.5, egui::Color32::from_rgb(red, green, blue));
            ui.painter().rect_stroke(
                rect,
                1.5,
                egui::Stroke::new(0.75_f32, egui::Color32::WHITE),
                egui::StrokeKind::Inside,
            );
        }
    });
}

/// Connectivity and display controls grouped away from essential playback.
/// The explanatory caveats remain adjacent to the controls they qualify;
/// state-dependent warnings that must not be hidden are rendered in the
/// always-visible notice area instead.
fn connectivity_display_controls(
    ui: &mut egui::Ui,
    session: &mut SessionState,
    state: &mut ShellUiState,
) {
    ui.horizontal_wrapped(|ui| {
        ui.label(tr("app-connectivity-display-connectivity"));
        let mut analysis_mode = session.bond_analysis_mode();
        if ui
            .selectable_value(
                &mut analysis_mode,
                BondAnalysisMode::DistanceFallback,
                tr("app-connectivity-display-distance-fallback-approximate"),
            )
            .on_hover_text(tr("app-connectivity-display-uses-current-geometry-plus-sourced-covalent-radii"))
            .changed()
            && session.set_bond_analysis_mode(analysis_mode)
        {
            state.scene_dirty = true;
        }
        if ui
            .selectable_value(
                &mut analysis_mode,
                BondAnalysisMode::Quantum,
                tr("app-connectivity-display-quantum-bond-orders"),
            )
            .on_hover_text(tr("app-connectivity-display-uses-bond-order-evidence-validated-backend-result-exactly"))
            .changed()
            && session.set_bond_analysis_mode(analysis_mode)
        {
            state.scene_dirty = true;
        }
        bond_threshold_controls(ui, session, state);
    });

    ui.horizontal_wrapped(|ui| {
        ui.checkbox(&mut state.show_bonds, tr("app-connectivity-display-show-derived-bonds"))
            .on_hover_text(tr("app-connectivity-display-shows-hides-current-derived-connectivity-cylinders-hiding"));
        ui.checkbox(&mut state.color_bonds, tr("app-connectivity-display-bond-colors"))
            .on_hover_text(tr("app-connectivity-display-colors-current-quantum-bonds-by-backend-reported-order"));
        ui.checkbox(&mut state.show_bond_orders, tr("app-connectivity-display-bond-order-labels"))
            .on_hover_text(tr("app-connectivity-display-draws-non-interactive-numeric-bond-order-labels-projected-bond-midpoints"));
        ui.checkbox(&mut state.show_atom_labels, tr("app-connectivity-display-atom-element-labels"))
            .on_hover_text(tr("app-connectivity-display-draws-non-interactive-element-symbol-labels-projected-atom-positions"));
        ui.add_enabled(false, egui::Checkbox::new(&mut state.show_charge_labels, tr("app-connectivity-display-charge-labels")))
            .on_disabled_hover_text(tr("app-connectivity-display-calculated-atomic-charges-part-integrated-backend-output"));
    });

    if state.color_bonds {
        wrapped_label(
            ui,
            tr("app-connectivity-display-connectivity-legend-bond-order-colors-show-approximate"),
        );
        show_bond_order_color_scale(ui);
    } else {
        wrapped_label(
            ui,
            tr(
                "app-connectivity-display-connectivity-legend-gray-cylinders-show-derived-approximate",
            ),
        );
    }
    show_element_legend(ui, session.scene());
}

/// Initial implicit input used when a gas-phase user explicitly chooses the
/// implicit-solvent environment. Water/ALPB is inside the pinned GBSA and ALPB
/// matrices, so the first command never depends on an invalid or free-text
/// placeholder. The hover/status copy names this default rather than hiding it.
const DEFAULT_UI_IMPLICIT_SOLVATION: ImplicitSolvation =
    ImplicitSolvation::new(ImplicitSolvationModel::Alpb, CanonicalSolvent::Water);
const IMPLICIT_SOLVATION_MODEL_CHOICES: [ImplicitSolvationModel; 2] =
    [ImplicitSolvationModel::Alpb, ImplicitSolvationModel::Gbsa];

/// Existing implicit input when present, otherwise the explicit UI default used
/// by the one-command gas-to-implicit selection. This helper is deliberately
/// pure so command construction cannot read or mutate any hidden solvent state.
fn implicit_solvation_ui_baseline(environment: SolvationEnvironment) -> ImplicitSolvation {
    environment
        .implicit_solvation()
        .unwrap_or(DEFAULT_UI_IMPLICIT_SOLVATION)
}

fn implicit_solvation_model_display_label(model: ImplicitSolvationModel) -> &'static str {
    match model {
        ImplicitSolvationModel::Alpb => "ALPB",
        ImplicitSolvationModel::Gbsa => "GBSA",
    }
}

/// UI-facing support predicate mirroring the exact backend validation matrix.
/// It is prevention/explanation only: backend adapters remain the authoritative
/// fail-closed validation boundary for the active implementation and version.
fn implicit_solvation_supported_by_backend_kind(
    model: ImplicitSolvationModel,
    solvent: CanonicalSolvent,
    backend_kind: BackendKind,
) -> bool {
    match backend_kind {
        BackendKind::Pyscf => false,
        BackendKind::Xtb | BackendKind::Tblite => match model {
            ImplicitSolvationModel::Alpb => canonical_solvent_is_gfn2_alpb_parameterized(solvent),
            ImplicitSolvationModel::Gbsa => canonical_solvent_is_gfn2_gbsa_parameterized(solvent),
        },
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SolvationSupportRejection {
    BackendLacksXtbFamilyImplicitSolvation {
        backend: BackendKind,
        model: ImplicitSolvationModel,
        solvent: CanonicalSolvent,
    },
    XtbFamilyCombinationNotParameterized {
        backend: BackendKind,
        model: ImplicitSolvationModel,
        solvent: CanonicalSolvent,
    },
}

/// Pure support decision for one typed candidate. Gas phase is valid input for
/// every backend family; implicit input is validated against the active backend
/// family without falling back to another environment.
fn solvation_support_rejection(
    environment: SolvationEnvironment,
    backend_kind: BackendKind,
) -> Option<SolvationSupportRejection> {
    let implicit = environment.implicit_solvation()?;
    let model = implicit.model();
    let solvent = implicit.solvent();
    if implicit_solvation_supported_by_backend_kind(model, solvent, backend_kind) {
        return None;
    }
    Some(if backend_kind == BackendKind::Pyscf {
        SolvationSupportRejection::BackendLacksXtbFamilyImplicitSolvation {
            backend: backend_kind,
            model,
            solvent,
        }
    } else {
        SolvationSupportRejection::XtbFamilyCombinationNotParameterized {
            backend: backend_kind,
            model,
            solvent,
        }
    })
}

fn solvation_support_rejection_text(rejection: SolvationSupportRejection) -> String {
    match rejection {
        SolvationSupportRejection::BackendLacksXtbFamilyImplicitSolvation {
            backend,
            model,
            solvent,
        } => tr_args(
            "app-solvation-support-rejection-backend-lacks-xtb-family",
            &crate::i18n_args!(
                "backend" => (backend.display_name()).to_string(),
                "model" => (model.identifier()).to_string(),
                "solvent" => (solvent.identifier()).to_string(),
            ),
        ),
        SolvationSupportRejection::XtbFamilyCombinationNotParameterized {
            backend,
            model,
            solvent,
        } => tr_args(
            "app-solvation-support-rejection-xtb-family-matrix",
            &crate::i18n_args!(
                "backend" => (backend.display_name()).to_string(),
                "model" => (model.identifier()).to_string(),
                "solvent" => (solvent.identifier()).to_string(),
                "gbsa-solvents" => GFN2_GBSA_SOLVENT_IDENTIFIERS,
            ),
        ),
    }
}

fn solvation_model_choice_text(
    model: ImplicitSolvationModel,
    solvent: CanonicalSolvent,
    backend_kind: BackendKind,
) -> String {
    let model_label = implicit_solvation_model_display_label(model);
    if backend_kind == BackendKind::Pyscf
        || implicit_solvation_supported_by_backend_kind(model, solvent, backend_kind)
    {
        model_label.to_owned()
    } else {
        tr_args(
            "app-solvation-model-choice-unsupported",
            &crate::i18n_args!(
                "model" => model_label,
                "solvent" => (solvent.identifier()).to_string(),
            ),
        )
    }
}

fn solvation_solvent_choice_text(
    model: ImplicitSolvationModel,
    solvent: CanonicalSolvent,
    backend_kind: BackendKind,
) -> String {
    if backend_kind == BackendKind::Pyscf
        || implicit_solvation_supported_by_backend_kind(model, solvent, backend_kind)
    {
        solvent.identifier().to_owned()
    } else {
        tr_args(
            "app-solvation-solvent-choice-unsupported",
            &crate::i18n_args!(
                "solvent" => (solvent.identifier()).to_string(),
                "model" => implicit_solvation_model_display_label(model),
            ),
        )
    }
}

fn implicit_solvation_live_status_text(
    implicit: ImplicitSolvation,
    backend_kind: BackendKind,
) -> String {
    let model = implicit_solvation_model_display_label(implicit.model());
    let solvent = implicit.solvent().identifier().to_string();
    if let Some(rejection) =
        solvation_support_rejection(SolvationEnvironment::Implicit(implicit), backend_kind)
    {
        tr_args(
            "app-solvation-live-unsupported",
            &crate::i18n_args!(
                "model" => model,
                "solvent" => solvent,
                "reason" => solvation_support_rejection_text(rejection),
            ),
        )
    } else {
        tr_args(
            "app-solvation-live-supported",
            &crate::i18n_args!(
                "model" => model,
                "solvent" => solvent,
                "backend" => (backend_kind.display_name()).to_string(),
            ),
        )
    }
}

/// Applies exactly one committed solvation selection through the session/domain
/// command boundary. The support check is a pre-application explanation and
/// prevention layer, not a replacement for backend validation; it never
/// normalizes an unsupported candidate to gas phase or another solvent.
fn apply_solvation_environment_selection(
    session: &mut SessionState,
    state: &mut ShellUiState,
    backend: &mut ActiveBackendResource,
    environment: SolvationEnvironment,
) -> bool {
    if environment == session.scene().solvation_environment() {
        state.control_notice = Some(tr("app-solvation-selection-already-active").to_owned());
        return false;
    }
    if let Some(rejection) = solvation_support_rejection(environment, backend.selected_kind) {
        state.control_notice = Some(tr_args(
            "app-solvation-selection-rejected-support",
            &crate::i18n_args!("reason" => solvation_support_rejection_text(rejection)),
        ));
        return false;
    }

    match session.apply_command(DomainCommand::set_solvation_environment(environment)) {
        Ok(edit_outcome) => {
            let invalidation = edit_outcome.calculation_invalidation().clone();
            let manual_reanalysis =
                reconcile_backend_after_authoritative_edit(session, backend, &invalidation);
            state.scene_dirty = true;
            state.control_notice = Some(match environment {
                SolvationEnvironment::GasPhase => tr("app-solvation-applied-gas-phase").to_owned(),
                SolvationEnvironment::Implicit(implicit) => tr_args(
                    "app-solvation-applied-implicit",
                    &crate::i18n_args!(
                        "model" => implicit_solvation_model_display_label(implicit.model()),
                        "solvent" => (implicit.solvent().identifier()).to_string(),
                    ),
                ),
            });
            if let Some((pending, cancellation_requested)) = manual_reanalysis {
                state.manual_bond_reanalysis_terminal_notice = None;
                state.analysis_notice = Some(manual_reanalysis_superseded_notice(
                    pending,
                    cancellation_requested,
                ));
            }
            true
        }
        Err(error) => {
            state.control_notice = Some(tr_args(
                "app-solvation-selection-rejected-domain",
                &crate::i18n_args!("error" => error.to_string()),
            ));
            false
        }
    }
}

/// Closed solvation input controls. Combo-box opening is purely presentational:
/// only the final click on a different closed enum choice constructs one typed
/// environment and sends it through `SessionState::apply_command` once.
fn solvation_environment_controls(
    ui: &mut egui::Ui,
    session: &mut SessionState,
    state: &mut ShellUiState,
    backend: &mut ActiveBackendResource,
) {
    let active_backend_kind = backend.selected_kind;
    let current_environment = session.scene().solvation_environment();
    let implicit_baseline = implicit_solvation_ui_baseline(current_environment);
    let implicit_backend_editable = active_backend_kind != BackendKind::Pyscf;
    let mut environment_selection = None;

    ui.horizontal_wrapped(|ui| {
        ui.label(tr("app-solvation-environment-label"))
            .on_hover_text(tr("app-solvation-environment-hover"));
        let gas_response = ui
            .radio(
                current_environment.is_gas_phase(),
                tr("app-solvation-gas-phase-choice"),
            )
            .on_hover_text(tr("app-solvation-gas-phase-choice-hover"));
        if gas_response.clicked() && !current_environment.is_gas_phase() {
            environment_selection = Some(SolvationEnvironment::GasPhase);
        }
        let implicit_response = ui
            .add_enabled(
                implicit_backend_editable,
                egui::RadioButton::new(
                    !current_environment.is_gas_phase(),
                    tr("app-solvation-implicit-choice"),
                ),
            )
            .on_hover_text(tr("app-solvation-implicit-choice-hover"));
        if !implicit_backend_editable {
            implicit_response
                .clone()
                .on_disabled_hover_text(tr("app-solvation-implicit-disabled-pyscf"));
        }
        if implicit_response.clicked()
            && current_environment.is_gas_phase()
            && implicit_backend_editable
        {
            environment_selection = Some(SolvationEnvironment::implicit(
                implicit_baseline.model(),
                implicit_baseline.solvent(),
            ));
        }
    });
    if let Some(environment) = environment_selection {
        apply_solvation_environment_selection(session, state, backend, environment);
    }

    let current_environment = session.scene().solvation_environment();
    if let Some(current_implicit) = current_environment.implicit_solvation() {
        let mut model_selection = None;
        ui.horizontal_wrapped(|ui| {
            ui.add_enabled_ui(implicit_backend_editable, |ui| {
                egui::ComboBox::from_label(tr("app-solvation-model-label"))
                    .selected_text(solvation_model_choice_text(
                        current_implicit.model(),
                        current_implicit.solvent(),
                        active_backend_kind,
                    ))
                    .show_ui(ui, |ui| {
                        for model in IMPLICIT_SOLVATION_MODEL_CHOICES {
                            let supported = implicit_solvation_supported_by_backend_kind(
                                model,
                                current_implicit.solvent(),
                                active_backend_kind,
                            );
                            let response = ui.add_enabled(
                                supported,
                                egui::Button::selectable(
                                    current_implicit.model() == model,
                                    solvation_model_choice_text(
                                        model,
                                        current_implicit.solvent(),
                                        active_backend_kind,
                                    ),
                                ),
                            );
                            if !supported {
                                let candidate = SolvationEnvironment::implicit(
                                    model,
                                    current_implicit.solvent(),
                                );
                                if let Some(rejection) =
                                    solvation_support_rejection(candidate, active_backend_kind)
                                {
                                    response.clone().on_disabled_hover_text(
                                        solvation_support_rejection_text(rejection),
                                    );
                                }
                            }
                            if response.clicked() && model != current_implicit.model() {
                                model_selection = Some(model);
                            }
                        }
                    });
            });
        });
        if let Some(model) = model_selection {
            apply_solvation_environment_selection(
                session,
                state,
                backend,
                SolvationEnvironment::implicit(model, current_implicit.solvent()),
            );
        }
    }

    let current_environment = session.scene().solvation_environment();
    if let Some(current_implicit) = current_environment.implicit_solvation() {
        let mut solvent_selection = None;
        ui.horizontal_wrapped(|ui| {
            ui.add_enabled_ui(implicit_backend_editable, |ui| {
                egui::ComboBox::from_label(tr("app-solvation-solvent-label"))
                    .selected_text(solvation_solvent_choice_text(
                        current_implicit.model(),
                        current_implicit.solvent(),
                        active_backend_kind,
                    ))
                    .show_ui(ui, |ui| {
                        for solvent in CanonicalSolvent::ALL {
                            let supported = implicit_solvation_supported_by_backend_kind(
                                current_implicit.model(),
                                solvent,
                                active_backend_kind,
                            );
                            let response = ui.add_enabled(
                                supported,
                                egui::Button::selectable(
                                    current_implicit.solvent() == solvent,
                                    solvation_solvent_choice_text(
                                        current_implicit.model(),
                                        solvent,
                                        active_backend_kind,
                                    ),
                                ),
                            );
                            if !supported {
                                let candidate = SolvationEnvironment::implicit(
                                    current_implicit.model(),
                                    solvent,
                                );
                                if let Some(rejection) =
                                    solvation_support_rejection(candidate, active_backend_kind)
                                {
                                    response.clone().on_disabled_hover_text(
                                        solvation_support_rejection_text(rejection),
                                    );
                                }
                            }
                            if response.clicked() && solvent != current_implicit.solvent() {
                                solvent_selection = Some(solvent);
                            }
                        }
                    });
            });
        });
        if let Some(solvent) = solvent_selection {
            apply_solvation_environment_selection(
                session,
                state,
                backend,
                SolvationEnvironment::implicit(current_implicit.model(), solvent),
            );
        }
    }

    wrapped_label(ui, tr("app-solvation-metadata-explanation"));
    match session.scene().solvation_environment() {
        SolvationEnvironment::GasPhase => {
            if implicit_backend_editable {
                wrapped_label(ui, tr("app-solvation-current-gas-phase"));
            } else {
                wrapped_label(ui, tr("app-solvation-current-gas-phase-pyscf"));
            }
        }
        SolvationEnvironment::Implicit(implicit) => {
            if let Some(rejection) = solvation_support_rejection(
                SolvationEnvironment::Implicit(implicit),
                active_backend_kind,
            ) {
                wrapped_label(
                    ui,
                    tr_args(
                        "app-solvation-current-unsupported",
                        &crate::i18n_args!(
                            "reason" => solvation_support_rejection_text(rejection),
                        ),
                    ),
                );
            } else {
                wrapped_label(
                    ui,
                    tr_args(
                        "app-solvation-current-supported",
                        &crate::i18n_args!(
                            "model" => implicit_solvation_model_display_label(implicit.model()),
                            "solvent" => (implicit.solvent().identifier()).to_string(),
                            "backend" => (active_backend_kind.display_name()).to_string(),
                        ),
                    ),
                );
            }
        }
    }
    wrapped_label(
        ui,
        tr_args(
            "app-solvation-support-matrix-explanation",
            &crate::i18n_args!("gbsa-solvents" => GFN2_GBSA_SOLVENT_IDENTIFIERS),
        ),
    );
}

/// Scene file, preferences, restart-fixed backend selection, and backend
/// provenance controls. These infrequently used controls retain their exact
/// path behavior, but long provenance text only occupies bottom-bar space while
/// this explicit section is expanded.
fn scene_preferences_backend_controls(
    ui: &mut egui::Ui,
    session: &mut SessionState,
    state: &mut ShellUiState,
    preferences_autosave: &mut PreferencesAutosaveState,
    backend: &mut ActiveBackendResource,
    backend_selection: &BackendSelectionResource,
    placement_active: bool,
) {
    ui.horizontal_wrapped(|ui| {
        let scene_path_label = ui.label(tr("app-scene-preferences-backend-scene-file"));
        ui.add(
            egui::TextEdit::singleline(&mut state.scene_path_text)
                .id_salt("scene_file_path")
                .desired_width(240.0),
        )
        .labelled_by(scene_path_label.id)
        .on_hover_text(tr("app-scene-preferences-backend-path-versioned-scene-json-file-typing-here"));
        if ui.button(tr("app-scene-preferences-backend-save-scene")).on_hover_text(tr("app-scene-preferences-backend-validates-atomically-writes-authoritative-scene-session-state")).clicked() {
            let path_text = state.scene_path_text.trim();
            if path_text.is_empty() {
                state.persistence_notice = Some(tr("app-scene-preferences-backend-enter-scene-file-path-saving").to_owned());
            } else {
                let path = PathBuf::from(path_text);
                let save_result = ensure_parent_directory(&path)
                    .and_then(|()| save_session(&path, session).map_err(|error| error.to_string()));
                state.persistence_notice = Some(match save_result {
                    Ok(()) => {
                        state.scene_dirty = false;
                        tr_args("app-scene-preferences-backend-saved-scene", &crate::i18n_args!("value" => (path.display()).to_string()))
                    }
                    Err(error) => {
                        tr_args("app-scene-preferences-backend-scene-saved-existing-file-preserved", &crate::i18n_args!("error" => (error).to_string()))
                    }
                });
            }
        }
        if ui.button(tr("app-scene-preferences-backend-load-scene")).on_hover_text(tr("app-scene-preferences-backend-validates-complete-scene-file-replacing-current-session")).clicked() {
            let path_text = state.scene_path_text.trim().to_owned();
            if path_text.is_empty() {
                state.persistence_notice = Some(tr("app-scene-preferences-backend-enter-scene-file-path-loading").to_owned());
            } else {
                let confirmed = !state.scene_dirty;
                state.pending_scene_load = Some(PendingSceneLoad {
                    path: path_text,
                    confirmed,
                });
                if !confirmed {
                    state.persistence_notice = Some(
                        tr("app-scene-preferences-backend-loading-requires-confirmation-current-scene-has-unsaved")
                            .to_owned(),
                    );
                }
            }
        }
        let clear_enabled = session.scene().atom_count() > 0 && !placement_active;
        let clear_button = ui
            .add_enabled(
                clear_enabled,
                egui::Button::new(tr("app-scene-clear-clear-scene")),
            )
            .on_hover_text(tr("app-scene-clear-deletes-all-atoms-one-undoable-edit-requires-confirmation"));
        if !clear_enabled {
            let reason = if placement_active {
                tr("app-scene-clear-unavailable-placement-active")
            } else {
                tr("app-scene-clear-scene-already-empty")
            };
            clear_button.clone().on_disabled_hover_text(reason);
        }
        if clear_button.clicked() {
            state.pending_scene_clear_confirmation = true;
            state.control_notice = Some(tr("app-scene-clear-confirmation-required").to_owned());
        }
    });

    ui.horizontal_wrapped(|ui| {
        let preferences_path_label = ui.label(tr("app-scene-preferences-backend-preferences"));
        ui.add(
            egui::TextEdit::singleline(&mut state.preferences_path_text)
                .id_salt("preferences_file_path")
                .desired_width(210.0),
        )
        .labelled_by(preferences_path_label.id)
        .on_hover_text(tr("app-scene-preferences-backend-path-separate-versioned-preferences-json-file-typing"));
        if ui.button(tr("app-scene-preferences-backend-save-prefs")).on_hover_text(tr("app-scene-preferences-backend-writes-panel-guidance-display-pending-backend-preferences-atomically")).clicked() {
            let path_text = state.preferences_path_text.trim().to_owned();
            if path_text.is_empty() {
                state.persistence_notice =
                    Some(tr("app-scene-preferences-backend-enter-preferences-file-path-saving").to_owned());
            } else {
                let path = PathBuf::from(path_text.as_str());
                state.persistence_notice = Some(match save_preferences_to_path(&path, &*state) {
                    Ok(()) => {
                        preferences_autosave.last_saved = Some(preferences_from_shell(&*state));
                        preferences_autosave.last_saved_path = Some(path_text.to_owned());
                        preferences_autosave.failed_attempt = None;
                        tr_args("app-scene-preferences-backend-saved-preferences", &crate::i18n_args!("value" => (path.display()).to_string()))
                    }
                    Err(error) => tr_args("app-scene-preferences-backend-preferences-saved-existing-file-preserved", &crate::i18n_args!("error" => (error).to_string())),
                });
            }
        }
        if ui.button(tr("app-scene-preferences-backend-load-prefs")).on_hover_text(tr("app-scene-preferences-backend-loads-validated-ui-display-backend-preferences-exact")).clicked() {
            let path_text = state.preferences_path_text.trim().to_owned();
            if path_text.is_empty() {
                state.persistence_notice =
                    Some(tr("app-scene-preferences-backend-enter-preferences-file-path-loading").to_owned());
            } else {
                let path = PathBuf::from(path_text.as_str());
                state.persistence_notice = Some(match load_preferences_from_path(&path, state) {
                    Ok(PreferencesLoadOutcome::Loaded { normalized_unsupported }) => {
                        preferences_autosave.last_saved = Some(preferences_from_shell(&*state));
                        preferences_autosave.last_saved_path = Some(path_text.to_owned());
                        preferences_autosave.failed_attempt = None;
                        let path_text = path.display().to_string();
                        if normalized_unsupported {
                            tr_args("app-preferences-loaded-normalized", &crate::i18n_args!("path" => path_text))
                        } else {
                            tr_args("app-preferences-loaded", &crate::i18n_args!("path" => path_text))
                        }
                    }
                    Ok(PreferencesLoadOutcome::Missing) => tr("app-scene-preferences-backend-preferences-file-does-exist-current-preferences-left").to_owned(),
                    Err(error) => tr_args("app-scene-preferences-backend-preferences-loaded-current-preferences-left-unchanged", &crate::i18n_args!("error" => (error).to_string())),
                });
            }
        }
    });

    ui.horizontal_wrapped(|ui| {
        ui.label(tr("app-scene-preferences-backend-quantum-backend-restart-required"))
            .on_hover_text(tr("app-scene-preferences-backend-pending-backend-choice-saved-preference-used-restarting"));
        for backend_kind in BackendKind::ALL {
            let response = ui.selectable_value(
                &mut state.pending_backend,
                backend_kind,
                backend_choice_label(backend_kind),
            );
            if backend_kind == BackendKind::Tblite {
                response.on_hover_text(tr(
                    "app-scene-preferences-backend-tblite-feature-differences-hover",
                ));
            } else {
                response.on_hover_text(tr("app-scene-preferences-backend-saved-pending-preference-applies-restart-selection-does"));
            }
        }
        let restart_enabled =
            backend_restart_action_enabled(state, backend_selection.active);
        let restart_button = ui
            .add_enabled(
                restart_enabled,
                egui::Button::new(tr("app-backend-restart-restart-application")),
            )
            .on_hover_text(tr("app-backend-restart-start-replacement-process-hover"));
        if !restart_enabled {
            restart_button.clone().on_disabled_hover_text(if state.package_busy {
                tr("package-busy")
            } else {
                tr("app-backend-restart-unavailable-pending-backend-matches-active")
            });
        }
        if restart_button.clicked() {
            open_backend_restart_confirmation(state, backend_selection.active);
        }
        ui.label(tr_args("app-scene-preferences-backend-pending-backend-next-restart", &crate::i18n_args!("value" => (state.pending_backend.display_name()).to_string())));
    });

    solvation_environment_controls(ui, session, state, backend);

    ui.horizontal_wrapped(|ui| {
        ui.label(tr("app-xtb-etemp-control-label"))
            .on_hover_text(tr("app-xtb-etemp-control-hover"));
        let mut explicit = state
            .pending_xtb_electronic_temperature_override_kelvin
            .is_some();
        if ui
            .checkbox(&mut explicit, tr("app-xtb-etemp-explicit-checkbox"))
            .on_hover_text(tr("app-xtb-etemp-explicit-checkbox-hover"))
            .changed()
        {
            state.pending_xtb_electronic_temperature_override_kelvin =
                explicit.then_some(XTB_DEFAULT_ELECTRONIC_TEMPERATURE_KELVIN);
        }
        let mut kelvin = state
            .pending_xtb_electronic_temperature_override_kelvin
            .unwrap_or(XTB_DEFAULT_ELECTRONIC_TEMPERATURE_KELVIN);
        let response = ui
            .add_enabled(
                explicit,
                egui::DragValue::new(&mut kelvin)
                    .speed(1.0)
                    .suffix(format!(" {}", tr("app-xtb-etemp-kelvin-suffix"))),
            )
            .on_hover_text(tr("app-xtb-etemp-drag-hover"));
        if response.changed() {
            if kelvin.is_finite() && kelvin > 0.0 {
                state.pending_xtb_electronic_temperature_override_kelvin = Some(kelvin);
            } else {
                state.persistence_notice = Some(tr("app-xtb-etemp-invalid-rejected").to_owned());
            }
        }
        ui.label(xtb_etemp_value_description(
            state.pending_xtb_electronic_temperature_override_kelvin,
        ));
    });
    wrapped_label(ui, tr("app-xtb-etemp-restart-scope"));
    if backend_selection.active != BackendKind::Xtb {
        wrapped_label(ui, tr("app-xtb-etemp-dormant-active-backend"));
    } else if state.pending_backend != BackendKind::Xtb {
        wrapped_label(ui, tr("app-xtb-etemp-dormant-pending-backend"));
    } else if let Some(warning) = xtb_etemp_restart_warning(
        backend_selection.active,
        state.pending_backend,
        backend_selection.active_xtb_electronic_temperature_override_kelvin,
        state.pending_xtb_electronic_temperature_override_kelvin,
    ) {
        wrapped_label(ui, warning);
    }
    for line in backend_status_lines(backend) {
        wrapped_label(ui, line);
    }
}

/// Always-visible live notices. These are deliberately outside all collapsible
/// control sections: collapsing an editing or diagnostics section may hide the
/// controls, but it must not hide a warning about current scene state,
/// connectivity provenance, backend restart mismatch, persistence, rendering,
/// or a user action result.
fn show_bottom_bar_notices(
    ui: &mut egui::Ui,
    session: &SessionState,
    state: &ShellUiState,
    backend: &ActiveBackendResource,
    backend_selection: &BackendSelectionResource,
) {
    if let Some(implicit) = session.scene().solvation_environment().implicit_solvation() {
        show_live_notice(
            ui,
            &implicit_solvation_live_status_text(implicit, backend.selected_kind),
        );
    }
    if let Some(notice) = state.control_notice.as_deref() {
        show_live_notice(ui, notice);
    }
    if let Some(notice) = state.analysis_notice.as_deref() {
        show_live_notice(ui, notice);
    }
    if renderable_display_connectivity_cache(session).is_some() {
        show_live_notice(ui, &tr("app-display-cache-visibility-notice"));
    } else if state.show_bonds
        && !connectivity_is_current(session)
        && let Some(warning) = shell_connectivity_currentness_warning(session)
    {
        show_live_notice(
            ui,
            &tr_args(
                "app-bottom-notices-derived-bonds-drawn-pickable-connectivity-cache-must",
                &crate::i18n_args!("warning" => (warning).to_string()),
            ),
        );
    }
    if let Some(notice) = state.render_notice.as_deref() {
        show_live_notice(ui, notice);
    }
    if let Some(warning) = backend_restart_warning(state.pending_backend, backend.selected_kind) {
        show_live_notice(ui, &warning);
    }
    if let Some(warning) = xtb_etemp_restart_warning(
        backend_selection.active,
        state.pending_backend,
        backend_selection.active_xtb_electronic_temperature_override_kelvin,
        state.pending_xtb_electronic_temperature_override_kelvin,
    ) {
        show_live_notice(ui, &warning);
    }
    if let Some(notice) = state.persistence_notice.as_deref() {
        show_live_notice(ui, notice);
    }
}

fn shell_ui(
    mut packages: ResMut<PackageManager>,
    mut contexts: EguiContexts,
    resources: ShellUiResources,
    windows: Query<&Window, With<PrimaryWindow>>,
    camera: Single<(&mut Camera, &Transform), With<MainCamera>>,
) -> Result {
    let ShellUiResources {
        mut state,
        mut session,
        mut focus,
        mut context_menu,
        mut rig,
        mut viewport_rect,
        mut render_state,
        mut placement_machine,
        mut placement_ghost,
        mut keyboard_aim,
        mut left_click_tracker,
        mut hover,
        mut interaction,
        mut placement_right_click_tracker,
        mut preferences_autosave,
        mut backend,
        backend_selection,
    } = resources;
    let ctx = contexts.ctx_mut()?;

    egui::TopBottomPanel::bottom("simulation_control_bar")
        .resizable(true)
        .default_height(280.0)
        .min_height(88.0)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let force_availability = shell_force_availability(&session.0, &backend);
            // The tested presentation model remains the single source for
            // playback/single-step enablement, queued-work order, backlog
            // capacity, accumulator remainder, and achieved-rate measurement.
            let control_bar_model = build_control_bar_model(
                session.0.controller(),
                force_availability.clone(),
            );

            show_playback_time_controls(
                ui,
                &mut session.0,
                &mut focus.0,
                state.as_mut(),
                &control_bar_model,
            );
            ui.separator();
            show_calculation_and_backlog_status(
                ui,
                &mut session.0,
                state.as_mut(),
                backend.as_mut(),
                &control_bar_model,
                &force_availability,
            );
            ui.separator();

            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut state.periodic_table_open, tr("app-periodic-table-title"))
                    .on_hover_text(tr("app-shell-ui-shows-hides-element-table-used-validated-atom"));
                ui.checkbox(&mut state.inspector_open, tr("app-inspector-title"))
                    .on_hover_text(tr("app-shell-ui-shows-hides-selection-inspector-inspector-separates-authoritative"));
                if ui.button(tr("app-shell-ui-show-getting-started-help")).on_hover_text(tr("app-shell-ui-reopens-viewport-help-including-exact-mouse-keyboard")).clicked() {
                    state.guidance_dismissed = false;
                }
            });

            let thermostat_heading = if session.0.thermostat().is_off() {
                tr("app-shell-ui-thermostat-off-controls-diagnostics")
            } else {
                tr("app-shell-ui-thermostat-langevin-controls-diagnostics")
            };
            egui::CollapsingHeader::new(thermostat_heading)
                .id_salt("bottom_thermostat_diagnostics")
                .show_unindented(ui, |ui| {
                    thermostat_controls(ui, &mut session.0, state.as_mut());
                });
            let connectivity_mode_text = match session.0.bond_analysis_mode() {
                BondAnalysisMode::DistanceFallback => tr("app-shell-ui-distance-fallback"),
                BondAnalysisMode::Quantum => tr("app-shell-ui-quantum-bond-orders"),
            };
            egui::CollapsingHeader::new(tr_args("app-shell-ui-connectivity-display-controls", &crate::i18n_args!("connectivity-mode-text" => (connectivity_mode_text).to_string())))
            .id_salt("bottom_connectivity_display_controls")
            .show_unindented(ui, |ui| {
                connectivity_display_controls(ui, &mut session.0, state.as_mut());
            });
            egui::CollapsingHeader::new(tr_args("app-shell-ui-scene-files-preferences-backend", &crate::i18n_args!("value" => (backend_compact_status_text(&backend)).to_string())))
            .id_salt("bottom_scene_preferences_backend")
            .show_unindented(ui, |ui| {
                    let placement_active = state.atom_placement_payload.is_some()
                        || placement_machine.0.is_active();
                    scene_preferences_backend_controls(
                        ui,
                        &mut session.0,
                        state.as_mut(),
                        preferences_autosave.as_mut(),
                        backend.as_mut(),
                        backend_selection.as_ref(),
                        placement_active,
                    );
                    packages.controls(ui, &backend, &mut state);
                });

                    ui.separator();
                    show_bottom_bar_notices(
                        ui,
                        &session.0,
                        state.as_ref(),
                        backend.as_ref(),
                        backend_selection.as_ref(),
                    );
                });
        });

    if let Some(pending) = state.pending_scene_load.clone()
        && !pending.confirmed
    {
        let mut confirm_load = false;
        let mut cancel_load = false;
        egui::Window::new(tr("app-shell-ui-discard-unsaved-scene-changes"))
            .collapsible(false)
            .resizable(false)
            .show(ctx, |ui| {
                ui.label(tr_args(
                    "app-shell-ui-loading-will-replace-current-scene-discard-unsaved",
                    &crate::i18n_args!("value" => (pending.path).to_string()),
                ));
                ui.label(tr(
                    "app-shell-ui-loaded-simulation-always-starts-paused-undo-history",
                ));
                ui.horizontal(|ui| {
                    if ui.button(tr("app-shell-ui-discard-changes-load")).clicked() {
                        confirm_load = true;
                    }
                    if ui.button(tr("app-shell-ui-cancel-load")).clicked() {
                        cancel_load = true;
                    }
                });
            });
        if confirm_load && let Some(pending) = state.pending_scene_load.as_mut() {
            pending.confirmed = true;
        }
        if cancel_load {
            state.pending_scene_load = None;
            state.persistence_notice = Some(
                tr("app-shell-ui-scene-load-cancelled-current-scene-left-unchanged").to_owned(),
            );
        }
    }

    if state.pending_scene_clear_confirmation {
        let atom_count = session.0.scene().atom_count();
        let placement_active =
            state.atom_placement_payload.is_some() || placement_machine.0.is_active();
        let mut confirm_clear = false;
        let mut cancel_clear = false;
        egui::Window::new(tr("app-scene-clear-confirm-title"))
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label(tr_args(
                    "app-scene-clear-confirm-deletes-all-atoms-one-undoable-edit",
                    &crate::i18n_args!("atom-count" => atom_count.to_string()),
                ));
                ui.label(tr(
                    "app-scene-clear-confirm-backend-connectivity-invalidated-time-not-rewound",
                ));
                ui.horizontal(|ui| {
                    if ui
                        .button(tr("app-scene-clear-confirm-clear-scene"))
                        .clicked()
                    {
                        confirm_clear = true;
                    }
                    if ui.button(tr("app-scene-clear-cancel-clear")).clicked() {
                        cancel_clear = true;
                    }
                });
            });
        if confirm_clear {
            clear_authoritative_scene_with_notice(
                &mut session.0,
                &mut focus.0,
                state.as_mut(),
                backend.as_mut(),
                placement_active,
            );
            state.pending_scene_clear_confirmation = false;
        }
        if cancel_clear {
            state.pending_scene_clear_confirmation = false;
            state.control_notice =
                Some(tr("app-scene-clear-cancelled-scene-left-unchanged").to_owned());
        }
    }

    packages.confirmation(ctx, &mut state);

    if state.pending_backend_restart_confirmation {
        let pending_backend = state.pending_backend;
        let active_backend = backend_selection.active;
        let has_unsaved_changes = state.scene_dirty;
        let mut confirm_restart = false;
        let mut cancel_restart = false;
        let response = egui::Modal::new(egui::Id::new("backend-restart")).show(ctx, |ui| {
            ui.set_max_width(440.0);
            ui.heading(tr("app-backend-restart-confirm-title"));
            ui.label(tr_args(
                "app-backend-restart-confirm-description",
                &crate::i18n_args!(
                    "pending" => (pending_backend.display_name()).to_string(),
                    "active" => (active_backend.display_name()).to_string(),
                ),
            ));
            ui.label(tr("app-backend-restart-confirm-behavior"));
            if has_unsaved_changes {
                ui.label(tr("app-backend-restart-confirm-unsaved-scene-changes"));
            }
            ui.horizontal(|ui| {
                if ui
                    .button(tr(
                        "app-backend-restart-confirm-start-replacement-and-restart",
                    ))
                    .clicked()
                {
                    confirm_restart = true;
                }
                if ui
                    .button(tr("app-backend-restart-cancel-restart"))
                    .clicked()
                {
                    cancel_restart = true;
                }
            });
        });
        if confirm_restart {
            confirm_backend_restart(state.as_mut(), active_backend);
        }
        if cancel_restart || response.should_close() {
            cancel_backend_restart_confirmation(state.as_mut());
        }
    }

    if state.pending_exit_confirmation {
        let has_unsaved_changes = state.scene_dirty;
        let mut confirm_exit = false;
        let mut cancel_exit = false;
        egui::Window::new(if has_unsaved_changes {
            tr("app-shell-ui-exit-saving-scene-changes")
        } else {
            tr("app-shell-ui-exit-application")
        })
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            if has_unsaved_changes {
                ui.label(tr(
                    "app-shell-ui-current-scene-has-unsaved-changes-exiting-now",
                ));
                ui.label(tr("app-shell-ui-use-save-scene-bottom-control-bar-first"));
            } else {
                ui.label(tr("app-shell-ui-scene-longer-has-unsaved-changes"));
            }
            ui.horizontal(|ui| {
                let exit_label = if has_unsaved_changes {
                    tr("app-shell-ui-exit-saving")
                } else {
                    tr("app-shell-ui-exit")
                };
                if ui.button(exit_label).clicked() {
                    confirm_exit = true;
                }
                if ui.button(tr("app-shell-ui-cancel-exit")).clicked() {
                    cancel_exit = true;
                }
            });
        });
        if confirm_exit {
            state.exit_confirmed = true;
            state.pending_exit_confirmation = false;
        }
        if cancel_exit {
            state.pending_exit_confirmation = false;
            state.persistence_notice =
                Some(tr("app-shell-ui-exit-cancelled-current-scene-left-unchanged").to_owned());
        }
    }

    if state
        .pending_scene_load
        .as_ref()
        .is_some_and(|pending| pending.confirmed)
    {
        let pending = state
            .pending_scene_load
            .take()
            .expect("confirmed pending load was just observed");
        let path = PathBuf::from(&pending.path);
        match load_session_recovering_display_cache(&path) {
            Ok(outcome) => {
                let (loaded, discarded_cache_issues) = outcome.into_parts();
                let saved_backend = loaded.method_metadata().backend().map(str::to_owned);
                session.0 = loaded;
                backend.cancel_active();
                backend.clear_session_transients();
                focus.0.clear();
                render_state.signature = None;
                placement_machine.0.reset();
                placement_ghost.point = None;
                placement_ghost.overlap_invalid = false;
                keyboard_aim.0.deactivate();
                left_click_tracker.cancel();
                hover.hidden_bond = None;
                interaction.0.reset();
                placement_right_click_tracker.0.reset();
                state.atom_placement_payload = None;
                state.keyboard_aim_request = None;
                state.add_form = None;
                state.selected_element = None;
                state.control_notice = None;
                state.analysis_notice = None;
                state.rejected_simulation_fs_total = 0.0;
                state.backlog_rejection_active = false;
                state.scene_dirty = false;
                state.scene_path_text = pending.path.clone();
                close_context_menu_state(&mut context_menu);
                let backend_provenance_notice = loaded_backend_provenance_notice(
                    saved_backend.as_deref(),
                    backend.selected_kind,
                );
                let cache_recovery_notice = discarded_display_cache_notice(&discarded_cache_issues)
                    .map(|notice| format!(" {notice}"))
                    .unwrap_or_default();
                state.persistence_notice = Some(tr_args(
                    "app-shell-ui-loaded-scene-loaded-simulation-paused-undo-history",
                    &crate::i18n_args!("value" => (path.display()).to_string(), "value-2" => (backend_provenance_notice).to_string(), "value-3" => (cache_recovery_notice).to_string()),
                ));
            }
            Err(error) => {
                state.persistence_notice = Some(tr_args(
                    "app-shell-ui-scene-loaded-current-session-left-unchanged",
                    &crate::i18n_args!("error" => (error).to_string()),
                ));
            }
        }
    }

    let narrow_layout = ctx.content_rect().width() < 760.0;
    let floating_panel_max_height = floating_panel_scroll_max_height(ctx);
    let mut periodic_table_rect = None;
    let placement_base = focus_placement_point(&session.0, focus.0.focus()).unwrap_or(Vec3::ZERO);
    let placement_basis = rig.0.basis();
    let atom_placement_point = keyboard_placement_point(
        &session.0,
        placement_base,
        placement_basis.right,
        placement_basis.up,
    );
    let active_backend_kind = backend.selected_kind;
    let placement_continuation_active = placement_machine.0.is_continuation_active();
    let mut supersede_placement = false;
    if state.periodic_table_open {
        if narrow_layout {
            let mut open = state.periodic_table_open;
            if let Some(window_response) = egui::Window::new(tr("app-periodic-table-title"))
                .collapsible(true)
                .resizable(true)
                .default_width(300.0)
                .open(&mut open)
                .show(ctx, |ui| {
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                    periodic_table_header(ui, state.as_mut(), active_backend_kind);
                    ui.separator();
                    egui::ScrollArea::vertical()
                        .id_salt("periodic_table_window_scroll")
                        .auto_shrink([false, false])
                        .max_height(floating_panel_max_height)
                        .show(ui, |ui| {
                            periodic_table_contents(
                                ui,
                                state.as_mut(),
                                &mut session.0,
                                AtomPlacementPanelInput {
                                    placement_point: atom_placement_point,
                                    active_backend: active_backend_kind,
                                    keyboard_aim_active: keyboard_aim.0.is_active(),
                                    placement_continuation_active,
                                },
                                &mut supersede_placement,
                            )
                        })
                })
            {
                periodic_table_rect = Some(window_response.response.rect);
            }
            state.periodic_table_open = open;
        } else {
            let panel_response = egui::SidePanel::left("periodic_table_panel")
                .resizable(true)
                .default_width(300.0)
                .show(ctx, |ui| {
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                    periodic_table_header(ui, state.as_mut(), active_backend_kind);
                    ui.separator();
                    egui::ScrollArea::vertical()
                        .id_salt("periodic_table_panel_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            periodic_table_contents(
                                ui,
                                state.as_mut(),
                                &mut session.0,
                                AtomPlacementPanelInput {
                                    placement_point: atom_placement_point,
                                    active_backend: active_backend_kind,
                                    keyboard_aim_active: keyboard_aim.0.is_active(),
                                    placement_continuation_active,
                                },
                                &mut supersede_placement,
                            )
                        })
                });
            periodic_table_rect = Some(panel_response.response.rect);
        }
    }
    if supersede_placement {
        // Selecting another payload or placement action is an explicit end to
        // continuation. Resetting the machine here happens in the same shell-ui
        // pass as that action, before the next viewport-input frame can drive
        // the old continuation plane with the replacement payload. This is a
        // supersede rather than a cancellation notice: the replacement action
        // immediately supplies its own user-visible feedback.
        placement_machine.0.reset();
        placement_ghost.point = None;
        placement_ghost.overlap_invalid = false;
        placement_right_click_tracker.0.reset();
    }

    if state.inspector_open {
        if narrow_layout {
            let mut open = state.inspector_open;
            egui::Window::new(tr("app-inspector-title"))
                .collapsible(true)
                .resizable(true)
                .default_width(300.0)
                .open(&mut open)
                .show(ctx, |ui| {
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                    inspector_header(ui);
                    ui.separator();
                    egui::ScrollArea::vertical()
                        .id_salt("inspector_window_scroll")
                        .auto_shrink([false, false])
                        .max_height(floating_panel_max_height)
                        .show(ui, |ui| {
                            inspector_contents(
                                ui,
                                &mut session.0,
                                focus.0.focus(),
                                state.as_mut(),
                                backend.as_mut(),
                            )
                        })
                });
            state.inspector_open = open;
        } else {
            egui::SidePanel::right("inspector_panel")
                .resizable(true)
                .default_width(300.0)
                .show(ctx, |ui| {
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                    inspector_header(ui);
                    ui.separator();
                    egui::ScrollArea::vertical()
                        .id_salt("inspector_panel_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            inspector_contents(
                                ui,
                                &mut session.0,
                                focus.0.focus(),
                                state.as_mut(),
                                backend.as_mut(),
                            )
                        })
                });
        }
    }

    if state.add_form.is_some() && periodic_table_rect.is_none() {
        state.add_form = None;
        state.selected_element = None;
    }

    if let Some(menu_position_physical) = context_menu.requested_position_physical {
        let menu_target = context_menu.target.clone();
        let refreshed_target = menu_target
            .as_ref()
            .and_then(|target| refresh_context_menu_target(&session.0, target));
        match refreshed_target {
            None => close_context_menu_state(&mut context_menu),
            Some(menu_target) => {
                context_menu.target = Some(menu_target.clone());
                let menu_position = menu_position_physical / ctx.pixels_per_point();
                let empty_space_target = matches!(menu_target, ShellContextMenuTarget::EmptySpace);
                let focus_snapshot = focus_for_context_menu_target(&menu_target);
                let center_target = focus_world_center(&session.0, &focus_snapshot);
                let deletion_target_resolution =
                    focused_deletion_target(&session.0, &focus_snapshot);
                let title = match &menu_target {
                    ShellContextMenuTarget::EmptySpace => {
                        tr("app-shell-ui-empty-viewport-space").to_owned()
                    }
                    ShellContextMenuTarget::Atom(atom) => tr_args(
                        "app-shell-ui-atom-menu",
                        &crate::i18n_args!("atom" => (atom).to_string()),
                    ),
                    ShellContextMenuTarget::Molecule { anchor, members } => tr_args(
                        "app-shell-ui-molecule-menu-anchor-atom",
                        &crate::i18n_args!("anchor" => (anchor).to_string(), "value" => (members.len()).to_string()),
                    ),
                    ShellContextMenuTarget::Bond(bond) => tr_args(
                        "app-shell-ui-derived-bond-menu",
                        &crate::i18n_args!("bond" => (bond).to_string()),
                    ),
                };
                let connectivity_warning = if matches!(
                    menu_target,
                    ShellContextMenuTarget::Bond(_) | ShellContextMenuTarget::Molecule { .. }
                ) {
                    shell_connectivity_currentness_warning(&session.0)
                } else {
                    None
                };
                let simulation_time_fs = session.0.controller().simulation_time().as_f64();
                let undo_history_available = session.0.scene().can_undo();
                let redo_history_available = session.0.scene().can_redo();
                let mut close_menu = false;
                let mut center_camera = false;
                let mut clear_focus = false;
                let mut deletion_request = None;
                let mut undo_requested = false;
                let mut redo_requested = false;
                let placement_active =
                    state.atom_placement_payload.is_some() || placement_machine.0.is_active();
                let invocation_hit = context_menu.invocation_hit;
                let pre_invocation_focus = context_menu.pre_invocation_focus.clone();
                let formation_target_is_atom = if context_menu.opened_by_keyboard {
                    matches!(focus_snapshot, Focus::Atom(_))
                } else {
                    matches!(invocation_hit, Some(HitTarget::Atom(_)))
                };
                let formation_gate = formation_target_is_atom.then(|| {
                    manual_bond_formation_gate_for_context(
                        session.0.scene(),
                        backend.as_ref(),
                        placement_active,
                        invocation_hit,
                        pre_invocation_focus.as_ref(),
                    )
                });
                let mut manual_bond_request = None;
                let mut focus_request_pending = context_menu.keyboard_focus_pending;
                let menu_area = egui::Area::new(egui::Id::new("viewport_context_menu"))
                .order(egui::Order::Foreground)
                .constrain(true)
                .fixed_pos([menu_position.x, menu_position.y])
                .show(ctx, |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        if ui.input(|input| input.key_pressed(egui::Key::Escape)) {
                            close_menu = true;
                        }
                        ui.label(title);
                        ui.separator();
                        ui.small(tr("app-shell-ui-derived-displayed-bonds-do-establish-predictive-chemistry"));
                        ui.small(manual_intervention_not_a_prediction());
                        if matches!(focus_snapshot, Focus::Bond(_)) {
                            ui.small(whole_connection_cleavage_explanation());
                        }
                        if let Some(warning) = &connectivity_warning {
                            ui.small(tr_args("app-shell-ui-connectivity-warning", &crate::i18n_args!("warning" => (warning).to_string())));
                        }
                        ui.separator();
                        if empty_space_target {
                            if !focus.0.focus().is_empty() {
                                let clear_button = ui.button(tr("app-shell-ui-clear-object-focus"));
                                request_menu_focus_if_pending(
                                    &clear_button,
                                    true,
                                    &mut focus_request_pending,
                                );
                                if clear_button.clicked() {
                                    clear_focus = true;
                                    close_menu = true;
                                }
                            }
                            ui.label(tr("app-shell-ui-object-actions-empty-space"));
                            ui.label(tr("app-shell-ui-atom-molecule-derived-bond-operations-absent-right-click-target"));
                        } else {
                            let center_button = ui.add_enabled(
                                center_target.is_some(),
                                egui::Button::new(tr("app-shell-ui-center-camera-focus")),
                            );
                            request_menu_focus_if_pending(
                                &center_button,
                                center_target.is_some(),
                                &mut focus_request_pending,
                            );
                            if center_target.is_none() {
                                center_button.clone().on_disabled_hover_text(
                                    tr("app-shell-ui-current-focus-has-valid-target-current-connectivity"),
                                );
                                ui.small(tr("app-shell-ui-centering-unavailable-current-focus-has-valid-target"));
                            }
                            request_menu_focus_if_pending(
                                &center_button,
                                center_target.is_some(),
                                &mut focus_request_pending,
                            );
                            if center_button.clicked() {
                                center_camera = true;
                                close_menu = true;
                            }
                            match &deletion_target_resolution {
                                Ok(Some(target)) => {
                                    let delete_label = match target {
                                        FocusedDeletionTarget::Atom { atom_id } => tr_args(
                                            "app-shell-ui-delete",
                                            &crate::i18n_args!("atom-id" => (atom_id).to_string()),
                                        ),
                                        FocusedDeletionTarget::Molecule { atom_ids } => tr_args(
                                            "app-shell-ui-delete-molecule-connected-component",
                                            &crate::i18n_args!("atom-count" => atom_ids.len().to_string()),
                                        ),
                                    };
                                    let delete_button = ui.add_enabled(
                                        !placement_active,
                                        egui::Button::new(delete_label),
                                    );
                                    if placement_active {
                                        delete_button.clone().on_disabled_hover_text(
                                            tr("app-shell-ui-atom-deletion-unavailable-atom-placement-active-cancel"),
                                        );
                                        ui.small(tr("app-shell-ui-atom-deletion-unavailable-atom-placement-active-cancel"));
                                    }
                                    request_menu_focus_if_pending(
                                        &delete_button,
                                        !placement_active,
                                        &mut focus_request_pending,
                                    );
                                    if delete_button.clicked() {
                                        deletion_request = Some(target.clone());
                                        close_menu = true;
                                    }
                                    if matches!(target, FocusedDeletionTarget::Molecule { .. }) {
                                        ui.small(tr("app-shell-ui-molecule-deletion-requires-atomic-multi-atom-edit-command"));
                                    }
                                }
                                Err(error) if matches!(focus_snapshot, Focus::Molecule { .. }) => {
                                    let notice = error.notice();
                                    ui.add_enabled(false, egui::Button::new(tr("app-shell-ui-delete-molecule")))
                                        .on_disabled_hover_text(&notice);
                                    ui.small(notice);
                                }
                                Ok(None) | Err(_) => {}
                            }
                            if let Some(gate) = &formation_gate {
                                let formation_button = ui.add_enabled(
                                    gate.enabled,
                                    egui::Button::new(tr("app-shell-ui-form-bond-atom")),
                                );
                                let formation_detail = if gate.enabled {
                                    tr("app-manual-bond-activation-detail")
                                } else {
                                    tr_args(
                                        "app-manual-bond-disabled-reason-detail",
                                        &crate::i18n_args!(
                                            "reason" => gate
                                                .disabled_reason
                                                .as_ref()
                                                .expect("a disabled formation gate always carries a reason")
                                                .text(),
                                        ),
                                    )
                                };
                                let formation_explanation = tr_args(
                                    "app-manual-bond-formation-explanation",
                                    &crate::i18n_args!(
                                        "workflow" => tr("app-manual-bond-formation-workflow-explanation"),
                                        "detail" => formation_detail,
                                    ),
                                );
                                if gate.enabled {
                                    formation_button.clone().on_hover_text(&formation_explanation);
                                } else {
                                    formation_button
                                        .clone()
                                        .on_disabled_hover_text(&formation_explanation);
                                }
                                request_menu_focus_if_pending(
                                    &formation_button,
                                    gate.enabled,
                                    &mut focus_request_pending,
                                );
                                if formation_button.clicked() {
                                    manual_bond_request = gate.endpoints;
                                    close_menu = true;
                                }
                                ui.small(formation_explanation);
                            }
                            if matches!(focus_snapshot, Focus::Bond(_)) {
                                ui.add_enabled(false, egui::Button::new(tr("app-shell-ui-homolytic-cleavage")))
                                    .on_disabled_hover_text(tr("app-shell-ui-manual-cleavage-implemented-validated-electronic-structure-intervention-pathway"));
                                ui.small(tr("app-shell-ui-homolytic-cleavage-disabled-whole-connection-execution-implemented"));
                                ui.add_enabled(false, egui::Button::new(tr("app-shell-ui-heterolytic-cleavage-first-endpoint")))
                                    .on_disabled_hover_text(tr("app-shell-ui-manual-cleavage-implemented-validated-electronic-structure-intervention-pathway"));
                                ui.small(tr("app-shell-ui-heterolytic-cleavage-first-endpoint-disabled-whole-connection"));
                                ui.add_enabled(false, egui::Button::new(tr("app-shell-ui-heterolytic-cleavage-second-endpoint")))
                                    .on_disabled_hover_text(tr("app-shell-ui-manual-cleavage-implemented-validated-electronic-structure-intervention-pathway"));
                                ui.small(tr("app-shell-ui-heterolytic-cleavage-second-endpoint-disabled-whole-connection"));
                            }
                        }
                        ui.separator();
                        let undo_enabled =
                            undo_redo_control_enabled(undo_history_available, simulation_time_fs);
                        let undo_explanation = if undo_enabled {
                            tr("app-shell-ui-undo-applies-inverse-edit-new-validated-edit").to_owned()
                        } else {
                            undo_redo_disabled_explanation(
                                undo_history_available,
                                simulation_time_fs,
                                false,
                            )
                        };
                        let undo_button = ui
                            .add_enabled(undo_enabled, egui::Button::new(tr("app-undo-label")))
                            .on_disabled_hover_text(undo_redo_disabled_explanation(
                                undo_history_available,
                                simulation_time_fs,
                                false,
                            ));
                        request_menu_focus_if_pending(
                            &undo_button,
                            undo_enabled,
                            &mut focus_request_pending,
                        );
                        if undo_button.clicked() {
                            undo_requested = true;
                            close_menu = true;
                        }
                        ui.small(undo_explanation);

                        let redo_enabled =
                            undo_redo_control_enabled(redo_history_available, simulation_time_fs);
                        let redo_explanation = if redo_enabled {
                            tr("app-shell-ui-redo-reapplies-stored-forward-edit-new-validated").to_owned()
                        } else {
                            undo_redo_disabled_explanation(
                                redo_history_available,
                                simulation_time_fs,
                                true,
                            )
                        };
                        let redo_button = ui
                            .add_enabled(redo_enabled, egui::Button::new(tr("app-redo-label")))
                            .on_disabled_hover_text(undo_redo_disabled_explanation(
                                redo_history_available,
                                simulation_time_fs,
                                true,
                            ));
                        request_menu_focus_if_pending(
                            &redo_button,
                            redo_enabled,
                            &mut focus_request_pending,
                        );
                        if redo_button.clicked() {
                            redo_requested = true;
                            close_menu = true;
                        }
                        ui.small(redo_explanation);

                        let close_button = ui.button(tr("app-close-label"));
                        request_menu_focus_if_pending(
                            &close_button,
                            true,
                            &mut focus_request_pending,
                        );
                        if close_button.clicked() {
                            close_menu = true;
                        }
                    });
                });
                context_menu.keyboard_focus_pending = false;
                let pointer_pressed_outside = ctx.input(|input| {
                    input.pointer.any_pressed()
                        && input
                            .pointer
                            .interact_pos()
                            .or(input.pointer.latest_pos())
                            .is_some_and(|position| !menu_area.response.rect.contains(position))
                });
                if pointer_pressed_outside {
                    close_menu = true;
                }
                if let Some((first_atom_id, second_atom_id)) = manual_bond_request {
                    state.manual_bond_reanalysis_terminal_notice = None;
                    match attempt_manual_bond_formation(
                    &mut session.0,
                    backend.as_mut(),
                    first_atom_id,
                    second_atom_id,
                    placement_active,
                ) {
                    ManualBondFormationAttemptOutcome::Started {
                        job_id,
                        generation,
                        structure_revision,
                        first_atom_id,
                        second_atom_id,
                    } => {
                        state.scene_dirty = true;
                        state.control_notice = Some(tr_args("app-shell-ui-applied-approximate-user-imposed-manual-formation-geometry-atoms", &crate::i18n_args!("first-atom-id" => (first_atom_id).to_string(), "second-atom-id" => (second_atom_id).to_string(), "job-id" => (job_id).to_string(), "generation" => (generation).to_string(), "structure-revision" => (structure_revision).to_string())));
                    }
                    ManualBondFormationAttemptOutcome::RejectedBeforeEdit { reason } => {
                        state.control_notice = Some(tr_args("app-shell-ui-manual-bond-formation-revalidated-click-time-applied", &crate::i18n_args!("value" => (reason.text()).to_string())));
                    }
                    ManualBondFormationAttemptOutcome::CommandRejected { error } => {
                        state.control_notice = Some(tr_args("app-shell-ui-manual-bond-formation-did-mutate-scene-playback", &crate::i18n_args!("error" => (error).to_string())));
                    }
                    ManualBondFormationAttemptOutcome::GeometryAppliedButReanalysisNotStarted {
                        detail,
                        generation,
                        structure_revision,
                    } => {
                        state.scene_dirty = true;
                        state.analysis_notice = Some(quantum_connectivity_pending_notice(
                            tr_args(
                                "app-shell-ui-terminal-reanalysis-exists-generation-structure-revision",
                                &crate::i18n_args!(
                                    "detail" => detail.to_string(),
                                    "generation" => generation.to_string(),
                                    "structure-revision" => structure_revision.to_string(),
                                ),
                            ),
                        ));
                    }
                }
                }
                if undo_requested {
                    apply_undo_or_redo(&mut session.0, &mut focus.0, state.as_mut(), false);
                }
                if redo_requested {
                    apply_undo_or_redo(&mut session.0, &mut focus.0, state.as_mut(), true);
                }
                if clear_focus {
                    focus.0.clear();
                    state.control_notice = Some(tr("app-shell-ui-object-focus-cleared").to_owned());
                }
                if center_camera && let Some(target) = center_target {
                    cancel_placement_for_camera_navigation(
                        &mut placement_machine.0,
                        &mut session.0,
                        state.as_mut(),
                        placement_ghost.as_mut(),
                    );
                    rig.0.set_target(target);
                }
                if let Some(target) = deletion_request {
                    if placement_active {
                        state.control_notice = Some(
                            tr("app-shell-ui-delete-ignored-atom-placement-active-cancel-placement")
                                .to_owned(),
                        );
                    } else {
                        delete_focused_target_with_notice(
                            &mut session.0,
                            &mut focus.0,
                            state.as_mut(),
                            backend.as_mut(),
                            target,
                        );
                    }
                }
                if close_menu {
                    close_context_menu_state(&mut context_menu);
                }
            }
        }
    }

    // The 3D viewport is passive render space, not an egui widget. Do not
    // allocate a CentralPanel for it: egui treats that panel/background as an
    // occupied area, which makes broad pointer-capture queries classify every
    // viewport click, drag and wheel event as UI input. At this point the
    // fixed side/bottom panels have already been shown, so the remaining
    // available rectangle is exactly the central viewport.
    let central_rect = ctx.available_rect();
    viewport_rect.min = Vec2::new(central_rect.min.x, central_rect.min.y);
    viewport_rect.max = Vec2::new(central_rect.max.x, central_rect.max.y);

    let pixels_per_point = ctx.pixels_per_point();
    viewport_rect.pixels_per_point = pixels_per_point;
    let target_physical_size = windows
        .single()
        .ok()
        .map(|window| UVec2::new(window.physical_width(), window.physical_height()))
        .unwrap_or(UVec2::ZERO);
    let desired_viewport =
        clipped_bevy_viewport_from_egui_rect(central_rect, pixels_per_point, target_physical_size);
    let (mut camera, camera_transform) = camera.into_inner();
    let viewport_unchanged = match (&camera.viewport, &desired_viewport) {
        (None, None) => true,
        (Some(current), Some(desired)) => {
            current.physical_position == desired.physical_position
                && current.physical_size == desired.physical_size
                && current.depth == desired.depth
        }
        _ => false,
    };
    if !viewport_unchanged {
        camera.viewport = desired_viewport.clone();
    }
    // An empty/minimized or fully clipped central rectangle has no valid render
    // viewport. Rendering the camera full-window for that frame would violate
    // the panel layout, while passing an out-of-bounds viewport can panic in
    // the render backend during rapid resizing. Disable only that transient
    // camera output and re-enable it as soon as a clipped positive area exists.
    let camera_should_render = desired_viewport.is_some();
    if camera.is_active != camera_should_render {
        camera.is_active = camera_should_render;
    }
    if state.show_atom_labels {
        draw_atom_element_labels(ctx, &camera, camera_transform, &session.0, central_rect);
    }
    // Bond-order labels annotate the visible connectivity cylinders, exactly
    // like bond-order coloring does: hiding derived bonds hides every bond
    // visualization with them. The hover copy on the checkbox documents this
    // coupling explicitly.
    if state.show_bond_orders && state.show_bonds {
        draw_bond_order_labels(ctx, &camera, camera_transform, &session.0, central_rect);
    }
    draw_placement_aim_overlay(
        ctx,
        &camera,
        camera_transform,
        central_rect,
        &keyboard_aim.0,
        &placement_ghost,
    );

    if state.startup_notice_open {
        egui::Modal::new(egui::Id::new("startup_notice")).show(ctx, |ui| {
            ui.heading(tr("app-startup-notice-title"));
            ui.label(tr("app-startup-notice-body"));
            ui.checkbox(
                &mut state.startup_notice_remember,
                tr("app-startup-notice-remember"),
            );
            if ui.button(tr("app-startup-notice-continue")).clicked() {
                state.startup_notice_dismissed = state.startup_notice_remember;
                state.startup_notice_open = false;
            }
        });
    }

    if !state.guidance_dismissed && !state.startup_notice_open {
        egui::Window::new(tr("app-getting-started-title"))
            .collapsible(true)
            .resizable(true)
            .default_width(560.0)
            .anchor(egui::Align2::CENTER_TOP, [0.0, 24.0])
            .show(ctx, |ui| {
                ui.label(tr("app-shell-ui-scene-starts-empty-running-vacuum"));
                ui.label(tr(
                    "app-shell-ui-right-drag-orbit-middle-drag-pan-mouse-wheel-zoom",
                ));
                ui.label(tr(
                    "app-shell-ui-drag-element-viewport-quick-add-click-first",
                ));
                ui.separator();
                ui.label(tr("app-shell-ui-keyboard-bindings-explicit-remaining-gaps"));
                egui::ScrollArea::vertical()
                    .id_salt("getting_started_keyboard_scroll")
                    .max_height(260.0)
                    .show(ui, |ui| {
                        for line in keyboard_help_lines() {
                            ui.label(line);
                        }
                    });
                if ui.button(tr("app-getting-started-dismiss-label")).clicked() {
                    state.guidance_dismissed = true;
                }
            });
    }

    autosave_preferences_if_changed(state.as_mut(), preferences_autosave.as_mut());

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::verlet::VerletPhase;
    use crate::backend::{
        BackendGeometryAtom, BondOrderEvidence, QuantumBackend, SparseBondOrderEntry,
        SparseBondOrderReport,
    };
    use crate::domain::{
        AnalysisConfidence, AtomId, AtomSpec, BondEndpoints, CommandEffect, ConnectivityStatus,
        NuclearSpecies, QuantumBondOrderObservation,
    };
    use crate::persistence::ValidationIssueKind;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    #[test]
    fn backend_restart_requires_a_change_and_explicit_confirmation() {
        let active = BackendKind::Pyscf;
        let mut state = ShellUiState::default();
        assert!(!open_backend_restart_confirmation(&mut state, active));
        state.pending_backend = BackendKind::Xtb;
        assert!(open_backend_restart_confirmation(&mut state, active));
        assert!(cancel_backend_restart_confirmation(&mut state));
        assert!(!confirm_backend_restart(&mut state, active));
        assert!(open_backend_restart_confirmation(&mut state, active));
        state.pending_backend = active;
        assert!(!confirm_backend_restart(&mut state, active));
        state.packages_changed = true;
        assert!(open_backend_restart_confirmation(&mut state, active));
        assert!(confirm_backend_restart(&mut state, active));
        state.package_busy = true;
        assert!(!backend_restart_action_enabled(&state, active));
    }

    #[test]
    fn restart_persists_backend_to_startup_file_preserving_other_preferences() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("startup.json");
        let mut saved = AppPreferencesDto::new_defaults();
        saved.startup_notice_dismissed = true;
        save_preferences_file(&path, &saved).unwrap();
        let shell = ShellUiState {
            pending_backend: BackendKind::Tblite,
            ..Default::default()
        };
        persist_restart_backend(&shell, &path).unwrap();
        let next = load_preferences_file(&path).unwrap();
        assert_eq!(next.quantum_backend, "tblite");
        assert!(next.startup_notice_dismissed);
    }

    #[test]
    fn package_restart_closes_only_after_replacement_starts() {
        for success in [false, true] {
            let mut app = App::new();
            let window = app.world_mut().spawn(PrimaryWindow).id();
            app.add_message::<WindowCloseRequested>()
                .insert_resource(ShellUiState {
                    packages_changed: true,
                    backend_restart_confirmed: true,
                    ..Default::default()
                })
                .init_resource::<BackendSelectionResource>()
                .insert_resource(BackendRestartLauncher {
                    spawn: Arc::new(move || {
                        if success {
                            Ok(())
                        } else {
                            Err("spawn failed".into())
                        }
                    }),
                })
                .add_systems(
                    Update,
                    (
                        process_backend_restart_requests,
                        handle_window_close_requests,
                    )
                        .chain(),
                );
            app.update();
            assert_eq!(app.world().get::<ClosingWindow>(window).is_some(), success);
            if !success {
                assert_eq!(
                    app.world()
                        .resource::<ShellUiState>()
                        .control_notice
                        .as_deref(),
                    Some("spawn failed")
                );
            }
            app.update();
            assert_eq!(app.world().get_entity(window).is_err(), success);
        }
    }

    #[test]
    fn startup_notice_preference_controls_next_launch() {
        let mut shell = ShellUiState::default();
        assert!(shell.startup_notice_open);
        assert!(!shell.startup_notice_remember);

        shell.startup_notice_dismissed = true;
        let saved = preferences_from_shell(&shell);
        let mut next_launch = ShellUiState::default();
        apply_preferences_to_shell(&saved, &mut next_launch);
        assert!(!next_launch.startup_notice_open);

        let mut show_again = saved;
        show_again.startup_notice_dismissed = false;
        apply_preferences_to_shell(&show_again, &mut next_launch);
        assert!(next_launch.startup_notice_open);
    }

    fn distance_test_session() -> SessionState {
        SessionState::with_settings(
            7,
            ThermostatSettings::default(),
            BondAnalysisMode::DistanceFallback,
            crate::domain::BondAnalysisThresholds::default(),
            MethodMetadata::default(),
        )
    }

    fn unavailable_test_backend_resource_for_kind(kind: BackendKind) -> ActiveBackendResource {
        ActiveBackendResource {
            selected_kind: kind,
            state: ActiveBackendState::Unavailable {
                error: format!("{kind:?} test backend unavailable"),
            },
            ready_computation: None,
            committed_quantum_output: None,
            pending_langevin_rng: None,
            pending_manual_bond_reanalysis: None,
        }
    }

    fn unavailable_test_backend_resource() -> ActiveBackendResource {
        unavailable_test_backend_resource_for_kind(BackendKind::Pyscf)
    }

    fn refresh_test_distance_connectivity(session: &mut SessionState) {
        let provenance = AnalysisProvenance::distance_thresholds("deletion test distance cache")
            .expect("valid deletion-test provenance");
        let generation = CalculationGeneration(session.calculation_generation());
        session
            .update_distance_connectivity(&ReferenceDataLookup, generation, provenance)
            .expect("deletion-test distance connectivity should update");
        assert!(connectivity_is_current(session));
    }

    fn add_test_species(
        session: &mut SessionState,
        protons: u16,
        neutrons: u16,
        position: Position,
    ) -> AtomId {
        let species = NuclearSpecies::new(protons, neutrons).expect("valid test nuclear species");
        let spec = AtomSpec::neutral(species, position, Velocity::zero());
        let outcome = session
            .apply_command(DomainCommand::add_atom(
                spec,
                MultiplicitySelection::AutomaticLowestValid,
            ))
            .expect("test atom addition is valid");
        match outcome.outcome().effect() {
            CommandEffect::AtomAdded { atom_id } => *atom_id,
            other => panic!("unexpected test add-atom effect: {other:?}"),
        }
    }

    fn add_test_hydrogen(session: &mut SessionState, position: Position) -> AtomId {
        add_test_species(session, 1, 0, position)
    }

    #[test]
    fn keyboard_placement_keeps_unoccupied_base_point() {
        let session = distance_test_session();
        let base = Vec3::new(2.0, 0.0, 0.0);

        let point = keyboard_placement_point(&session, base, Vec3::X, Vec3::Y);

        assert_eq!(point, Some(base));
    }

    #[test]
    fn keyboard_placement_offsets_deterministically_when_base_is_occupied() {
        let mut session = distance_test_session();
        add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        add_test_hydrogen(
            &mut session,
            Position::new(1.0, 0.0, 0.0).expect("finite test position"),
        );

        let point = keyboard_placement_point(&session, Vec3::ZERO, Vec3::X, Vec3::Y)
            .expect("a nearby plane position should be available");

        assert_eq!(point, Vec3::Y);
        assert!(session.scene().atoms().all(|atom| {
            atom_world_position(atom.position())
                .expect("test positions are representable")
                .distance(point)
                > KEYBOARD_PLACEMENT_OVERLAP_TOLERANCE_WORLD
        }));
    }

    #[test]
    fn overlapping_placement_is_rejected_before_scene_or_rng_mutation() {
        let mut session = distance_test_session();
        add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        let form = AddAtomForm::quick_add(element_by_number(1).expect("hydrogen data"));
        let scene_before = session.scene().clone();
        let rng_before = session.rng_mut().clone();

        let notice = finish_atom_placement(&mut session, &form, Vec3::ZERO);

        assert!(notice.contains("touches or overlaps"));
        assert!(notice.contains("No atom was added or moved"));
        assert_eq!(session.scene(), &scene_before);
        assert_eq!(*session.rng_mut(), rng_before);
    }

    #[test]
    fn non_overlapping_placement_still_commits_exactly_one_atom() {
        let mut session = distance_test_session();
        add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        let form = AddAtomForm::quick_add(element_by_number(1).expect("hydrogen data"));
        let radius = AtomDisplayRadiusPolicy::default()
            .radius_for_atomic_number(1)
            .expect("hydrogen display radius")
            .radius_world;

        let notice = finish_atom_placement(&mut session, &form, Vec3::new(radius * 2.2, 0.0, 0.0));

        assert!(
            notice.starts_with("Added H-1"),
            "unexpected notice: {notice}"
        );
        assert_eq!(session.scene().atom_count(), 2);
    }

    #[test]
    fn pointer_release_completion_consumes_payload_and_commits_before_stale_reconciliation() {
        let mut machine = begun_placement_machine();
        let mut session = distance_test_session();
        let mut shell = ShellUiState {
            atom_placement_payload: Some(AddAtomForm::quick_add(
                element_by_number(1).expect("hydrogen data"),
            )),
            ..Default::default()
        };
        let mut ghost = PlacementGhostResource::default();
        let ray = InteractionRay::new(Vec3::ZERO, Vec3::Z).expect("valid test ray");

        complete_pointer_placement_release(
            &mut machine,
            Some(ray),
            Vec2::new(50.0, 50.0),
            InputGate::INSIDE_VIEWPORT,
            &mut session,
            &mut shell,
            &mut ghost,
        );

        assert!(!machine.is_active());
        assert!(
            shell.atom_placement_payload.is_none(),
            "the release boundary must consume the payload exactly once"
        );
        assert_eq!(
            session.scene().atom_count(),
            1,
            "a valid pointer drop must commit the atom before inactive-machine cleanup can discard the payload"
        );
        let notice = shell.control_notice.expect("placement notice");
        assert!(
            notice.starts_with("Added H-1"),
            "unexpected notice: {notice}"
        );
    }

    #[test]
    fn right_click_continuation_retains_payload_and_repeated_clicks_commit_same_form() {
        let mut machine = begun_placement_machine();
        let mut session = distance_test_session();
        let mut shell = ShellUiState {
            atom_placement_payload: Some(AddAtomForm::quick_add(
                element_by_number(1).expect("hydrogen data"),
            )),
            ..Default::default()
        };
        let mut ghost = PlacementGhostResource::default();
        let first_ray = InteractionRay::new(Vec3::ZERO, Vec3::Z).expect("valid test ray");

        complete_right_click_placement_activation(
            &mut machine,
            Some(first_ray),
            Vec2::new(50.0, 50.0),
            InputGate::INSIDE_VIEWPORT,
            &mut session,
            &mut shell,
            &mut ghost,
        );

        assert_eq!(session.scene().atom_count(), 1);
        assert!(machine.is_active());
        assert!(machine.is_continuation_active());
        assert!(
            shell.atom_placement_payload.is_some(),
            "a successful continuation activation must retain the validated form"
        );
        let notice = shell
            .control_notice
            .as_deref()
            .expect("continuation notice");
        assert!(
            notice.contains("Repeat placement is active"),
            "unexpected notice: {notice}"
        );

        let second_ray =
            InteractionRay::new(Vec3::new(3.0, 0.0, 0.0), Vec3::Z).expect("valid offset test ray");
        complete_right_click_placement_activation(
            &mut machine,
            Some(second_ray),
            Vec2::new(80.0, 50.0),
            InputGate::INSIDE_VIEWPORT,
            &mut session,
            &mut shell,
            &mut ghost,
        );

        assert_eq!(session.scene().atom_count(), 2);
        assert!(machine.is_active());
        assert!(machine.is_continuation_active());
        assert!(shell.atom_placement_payload.is_some());
    }

    #[test]
    fn right_click_activation_overlap_rejection_keeps_continuation_retryable() {
        let mut machine = begun_placement_machine();
        let ray = InteractionRay::new(Vec3::ZERO, Vec3::Z).expect("valid test ray");
        let occupied = machine
            .active_plane()
            .and_then(|plane| plane.intersect_ray(ray))
            .expect("test ray intersects the captured plane")
            .point;
        let mut session = distance_test_session();
        add_test_hydrogen(
            &mut session,
            Position::new(
                f64::from(occupied.x),
                f64::from(occupied.y),
                f64::from(occupied.z),
            )
            .expect("finite occupied test position"),
        );
        let mut shell = ShellUiState {
            atom_placement_payload: Some(AddAtomForm::quick_add(
                element_by_number(1).expect("hydrogen data"),
            )),
            ..Default::default()
        };
        let mut ghost = PlacementGhostResource::default();

        complete_right_click_placement_activation(
            &mut machine,
            Some(ray),
            Vec2::new(50.0, 50.0),
            InputGate::INSIDE_VIEWPORT,
            &mut session,
            &mut shell,
            &mut ghost,
        );

        assert_eq!(session.scene().atom_count(), 1);
        assert!(machine.is_active());
        assert!(machine.is_continuation_active());
        assert!(
            shell.atom_placement_payload.is_some(),
            "overlap is point-specific and must not invalidate the retained payload"
        );
        let notice = shell
            .control_notice
            .as_deref()
            .expect("overlap failure notice");
        assert!(
            notice.contains("touches or overlaps"),
            "unexpected notice: {notice}"
        );

        let retry_ray =
            InteractionRay::new(Vec3::new(3.0, 0.0, 0.0), Vec3::Z).expect("valid offset retry ray");
        complete_right_click_placement_activation(
            &mut machine,
            Some(retry_ray),
            Vec2::new(80.0, 50.0),
            InputGate::INSIDE_VIEWPORT,
            &mut session,
            &mut shell,
            &mut ghost,
        );
        assert_eq!(
            session.scene().atom_count(),
            2,
            "moving to a non-overlapping point must allow the retained payload to commit"
        );
        assert!(machine.is_continuation_active());
    }

    #[test]
    fn continuation_revalidates_payload_and_ends_when_scene_change_makes_it_invalid() {
        let mut machine = begun_placement_machine();
        let mut session = distance_test_session();
        let mut form = AddAtomForm::detailed_add(element_by_number(1).expect("hydrogen data"));
        form.set_total_multiplicity_mode(MultiplicityInputMode::Manual);
        form.set_total_multiplicity_text("2");
        // One hydrogen electron makes manual total multiplicity 2 valid. After
        // the first atom is committed, a second hydrogen would make the total
        // electron count even and the same manual multiplicity invalid.
        assert!(
            form.validation_errors(0).total_multiplicity().is_none(),
            "test setup form must initially be valid"
        );
        let mut shell = ShellUiState {
            atom_placement_payload: Some(form),
            ..Default::default()
        };
        let mut ghost = PlacementGhostResource::default();
        let first_ray = InteractionRay::new(Vec3::ZERO, Vec3::Z).expect("valid test ray");
        complete_right_click_placement_activation(
            &mut machine,
            Some(first_ray),
            Vec2::new(50.0, 50.0),
            InputGate::INSIDE_VIEWPORT,
            &mut session,
            &mut shell,
            &mut ghost,
        );
        assert_eq!(session.scene().atom_count(), 1);
        assert!(machine.is_continuation_active());

        let second_ray =
            InteractionRay::new(Vec3::new(3.0, 0.0, 0.0), Vec3::Z).expect("valid offset test ray");
        complete_right_click_placement_activation(
            &mut machine,
            Some(second_ray),
            Vec2::new(80.0, 50.0),
            InputGate::INSIDE_VIEWPORT,
            &mut session,
            &mut shell,
            &mut ghost,
        );

        assert_eq!(
            session.scene().atom_count(),
            1,
            "the invalid second payload must not commit an atom"
        );
        assert!(!machine.is_active());
        assert!(shell.atom_placement_payload.is_none());
        let notice = shell.control_notice.expect("form validation notice");
        assert!(
            notice.contains("form is invalid"),
            "unexpected notice: {notice}"
        );
    }

    #[test]
    fn camera_navigation_cancels_established_continuation_and_payload() {
        let mut machine = begun_placement_machine();
        let mut session = distance_test_session();
        let mut shell = ShellUiState {
            atom_placement_payload: Some(AddAtomForm::quick_add(
                element_by_number(1).expect("hydrogen data"),
            )),
            ..Default::default()
        };
        let mut ghost = PlacementGhostResource::default();
        let ray = InteractionRay::new(Vec3::ZERO, Vec3::Z).expect("valid test ray");
        complete_right_click_placement_activation(
            &mut machine,
            Some(ray),
            Vec2::new(50.0, 50.0),
            InputGate::INSIDE_VIEWPORT,
            &mut session,
            &mut shell,
            &mut ghost,
        );
        assert!(machine.is_continuation_active());

        assert!(cancel_placement_for_camera_navigation(
            &mut machine,
            &mut session,
            &mut shell,
            &mut ghost,
        ));

        assert_eq!(session.scene().atom_count(), 1);
        assert!(!machine.is_active());
        assert!(shell.atom_placement_payload.is_none());
        let notice = shell
            .control_notice
            .expect("navigation cancellation notice");
        assert!(
            notice.contains("camera navigation started"),
            "unexpected notice: {notice}"
        );
    }

    fn begun_placement_machine() -> PlacementStateMachine {
        let mut machine = PlacementStateMachine::new();
        let ray = InteractionRay::new(Vec3::ZERO, Vec3::Z).expect("valid test ray");
        let plane = PlacementPlane::camera_facing(&CameraRig::default());
        let effect = machine.handle_event(
            PlacementEvent::Begin {
                position: Vec2::new(50.0, 50.0),
                ray,
                plane,
            },
            InputGate::INSIDE_VIEWPORT,
        );
        assert!(
            machine.is_active(),
            "test setup must begin placement, got {effect:?}"
        );
        machine
    }

    #[test]
    fn camera_navigation_cancels_active_placement_with_shared_rules() {
        let mut machine = begun_placement_machine();
        let mut session = distance_test_session();
        let mut shell = ShellUiState {
            atom_placement_payload: Some(AddAtomForm::quick_add(
                element_by_number(1).expect("hydrogen data"),
            )),
            ..Default::default()
        };
        let mut ghost = PlacementGhostResource::default();

        let cancelled = cancel_placement_for_camera_navigation(
            &mut machine,
            &mut session,
            &mut shell,
            &mut ghost,
        );

        assert!(cancelled);
        assert!(!machine.is_active());
        assert!(
            shell.atom_placement_payload.is_none(),
            "navigation cancellation consumes the payload like every cancellation"
        );
        assert_eq!(ghost.point, None);
        let notice = shell.control_notice.expect("cancellation notice");
        assert!(
            notice.contains("camera navigation started"),
            "keyboard and pointer placement share the navigation-cancellation rule: {notice}"
        );
    }

    #[test]
    fn ghost_preview_uses_candidate_element_radius_and_flags_overlap() {
        let mut session = distance_test_session();
        add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        let shell = ShellUiState {
            atom_placement_payload: Some(AddAtomForm::quick_add(
                element_by_number(6).expect("carbon data"),
            )),
            ..Default::default()
        };
        let mut ghost = PlacementGhostResource::default();
        let carbon_radius = AtomDisplayRadiusPolicy::default()
            .radius_for_atomic_number(6)
            .expect("carbon display radius")
            .radius_world;
        assert!(
            (carbon_radius
                - crate::presentation::geometry::DEFAULT_FALLBACK_ATOM_DISPLAY_RADIUS_WORLD)
                .abs()
                > 1.0e-6,
            "the test is meaningless if the candidate radius equals the fallback"
        );

        update_placement_ghost_preview(&session, &shell, &mut ghost, Vec3::new(30.0, 0.0, 0.0));
        assert_eq!(ghost.radius_world, carbon_radius);
        assert!(
            !ghost.overlap_invalid,
            "a far candidate must preview as valid"
        );

        update_placement_ghost_preview(&session, &shell, &mut ghost, Vec3::ZERO);
        assert!(
            ghost.overlap_invalid,
            "a coincident candidate must preview as overlap-invalid without any commit"
        );
        assert_eq!(session.scene().atom_count(), 1, "preview never mutates");
    }

    #[test]
    fn ghost_preview_without_payload_falls_back_and_stays_valid() {
        let session = distance_test_session();
        let shell = ShellUiState::default();
        let mut ghost = PlacementGhostResource::default();

        update_placement_ghost_preview(&session, &shell, &mut ghost, Vec3::ZERO);

        assert_eq!(
            ghost.radius_world,
            crate::presentation::geometry::DEFAULT_FALLBACK_ATOM_DISPLAY_RADIUS_WORLD
        );
        assert!(!ghost.overlap_invalid);
    }

    #[test]
    fn cursor_loss_preserves_keyboard_placement_only_when_requested() {
        for (preserve, expect_active) in [(true, true), (false, false)] {
            let mut interaction = ViewportInteraction::new();
            let mut tracker = ViewportLeftClickTracker::default();
            let mut machine = begun_placement_machine();
            let mut ghost = PlacementGhostResource::default();
            let mut shell = ShellUiState {
                atom_placement_payload: Some(AddAtomForm::quick_add(
                    element_by_number(1).expect("hydrogen data"),
                )),
                ..Default::default()
            };
            let mut context_menu = ContextMenuState::default();
            let mut session = distance_test_session();

            reset_transient_input_on_loss(
                &mut interaction,
                &mut tracker,
                &mut machine,
                &mut ghost,
                &mut shell,
                &mut context_menu,
                &mut session,
                "test cursor loss",
                false,
                preserve,
            );

            assert_eq!(
                machine.is_active(),
                expect_active,
                "preserve={preserve}: keyboard-driven placement survives cursor loss only when the modality flag says it is keyboard-driven"
            );
            assert_eq!(
                shell.atom_placement_payload.is_some(),
                expect_active,
                "preserve={preserve}: the shared payload survives exactly with the machine"
            );
        }
    }

    #[test]
    fn escape_ordering_cancels_placement_before_transient_dialogs() {
        // Pin the documented Escape ordering at the state level it manipulates:
        // an active placement machine is the first cancellation target, ahead
        // of exit/scene-load confirmation, menus, panels, guidance, and focus.
        // The keyboard aim resource reconciles to the terminated machine, so
        // crosshair mode ends through this same single path.
        let mut machine = begun_placement_machine();
        let effect = machine.handle_event(PlacementEvent::Cancel, InputGate::INSIDE_VIEWPORT);
        assert_eq!(
            effect,
            PlacementEffect::Cancelled {
                reason: crate::interaction::PlacementCancelReason::UserCancelled,
            }
        );
        assert!(!machine.is_active());
    }

    #[test]
    fn xtb_element_contract_text_reports_exact_static_exclusion_without_support_claim() {
        let text = backend_element_contract_text(BackendKind::Xtb, 87);

        assert!(text.contains("xTB GFN2-xTB static input exclusion"));
        assert!(text.contains("native xTB GFN2 supports only elements with 1 <= Z <= 86"));
        assert!(text.contains("definite adapter-input rejection"));
        assert!(!text.contains("supported by"));
        assert!(!text.contains("validated"));
    }

    #[test]
    fn no_known_element_exclusion_text_is_explicitly_not_support_or_validation() {
        let text = backend_element_contract_text(BackendKind::Pyscf, 6);

        assert!(text.contains("No known static input exclusions for PySCF B3LYP/def2-SVP"));
        assert!(text.contains("support has not been evaluated"));
    }

    #[test]
    fn pending_backend_element_text_is_restart_only_and_separate_from_active_contract() {
        let text =
            active_and_pending_backend_element_text(BackendKind::Xtb, BackendKind::Pyscf, 87);

        assert!(text.contains("Active process backend — xTB GFN2-xTB static input exclusion"));
        assert!(text.contains(
            "Pending restart preference — No known static input exclusions for PySCF B3LYP/def2-SVP"
        ));
        assert!(text.contains("does not change calculations in this process"));
        assert!(text.contains("applies only after restart"));
    }

    #[test]
    fn same_active_and_pending_backend_element_text_does_not_duplicate_contract() {
        let text =
            active_and_pending_backend_element_text(BackendKind::Pyscf, BackendKind::Pyscf, 6);

        assert!(text.starts_with("Active process backend — "));
        assert!(!text.contains("Pending restart preference"));
    }

    #[test]
    fn element_legend_groups_scene_atoms_and_keeps_text_as_noncolor_cue() {
        let mut session = distance_test_session();
        add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        add_test_hydrogen(
            &mut session,
            Position::new(1.0, 0.0, 0.0).expect("finite test position"),
        );
        add_test_species(
            &mut session,
            6,
            6,
            Position::new(2.0, 0.0, 0.0).expect("finite test position"),
        );

        let entries = scene_element_legend_entries(session.scene());

        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].symbol, "H");
        assert_eq!(entries[0].name, "hydrogen");
        assert_eq!(entries[0].atom_count, 2);
        assert_eq!(entries[1].symbol, "C");
        assert_eq!(entries[1].name, "carbon");
        assert_eq!(entries[1].atom_count, 1);
        assert_eq!(
            element_legend_entry_text(&entries[0]),
            "H hydrogen (Z = 1): 2 atoms"
        );
        assert_eq!(
            element_legend_entry_text(&entries[1]),
            "C carbon (Z = 6): 1 atom"
        );
        assert!(entries.iter().all(|entry| entry.color.is_some()));
    }

    #[test]
    fn atom_element_label_identifies_only_nuclear_element_symbol() {
        let mut session = distance_test_session();
        let atom_id = add_test_species(
            &mut session,
            6,
            6,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        let atom = *session.scene().atom(atom_id).expect("test atom exists");

        assert_eq!(atom_element_label_text(&atom), "C");
    }

    #[test]
    fn atom_delete_helper_uses_validated_single_atom_command_and_reports_bookkeeping() {
        let mut session = distance_test_session();
        let atom_id = add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        let mut focus_model = FocusModel::default();
        let mut state = ShellUiState::default();
        let mut backend = unavailable_test_backend_resource();

        assert!(delete_focused_target_with_notice(
            &mut session,
            &mut focus_model,
            &mut state,
            &mut backend,
            FocusedDeletionTarget::Atom { atom_id },
        ));

        assert_eq!(session.scene().atom_count(), 0);
        assert!(state.scene_dirty);
        let notice = state
            .control_notice
            .as_deref()
            .expect("successful deletion explains the input bookkeeping rule");
        assert!(notice.contains("automatic lowest-valid input rule"));
    }

    #[test]
    fn atom_delete_helper_rejects_missing_atom_without_scene_mutation() {
        let mut session = distance_test_session();
        let missing = AtomId::new(99).expect("nonzero test atom ID");
        let revision_before = session.scene().structure_revision();
        let mut focus_model = FocusModel::default();
        let mut state = ShellUiState::default();
        let mut backend = unavailable_test_backend_resource();

        assert!(!delete_focused_target_with_notice(
            &mut session,
            &mut focus_model,
            &mut state,
            &mut backend,
            FocusedDeletionTarget::Atom { atom_id: missing },
        ));

        assert_eq!(session.scene().structure_revision(), revision_before);
        assert!(!state.scene_dirty);
        assert!(
            state
                .control_notice
                .as_deref()
                .is_some_and(|notice| notice.contains("Could not delete"))
        );
    }

    #[test]
    fn focused_deletion_target_derives_complete_current_connected_component() {
        let mut session = distance_test_session();
        let first = add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        let second = add_test_hydrogen(
            &mut session,
            Position::new(0.5, 0.0, 0.0).expect("finite test position"),
        );
        let disconnected = add_test_hydrogen(
            &mut session,
            Position::new(10.0, 0.0, 0.0).expect("finite test position"),
        );
        refresh_test_distance_connectivity(&mut session);

        assert_eq!(
            focused_deletion_target(&session, &Focus::Atom(interaction_atom_id(first))),
            Ok(Some(FocusedDeletionTarget::Atom { atom_id: first }))
        );
        // Deliberately use a stale/incomplete focus member snapshot containing
        // only the anchor. The deletion resolver must follow the live anchored
        // component, not trust that cached snapshot as a second selection model.
        let molecule_focus = Focus::Molecule {
            anchor: interaction_atom_id(first),
            members: [interaction_atom_id(first)].into_iter().collect(),
        };
        assert_eq!(
            focused_deletion_target(&session, &molecule_focus),
            Ok(Some(FocusedDeletionTarget::Molecule {
                atom_ids: vec![first, second],
            }))
        );
        assert_ne!(first, disconnected);
        assert_eq!(
            focused_deletion_target(&session, &Focus::Empty),
            Ok(None),
            "empty space has no object deletion target"
        );

        session
            .apply_command(DomainCommand::move_atom(
                first,
                Position::new(0.1, 0.0, 0.0).expect("finite moved position"),
            ))
            .expect("test move should be valid");
        assert!(matches!(
            focused_deletion_target(&session, &molecule_focus),
            Err(FocusedDeletionError::MoleculeConnectivityNotCurrent(_))
        ));
    }

    #[test]
    fn molecule_delete_helper_deletes_component_as_one_undoable_edit_and_clears_focus() {
        let mut session = distance_test_session();
        let first = add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        let second = add_test_hydrogen(
            &mut session,
            Position::new(0.5, 0.0, 0.0).expect("finite test position"),
        );
        let disconnected = add_test_hydrogen(
            &mut session,
            Position::new(10.0, 0.0, 0.0).expect("finite test position"),
        );
        refresh_test_distance_connectivity(&mut session);
        let molecule_focus = Focus::Molecule {
            anchor: interaction_atom_id(first),
            members: [interaction_atom_id(first), interaction_atom_id(second)]
                .into_iter()
                .collect(),
        };
        let target = focused_deletion_target(&session, &molecule_focus)
            .expect("current molecule focus should resolve")
            .expect("molecule focus should have a deletion target");
        let mut focus_model = FocusModel::default();
        focus_model.set_focus(molecule_focus);
        let mut state = ShellUiState::default();
        let mut backend = unavailable_test_backend_resource();

        assert!(delete_focused_target_with_notice(
            &mut session,
            &mut focus_model,
            &mut state,
            &mut backend,
            target,
        ));

        assert_eq!(session.scene().atom_count(), 1);
        assert!(session.scene().atom(disconnected).is_some());
        assert!(focus_model.focus().is_empty());
        assert!(state.scene_dirty);
        assert!(
            state
                .control_notice
                .as_deref()
                .is_some_and(|notice| notice.contains("one authoritative edit"))
        );

        session
            .undo()
            .expect("the component deletion must be a single zero-time undo entry");
        assert_eq!(session.scene().atom_count(), 3);
        assert!(session.scene().atom(first).is_some());
        assert!(session.scene().atom(second).is_some());
        session.redo().expect("the component deletion should redo");
        assert_eq!(session.scene().atom_count(), 1);
    }

    #[test]
    fn clear_scene_helper_deletes_all_atoms_as_one_undoable_empty_scene_edit() {
        let mut session = distance_test_session();
        let first = add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        let second = add_test_hydrogen(
            &mut session,
            Position::new(0.74, 0.0, 0.0).expect("finite test position"),
        );
        let mut focus_model = FocusModel::default();
        focus_model.set_focus(Focus::Atom(interaction_atom_id(first)));
        let mut state = ShellUiState::default();
        let mut backend = unavailable_test_backend_resource();
        let generation_before = session.calculation_generation();
        let _ = session
            .controller_mut()
            .advance_wall_clock(Duration::from_nanos(1));
        let playback_before = session.controller().playback_state();
        let uncommitted_before = session.controller().uncommitted_step_count();
        assert!(uncommitted_before > 0);

        assert!(clear_authoritative_scene_with_notice(
            &mut session,
            &mut focus_model,
            &mut state,
            &mut backend,
            false,
        ));

        assert_eq!(session.scene().atom_count(), 0);
        assert_eq!(session.scene().electronic_state().total_electron_count(), 0);
        assert_eq!(session.calculation_generation(), generation_before + 1);
        assert_eq!(session.controller().playback_state(), playback_before);
        assert_eq!(playback_before, PlaybackState::Running);
        assert_eq!(
            session.controller().uncommitted_step_count(),
            uncommitted_before,
            "clearing the scene must not drop or skip uncommitted integration bookkeeping"
        );
        assert!(focus_model.focus().is_empty());
        assert!(state.scene_dirty);
        assert!(
            state
                .control_notice
                .as_deref()
                .is_some_and(|notice| notice.contains("one authoritative edit"))
        );

        session.undo().expect("clear-scene edit should undo once");
        assert_eq!(session.scene().atom_count(), 2);
        assert!(session.scene().atom(first).is_some());
        assert!(session.scene().atom(second).is_some());
        session.redo().expect("clear-scene edit should redo");
        assert_eq!(session.scene().atom_count(), 0);
        assert_eq!(session.controller().simulation_time().as_f64(), 0.0);
    }

    #[test]
    fn clear_scene_helper_refuses_empty_scene_and_active_placement_without_mutation() {
        let mut session = distance_test_session();
        let revision_before = session.scene().structure_revision();
        let generation_before = session.calculation_generation();
        let mut focus_model = FocusModel::default();
        let mut state = ShellUiState::default();
        let mut backend = unavailable_test_backend_resource();

        assert!(!clear_authoritative_scene_with_notice(
            &mut session,
            &mut focus_model,
            &mut state,
            &mut backend,
            false,
        ));
        assert_eq!(session.scene().structure_revision(), revision_before);
        assert_eq!(session.calculation_generation(), generation_before);
        assert!(!state.scene_dirty);

        add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        let revision_before = session.scene().structure_revision();
        assert!(!clear_authoritative_scene_with_notice(
            &mut session,
            &mut focus_model,
            &mut state,
            &mut backend,
            true,
        ));
        assert_eq!(session.scene().structure_revision(), revision_before);
        assert_eq!(session.scene().atom_count(), 1);
    }

    #[test]
    fn egui_cursor_conversion_separates_window_scale_from_ui_zoom() {
        assert_eq!(
            cursor_position_in_egui_points(Vec2::new(10.0, 20.0), 2.0, 4.0),
            Vec2::new(5.0, 10.0)
        );
        assert_eq!(
            cursor_position_in_egui_points(Vec2::new(10.0, 20.0), 2.0, 2.0),
            Vec2::new(10.0, 20.0)
        );
        assert_eq!(
            cursor_position_in_egui_points(Vec2::new(10.0, 20.0), 2.0, 0.0),
            Vec2::new(10.0, 20.0)
        );
    }

    #[test]
    fn new_application_session_defaults_to_quantum_connectivity_mode() {
        let session = SessionResource::new();
        assert_eq!(session.0.bond_analysis_mode(), BondAnalysisMode::Quantum);
        assert_eq!(session.0.scene().atom_count(), 0);
    }

    #[test]
    fn analysis_configuration_change_invalidates_connectivity_cache_generation() {
        let mut session = distance_test_session();
        let provenance = AnalysisProvenance::distance_thresholds("test provenance")
            .expect("test provenance should be valid");
        let generation = CalculationGeneration(session.calculation_generation());
        session
            .update_distance_connectivity(&ReferenceDataLookup, generation, provenance.clone())
            .expect("empty distance connectivity update should succeed");
        assert!(connectivity_is_current(&session));
        let generation_before_threshold_change = session.calculation_generation();

        let changed_thresholds = crate::domain::BondAnalysisThresholds::new(
            BondOrder::new(0.30).expect("valid quantum formation threshold"),
            BondOrder::new(0.25).expect("valid quantum removal threshold"),
            UnitlessRatio::new(1.10).expect("valid distance formation threshold"),
            UnitlessRatio::new(1.30).expect("valid distance removal threshold"),
        )
        .expect("threshold ordering should be valid");
        assert!(session.set_bond_analysis_thresholds(changed_thresholds));
        assert_eq!(
            session.calculation_generation(),
            generation_before_threshold_change,
            "analysis configuration must not invalidate force-calculation generation"
        );
        assert!(!connectivity_is_current(&session));
        let warning = shell_connectivity_currentness_warning(&session)
            .expect("superseded thresholds need an explicit currentness warning");
        assert!(warning.contains("cached hysteresis thresholds"));
        assert!(warning.contains("do not match the active hysteresis thresholds"));
        assert!(warning.contains("must not be presented as current"));

        let refreshed_generation = CalculationGeneration(session.calculation_generation());
        session
            .update_distance_connectivity(&ReferenceDataLookup, refreshed_generation, provenance)
            .expect("refreshed distance connectivity update should succeed");
        assert!(connectivity_is_current(&session));
        assert!(shell_connectivity_currentness_warning(&session).is_none());
    }

    #[test]
    fn quantum_mode_is_not_current_for_distance_connectivity_cache() {
        let mut session = distance_test_session();
        let provenance = AnalysisProvenance::distance_thresholds("test provenance")
            .expect("test provenance should be valid");
        let generation = CalculationGeneration(session.calculation_generation());
        session
            .update_distance_connectivity(&ReferenceDataLookup, generation, provenance)
            .expect("empty distance connectivity update should succeed");
        assert!(connectivity_is_current(&session));

        assert!(session.set_bond_analysis_mode(BondAnalysisMode::Quantum));
        assert!(!connectivity_is_current(&session));
        let warning = shell_connectivity_currentness_warning(&session)
            .expect("wrong-mode connectivity needs an explicit currentness warning");
        assert!(warning.contains("cached analysis mode is distance-threshold fallback"));
        assert!(warning.contains("not the active analysis configuration"));
    }

    #[test]
    fn quantum_connectivity_notice_distinguishes_sparse_unobserved_removals() {
        let mut session = distance_test_session();
        let first = add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        let second = add_test_hydrogen(
            &mut session,
            Position::new(1.0, 0.0, 0.0).expect("finite test position"),
        );
        let endpoints = BondEndpoints::new(first, second).expect("distinct test endpoints");
        let provenance =
            AnalysisProvenance::quantum_backend("test-backend", "test-version", "test-method")
                .expect("valid quantum test provenance");
        let generation = CalculationGeneration(session.calculation_generation());
        session
            .update_quantum_connectivity(
                [QuantumBondOrderObservation {
                    endpoints,
                    order: BondOrder::new(0.5).expect("valid test bond order"),
                    confidence: AnalysisConfidence::Unknown,
                }],
                generation,
                provenance.clone(),
            )
            .expect("initial quantum observation should update connectivity");

        let report = session
            .update_quantum_connectivity(
                Vec::<QuantumBondOrderObservation>::new(),
                generation,
                provenance,
            )
            .expect("sparse empty evidence should update connectivity honestly");
        assert_eq!(report.removed_observed_count(), 0);
        assert_eq!(report.removed_unobserved_count(), 1);

        let notice = quantum_connectivity_update_notice(&report, &[]);
        assert!(
            notice.contains("1 unobserved sparse-omission removal"),
            "notice must surface sparse omission bookkeeping: {notice}"
        );
        assert!(
            notice.contains("not measured low bond orders"),
            "notice must not let omission sound like measured chemistry: {notice}"
        );
    }

    fn quantum_test_session() -> SessionState {
        SessionState::with_settings(
            7,
            ThermostatSettings::default(),
            BondAnalysisMode::Quantum,
            crate::domain::BondAnalysisThresholds::default(),
            MethodMetadata::default(),
        )
    }

    /// Builds a quantum-mode session with two hydrogens whose committed
    /// quantum connectivity is current. Exactly one derived bond of the
    /// supplied order exists when that order clears the default formation
    /// threshold; a lower measured order honestly produces no bond at all.
    fn quantum_bonded_test_session(
        first_position: Position,
        second_position: Position,
        order: f64,
    ) -> SessionState {
        let mut session = quantum_test_session();
        let first = add_test_hydrogen(&mut session, first_position);
        let second = add_test_hydrogen(&mut session, second_position);
        let endpoints = BondEndpoints::new(first, second).expect("distinct test endpoints");
        let provenance =
            AnalysisProvenance::quantum_backend("test-backend", "test-version", "test-method")
                .expect("valid quantum test provenance");
        let generation = CalculationGeneration(session.calculation_generation());
        session
            .update_quantum_connectivity(
                [QuantumBondOrderObservation {
                    endpoints,
                    order: BondOrder::new(order).expect("valid test bond order"),
                    confidence: AnalysisConfidence::Unknown,
                }],
                generation,
                provenance,
            )
            .expect("quantum observation should update connectivity");
        assert!(
            connectivity_is_current(&session),
            "test setup must produce exactly current quantum connectivity"
        );
        session
    }

    #[test]
    fn bond_order_labels_are_generated_for_current_quantum_connectivity() {
        let session = quantum_bonded_test_session(
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
            Position::new(2.0, 0.0, 0.0).expect("finite test position"),
            1.5,
        );

        let candidates = bond_order_label_candidates(&session);

        assert_eq!(candidates.len(), 1);
        let candidate = candidates[0];
        // Positions are in angstroms and the world conversion is 1 Å = 1
        // world unit, so the midpoint of (0, 0, 0) and (2, 0, 0) is exact in
        // f32. This is the same midpoint the cylinder transform computes.
        assert_eq!(candidate.midpoint_world, Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(candidate.order.value(), 1.5);
        // The overlay text is the fixed six-decimal exact readout shared with
        // the bond inspector.
        assert_eq!(
            crate::presentation::ui_common::format_bond_order_value(candidate.order),
            "1.500000"
        );
        assert_eq!(
            crate::presentation::ui_common::format_bond_order_value(
                BondOrder::new(0.3000004).expect("valid bond order")
            ),
            "0.300000",
            "fixed six-decimal formatting rounds trailing digits exactly like the inspector readout"
        );
    }

    #[test]
    fn bond_order_label_midpoint_tracks_asymmetric_endpoint_positions() {
        let session = quantum_bonded_test_session(
            Position::new(1.0, 2.0, 3.0).expect("finite test position"),
            Position::new(3.0, 0.0, 1.0).expect("finite test position"),
            0.75,
        );

        let candidates = bond_order_label_candidates(&session);

        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].midpoint_world, Vec3::new(2.0, 1.0, 2.0));
        assert_eq!(candidates[0].order.value(), 0.75);
    }

    #[test]
    fn bond_order_labels_fail_closed_when_never_analyzed() {
        let mut session = quantum_test_session();
        add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        add_test_hydrogen(
            &mut session,
            Position::new(2.0, 0.0, 0.0).expect("finite test position"),
        );
        assert!(!connectivity_is_current(&session));

        assert!(bond_order_label_candidates(&session).is_empty());
    }

    #[test]
    fn bond_order_labels_fail_closed_for_distance_fallback_connectivity() {
        // Even a current distance-fallback cache with an actual bond in it is
        // never labeled: distance geometry carries no quantum order, so a
        // number here would fabricate backend evidence.
        let mut session = distance_test_session();
        add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        add_test_hydrogen(
            &mut session,
            Position::new(0.5, 0.0, 0.0).expect("finite test position"),
        );
        refresh_test_distance_connectivity(&mut session);
        assert!(
            session.scene().derived_connectivity().len() == 1,
            "test setup must produce a real distance-fallback bond so the \
             fail-closed assertion is not vacuous"
        );
        assert!(connectivity_is_current(&session));

        assert!(bond_order_label_candidates(&session).is_empty());
    }

    #[test]
    fn bond_order_labels_fail_closed_for_mode_mismatched_quantum_cache() {
        // A quantum-mode cache presented while the active configuration is
        // distance fallback is mode mismatched and therefore not current.
        let mut session = quantum_bonded_test_session(
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
            Position::new(2.0, 0.0, 0.0).expect("finite test position"),
            1.5,
        );
        assert_eq!(bond_order_label_candidates(&session).len(), 1);

        assert!(session.set_bond_analysis_mode(BondAnalysisMode::DistanceFallback));
        assert!(!connectivity_is_current(&session));

        assert!(bond_order_label_candidates(&session).is_empty());
    }

    #[test]
    fn bond_order_labels_fail_closed_for_threshold_mismatch() {
        // The active mode is still quantum and the cache is still
        // structurally fresh, but the analysis was computed with different
        // hysteresis thresholds: not current, never labeled.
        let mut session = quantum_bonded_test_session(
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
            Position::new(2.0, 0.0, 0.0).expect("finite test position"),
            1.5,
        );
        assert_eq!(bond_order_label_candidates(&session).len(), 1);

        let changed_thresholds = crate::domain::BondAnalysisThresholds::new(
            BondOrder::new(0.40).expect("valid quantum formation threshold"),
            BondOrder::new(0.35).expect("valid quantum removal threshold"),
            UnitlessRatio::new(1.20).expect("valid distance formation threshold"),
            UnitlessRatio::new(1.30).expect("valid distance removal threshold"),
        )
        .expect("threshold ordering should be valid");
        assert!(session.set_bond_analysis_thresholds(changed_thresholds));
        assert!(!connectivity_is_current(&session));

        assert!(bond_order_label_candidates(&session).is_empty());
    }

    #[test]
    fn bond_order_labels_fail_closed_for_structurally_stale_connectivity() {
        let mut session = quantum_bonded_test_session(
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
            Position::new(2.0, 0.0, 0.0).expect("finite test position"),
            1.5,
        );
        assert_eq!(bond_order_label_candidates(&session).len(), 1);

        // An authoritative structural edit makes the analyzed cache describe a
        // scene that no longer exists; the edit also invalidates the
        // calculation generation. Neither mismatch may be labeled.
        add_test_hydrogen(
            &mut session,
            Position::new(4.0, 0.0, 0.0).expect("finite test position"),
        );
        assert!(!connectivity_is_current(&session));

        assert!(bond_order_label_candidates(&session).is_empty());
    }

    #[test]
    fn bond_order_labels_never_come_from_the_display_only_cache() {
        // The display-only cache is retained approximate geometry for showing
        // while fresh analysis is pending; it is not current quantum-mode
        // domain connectivity and must not acquire numeric order labels even
        // when it is generation-current.
        let mut session = quantum_test_session();
        let first = add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        let second = add_test_hydrogen(
            &mut session,
            Position::new(2.0, 0.0, 0.0).expect("finite test position"),
        );
        let endpoints = BondEndpoints::new(first, second).expect("distinct test endpoints");
        let generation = session.calculation_generation();
        let cache = crate::session::DisplayConnectivityCache::new(
            generation,
            vec![
                crate::session::DisplayCachedBond::new(endpoints, 1.5)
                    .expect("valid test display cache bond"),
            ],
        )
        .expect("valid test display cache");
        session
            .set_display_connectivity_cache(cache)
            .expect("test display cache installs for the current generation");
        assert!(session.display_connectivity_cache_is_current());

        assert!(bond_order_label_candidates(&session).is_empty());
    }

    #[test]
    fn bond_order_labels_do_not_fabricate_bonds_below_the_formation_threshold() {
        // A measured low order below the formation threshold produces no
        // derived bond at all. Even with perfectly current connectivity there
        // is then nothing to label — and certainly no invented zero.
        let session = quantum_bonded_test_session(
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
            Position::new(2.0, 0.0, 0.0).expect("finite test position"),
            0.1,
        );
        assert_eq!(session.scene().derived_connectivity().len(), 0);
        assert!(connectivity_is_current(&session));

        assert!(bond_order_label_candidates(&session).is_empty());
    }

    #[test]
    fn unsupported_charge_label_preference_is_normalized_off_while_bond_colors_round_trip() {
        let mut preferences = AppPreferencesDto::new_defaults();
        preferences.periodic_table_panel_open = false;
        preferences.inspector_panel_open = false;
        preferences.guidance_dismissed = true;
        preferences.display.show_bonds = false;
        preferences.display.color_bonds = true;
        preferences.display.show_bond_orders = true;
        preferences.display.show_atom_labels = true;
        preferences.display.show_charge_labels = true;
        let mut state = ShellUiState::default();

        assert!(apply_preferences_to_shell(&preferences, &mut state));
        assert!(!state.periodic_table_open);
        assert!(!state.inspector_open);
        assert!(state.guidance_dismissed);
        assert!(!state.show_bonds);
        assert!(
            state.color_bonds,
            "bond-order coloring is implemented and must round-trip instead of being normalized off"
        );
        assert!(
            state.show_bond_orders,
            "bond-order labels are implemented visualization state, so this supported preference must round-trip"
        );
        assert!(
            state.show_atom_labels,
            "element-symbol labels are now an implemented non-color identification renderer, so this supported preference must round-trip"
        );
        assert!(!state.show_charge_labels);
    }

    #[test]
    fn supported_display_preferences_do_not_report_normalization() {
        let mut preferences = AppPreferencesDto::new_defaults();
        preferences.display.show_bonds = false;
        preferences.display.color_bonds = true;
        let mut state = ShellUiState::default();

        assert!(!apply_preferences_to_shell(&preferences, &mut state));
        assert!(!state.show_bonds);
        assert!(state.color_bonds);
    }

    #[test]
    fn bond_order_label_preference_round_trips_through_shell_and_file() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("preferences.json");
        let state = ShellUiState {
            show_bond_orders: true,
            ..Default::default()
        };

        let preferences = preferences_from_shell(&state);
        assert!(preferences.display.show_bond_orders);
        save_preferences_file(&path, &preferences).expect("preferences save");
        let loaded = load_preferences_file(&path).expect("saved preferences load");
        let mut restored = ShellUiState::default();
        apply_preferences_to_shell(&loaded, &mut restored);
        assert!(restored.show_bond_orders);
        assert_eq!(preferences_from_shell(&restored), preferences);

        // The feature defaults off everywhere: a fresh shell, a fresh
        // preferences document, and a migrated legacy document never invent
        // numeric bond-order labels.
        assert!(!ShellUiState::default().show_bond_orders);
        assert!(!AppPreferencesDto::new_defaults().display.show_bond_orders);
        let mut absent = ShellUiState {
            show_bond_orders: true,
            ..Default::default()
        };
        apply_preferences_to_shell(&AppPreferencesDto::new_defaults(), &mut absent);
        assert!(!absent.show_bond_orders);
    }

    #[test]
    fn preference_change_is_autosaved_to_versioned_file() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("preferences.json");
        let mut state = ShellUiState {
            preferences_path_text: path.to_string_lossy().into_owned(),
            ..Default::default()
        };
        let initial = preferences_from_shell(&state);
        let mut autosave = PreferencesAutosaveState {
            last_saved: Some(initial),
            last_saved_path: Some(state.preferences_path_text.clone()),
            failed_attempt: None,
        };

        state.show_bonds = false;
        state.color_bonds = true;
        state.show_bond_orders = true;
        autosave_preferences_if_changed(&mut state, &mut autosave);

        assert_eq!(
            autosave.last_saved.as_ref(),
            Some(&preferences_from_shell(&state))
        );
        assert!(autosave.failed_attempt.is_none());
        let loaded = load_preferences_file(&path).expect("autosaved preferences load");
        assert!(!loaded.display.show_bonds);
        assert!(loaded.display.color_bonds);
        assert!(
            loaded.display.show_bond_orders,
            "an implemented bond-order label toggle flipped in the shell must reach the autosaved file"
        );
        assert!(!loaded.display.show_atom_labels);
        assert!(!loaded.display.show_charge_labels);
    }

    #[test]
    fn autosave_normalizes_whitespace_around_the_confirmed_preferences_path() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("preferences.json");
        let canonical_path = path.to_string_lossy().into_owned();
        let mut state = ShellUiState {
            preferences_path_text: format!("  {canonical_path}  "),
            ..Default::default()
        };
        let initial = preferences_from_shell(&state);
        let mut autosave = PreferencesAutosaveState {
            last_saved: Some(initial),
            last_saved_path: Some(canonical_path),
            failed_attempt: None,
        };

        state.show_bonds = false;
        autosave_preferences_if_changed(&mut state, &mut autosave);

        assert!(autosave.failed_attempt.is_none());
        assert_eq!(
            autosave.last_saved_path.as_deref(),
            Some(state.preferences_path_text.trim())
        );
        let loaded = load_preferences_file(&path).expect("autosaved preferences load");
        assert!(!loaded.display.show_bonds);
    }

    #[test]
    fn autosave_does_not_overwrite_an_unconfirmed_new_preferences_path() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let original_path = directory.path().join("original.json");
        let redirected_path = directory.path().join("redirected.json");
        let mut state = ShellUiState {
            preferences_path_text: original_path.to_string_lossy().into_owned(),
            ..Default::default()
        };
        let initial = preferences_from_shell(&state);
        let mut autosave = PreferencesAutosaveState {
            last_saved: Some(initial.clone()),
            last_saved_path: Some(state.preferences_path_text.clone()),
            failed_attempt: None,
        };

        state.preferences_path_text = redirected_path.to_string_lossy().into_owned();
        state.show_bonds = false;
        autosave_preferences_if_changed(&mut state, &mut autosave);

        assert!(!redirected_path.exists());
        assert_eq!(autosave.last_saved.as_ref(), Some(&initial));
        assert!(autosave.failed_attempt.is_none());
    }

    #[test]
    fn backend_preference_strings_map_exactly() {
        let mut state = ShellUiState::default();
        assert_eq!(state.pending_backend, BackendKind::Pyscf);
        assert_eq!(preferences_from_shell(&state).quantum_backend, "pyscf");

        state.pending_backend = BackendKind::Xtb;
        assert_eq!(preferences_from_shell(&state).quantum_backend, "xtb");
        state.pending_backend = BackendKind::Tblite;
        assert_eq!(preferences_from_shell(&state).quantum_backend, "tblite");

        let mut preferences = AppPreferencesDto::new_defaults();
        preferences.quantum_backend = "xtb".to_owned();
        let mut applied = ShellUiState::default();
        apply_preferences_to_shell(&preferences, &mut applied);
        assert_eq!(applied.pending_backend, BackendKind::Xtb);

        preferences.quantum_backend = "tblite".to_owned();
        apply_preferences_to_shell(&preferences, &mut applied);
        assert_eq!(applied.pending_backend, BackendKind::Tblite);

        preferences.quantum_backend = "pyscf".to_owned();
        apply_preferences_to_shell(&preferences, &mut applied);
        assert_eq!(applied.pending_backend, BackendKind::Pyscf);
    }

    #[test]
    fn tblite_backend_choice_is_textually_limited_and_yellow() {
        assert_eq!(
            backend_choice_color(BackendKind::Tblite),
            Some(egui::Color32::YELLOW),
            "tblite uses yellow only as a supplementary feature-difference cue"
        );
        assert_eq!(backend_choice_color(BackendKind::Pyscf), None);
        assert_eq!(backend_choice_color(BackendKind::Xtb), None);

        let label = backend_choice_label(BackendKind::Tblite);
        assert!(label.text().contains("tblite"));
        assert!(label.text().contains("in-process"));
        assert!(label.text().contains("different limits"));
        assert!(
            !label.text().contains("unavailable"),
            "the compiled backend must not be mislabeled as unavailable: {}",
            label.text()
        );
    }

    #[test]
    fn xtb_temperature_preference_round_trips_through_shell_and_file() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("preferences.json");
        let state = ShellUiState {
            pending_xtb_electronic_temperature_override_kelvin: Some(1500.0),
            ..Default::default()
        };

        let preferences = preferences_from_shell(&state);
        assert_eq!(
            preferences.xtb_electronic_temperature_override_kelvin,
            Some(1500.0)
        );
        save_preferences_file(&path, &preferences).expect("preferences save");
        let loaded = load_preferences_file(&path).expect("saved preferences load");
        let mut restored = ShellUiState::default();
        apply_preferences_to_shell(&loaded, &mut restored);
        assert_eq!(
            restored.pending_xtb_electronic_temperature_override_kelvin,
            Some(1500.0)
        );
        assert_eq!(preferences_from_shell(&restored), preferences);

        let mut absent = ShellUiState::default();
        apply_preferences_to_shell(&AppPreferencesDto::new_defaults(), &mut absent);
        assert_eq!(
            absent.pending_xtb_electronic_temperature_override_kelvin,
            None
        );
        assert_eq!(
            preferences_from_shell(&absent).xtb_electronic_temperature_override_kelvin,
            None
        );
    }

    #[test]
    fn xtb_temperature_restart_warning_preserves_explicit_versus_absent_provenance() {
        assert!(
            xtb_etemp_restart_warning(BackendKind::Xtb, BackendKind::Xtb, None, None).is_none()
        );
        assert!(
            xtb_etemp_restart_warning(BackendKind::Xtb, BackendKind::Xtb, Some(300.0), Some(300.0))
                .is_none()
        );
        assert!(
            xtb_etemp_restart_warning(BackendKind::Pyscf, BackendKind::Xtb, None, Some(900.0))
                .is_none()
        );
        assert!(
            xtb_etemp_restart_warning(BackendKind::Xtb, BackendKind::Pyscf, None, Some(900.0))
                .is_none(),
            "when the next restart leaves xTB, the backend warning rather than a temperature warning is the accurate scope"
        );

        let warning =
            xtb_etemp_restart_warning(BackendKind::Xtb, BackendKind::Xtb, None, Some(300.0))
                .expect("absent flag and explicit 300 K are distinct provenance");
        assert!(warning.contains("no --etemp flag"));
        assert!(warning.contains("explicit --etemp 300 K"));
        assert!(warning.contains("restart"));
    }

    #[test]
    fn total_multiplicity_text_validation_enforces_exact_electron_count_rules() {
        assert_eq!(
            validate_total_multiplicity_text(" 3 ", 2).expect("valid triplet"),
            Multiplicity::new(3).expect("valid multiplicity")
        );
        assert!(validate_total_multiplicity_text("", 2).is_err());
        assert!(validate_total_multiplicity_text("1.5", 2).is_err());
        assert!(validate_total_multiplicity_text("0", 2).is_err());
        assert!(validate_total_multiplicity_text("2", 2).is_err());
        assert!(validate_total_multiplicity_text("5", 2).is_err());
        assert!(validate_total_multiplicity_text("2", 1).is_ok());
        assert!(validate_total_multiplicity_text("1", 1).is_err());
    }

    #[test]
    fn xtb_uhf_is_derived_exactly_from_multiplicity() {
        for (multiplicity, uhf) in [(1, 0), (2, 1), (3, 2), (10, 9)] {
            assert_eq!(
                xtb_uhf_unpaired_electrons(
                    Multiplicity::new(multiplicity).expect("valid test multiplicity")
                ),
                uhf
            );
        }
    }

    #[test]
    fn backend_preference_round_trips_through_shell_and_file() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("preferences.json");
        let state = ShellUiState {
            pending_backend: BackendKind::Xtb,
            ..Default::default()
        };

        let preferences = preferences_from_shell(&state);
        assert_eq!(preferences.quantum_backend, "xtb");
        save_preferences_file(&path, &preferences).expect("preferences save");

        let loaded = load_preferences_file(&path).expect("saved preferences load");
        let mut restored = ShellUiState::default();
        apply_preferences_to_shell(&loaded, &mut restored);
        assert_eq!(restored.pending_backend, BackendKind::Xtb);
        assert_eq!(preferences_from_shell(&restored), preferences);
    }

    #[test]
    fn unknown_backend_string_falls_back_to_default_pyscf() {
        // Validation rejects these spellings before application code ever sees
        // them; `apply_preferences_to_shell` must still refuse to interpret
        // them rather than normalizing or panicking.
        let mut preferences = AppPreferencesDto::new_defaults();
        let mut state = ShellUiState {
            pending_backend: BackendKind::Xtb,
            ..Default::default()
        };

        preferences.quantum_backend = "PySCF".to_owned();
        apply_preferences_to_shell(&preferences, &mut state);
        assert_eq!(state.pending_backend, BackendKind::Pyscf);

        state.pending_backend = BackendKind::Xtb;
        preferences.quantum_backend = "gaussian".to_owned();
        apply_preferences_to_shell(&preferences, &mut state);
        assert_eq!(state.pending_backend, BackendKind::Pyscf);

        preferences.quantum_backend = String::new();
        apply_preferences_to_shell(&preferences, &mut state);
        assert_eq!(state.pending_backend, BackendKind::Pyscf);
    }

    #[test]
    fn backend_restart_warning_only_when_pending_differs_from_active() {
        assert!(backend_restart_warning(BackendKind::Pyscf, BackendKind::Pyscf).is_none());
        assert!(backend_restart_warning(BackendKind::Xtb, BackendKind::Xtb).is_none());

        let warning = backend_restart_warning(BackendKind::Xtb, BackendKind::Pyscf)
            .expect("a pending/active mismatch must warn");
        assert!(warning.contains("xTB"));
        assert!(warning.contains("PySCF"));
        assert!(warning.contains("restart"));
        assert!(warning.contains("still uses"));

        let reverse = backend_restart_warning(BackendKind::Pyscf, BackendKind::Xtb)
            .expect("the reverse mismatch must also warn");
        assert!(reverse.contains("PySCF will be used only after restarting"));
    }

    #[test]
    fn loaded_backend_provenance_notice_distinguishes_match_mismatch_and_missing() {
        let matching = loaded_backend_provenance_notice(Some("pyscf"), BackendKind::Pyscf);
        assert!(matching.contains("matches the active PySCF backend"));
        assert!(matching.contains("display-only"));

        let mismatch = loaded_backend_provenance_notice(Some("xtb"), BackendKind::Pyscf);
        assert!(mismatch.contains("`xtb` does not match"));
        assert!(mismatch.contains("configured backend was not changed"));
        assert!(mismatch.contains("fresh recomputation is required"));

        let missing = loaded_backend_provenance_notice(None, BackendKind::Xtb);
        assert!(missing.contains("does not record backend method provenance"));
        assert!(missing.contains("no backend-derived result"));
    }

    #[test]
    fn discarded_display_cache_notice_is_explicit_and_nonauthoritative() {
        assert!(discarded_display_cache_notice(&[]).is_none());
        let issues = vec![
            ValidationIssue {
                path: "bond_analysis_cache.generation".to_owned(),
                kind: ValidationIssueKind::InconsistentCacheGeneration,
                message: "cache generation does not match".to_owned(),
            },
            ValidationIssue {
                path: "bond_analysis_cache.bonds[0].atom_a".to_owned(),
                kind: ValidationIssueKind::InvalidAtomReference,
                message: "endpoint is missing".to_owned(),
            },
        ];

        let notice = discarded_display_cache_notice(&issues).expect("warnings produce a notice");
        assert!(notice.contains("display-only connectivity cache was discarded"));
        assert!(notice.contains("2 cache validation problems were detected"));
        assert!(notice.contains("bond_analysis_cache.generation"));
        assert!(notice.contains("No authoritative chemistry was lost"));
        assert!(notice.contains("must be recomputed"));
    }

    #[test]
    fn backend_selection_resource_defaults_to_pyscf() {
        assert_eq!(
            BackendSelectionResource::default().active,
            BackendKind::Pyscf
        );
    }

    #[test]
    fn backend_change_is_autosaved_to_versioned_file() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("preferences.json");
        let mut state = ShellUiState {
            preferences_path_text: path.to_string_lossy().into_owned(),
            ..Default::default()
        };
        let initial = preferences_from_shell(&state);
        let mut autosave = PreferencesAutosaveState {
            last_saved: Some(initial),
            last_saved_path: Some(state.preferences_path_text.clone()),
            failed_attempt: None,
        };

        state.pending_backend = BackendKind::Xtb;
        autosave_preferences_if_changed(&mut state, &mut autosave);

        assert_eq!(
            autosave.last_saved.as_ref(),
            Some(&preferences_from_shell(&state))
        );
        assert!(autosave.failed_attempt.is_none());
        let loaded = load_preferences_file(&path).expect("autosaved preferences load");
        assert_eq!(loaded.quantum_backend, "xtb");
    }

    #[test]
    fn backend_reload_does_not_touch_active_selection() {
        // Mid-process preference loads update only the pending shell value;
        // nothing in the apply path can reach `BackendSelectionResource`.
        let backend_selection = BackendSelectionResource::default();
        let mut preferences = AppPreferencesDto::new_defaults();
        preferences.quantum_backend = "xtb".to_owned();
        let mut state = ShellUiState::default();

        apply_preferences_to_shell(&preferences, &mut state);

        assert_eq!(state.pending_backend, BackendKind::Xtb);
        assert_eq!(backend_selection.active, BackendKind::Pyscf);
        assert!(backend_restart_warning(state.pending_backend, backend_selection.active).is_some());
    }

    #[test]
    fn backend_kind_strings_match_persistence_canonical_constants() {
        // The shell serializes through `BackendKind::as_str` and parses through
        // `BackendKind::parse`, while the persistence layer validates against
        // its own canonical constants. Those are independent hardcodings: if
        // they ever diverged, a written preference could fail validation on
        // reload, so the exact agreement is pinned here.
        assert_eq!(
            BackendKind::Pyscf.as_str(),
            crate::persistence::QUANTUM_BACKEND_PYSCF
        );
        assert_eq!(
            BackendKind::Xtb.as_str(),
            crate::persistence::QUANTUM_BACKEND_XTB
        );
        assert_eq!(
            BackendKind::default().as_str(),
            crate::persistence::DEFAULT_QUANTUM_BACKEND
        );
        for backend in BackendKind::ALL {
            assert!(
                crate::persistence::VALID_QUANTUM_BACKENDS.contains(&backend.as_str()),
                "backend {:?} serializes outside the canonical identifiers",
                backend
            );
            assert_eq!(BackendKind::parse(backend.as_str()), Some(backend));
        }
        // Every canonical identifier the persistence layer accepts must be one
        // the shell can represent, or a valid file could not round-trip.
        for canonical in crate::persistence::VALID_QUANTUM_BACKENDS {
            assert!(
                BackendKind::parse(canonical).is_some(),
                "canonical identifier {canonical:?} has no shell representation"
            );
        }
    }

    #[test]
    fn version1_preferences_migrate_to_default_pyscf_pending() {
        // Exact schema-version-1 shape: the fields v1 could record, and no
        // `quantum_backend` key at all — backend selection did not exist yet.
        let v1_json = r#"{
  "format": "interactive-qc-preferences",
  "schema_version": 1,
  "periodic_table_panel_open": false,
  "inspector_panel_open": false,
  "guidance_dismissed": true,
  "display": {
    "show_bonds": true,
    "color_bonds": false,
    "show_atom_labels": false,
    "show_charge_labels": false
  }
}"#;
        let parsed = crate::persistence::parse_preferences(v1_json).expect("honest v1 file parses");
        assert_eq!(parsed.quantum_backend, "pyscf");
        assert_eq!(
            parsed.schema_version,
            crate::persistence::PREFERENCES_SCHEMA_VERSION
        );

        let mut state = ShellUiState {
            pending_backend: BackendKind::Xtb,
            ..Default::default()
        };
        apply_preferences_to_shell(&parsed, &mut state);
        // v1 recorded no backend intent, so migration fills the documented
        // initial default — it does not preserve any current pending selection.
        assert_eq!(state.pending_backend, BackendKind::Pyscf);
        assert_eq!(
            state.pending_xtb_electronic_temperature_override_kelvin, None,
            "schema v1 could not express an explicit --etemp override"
        );
        assert!(
            !parsed.display.show_bond_orders && !state.show_bond_orders,
            "schema v1 could not express bond-order labels; migration fills the documented false default"
        );
        assert!(!state.periodic_table_open);
        assert!(!state.inspector_open);
        assert!(state.guidance_dismissed);

        // Re-saving from the shell writes the current schema version with the
        // canonical lowercase backend key, so the migration round-trips.
        let rewritten = preferences_from_shell(&state);
        assert_eq!(
            rewritten.schema_version,
            crate::persistence::PREFERENCES_SCHEMA_VERSION
        );
        assert_eq!(rewritten.quantum_backend, "pyscf");
    }

    #[test]
    fn invalid_v2_backend_value_is_rejected_without_touching_state() {
        // A hand-edited or corrupt backend spelling — here the mixed-case
        // canonical trap — must be rejected at the persistence validation
        // boundary: the shell state is left exactly as it was rather than
        // falling back to or inventing any value.
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("preferences.json");
        let invalid_json = r#"{
  "format": "interactive-qc-preferences",
  "schema_version": 2,
  "periodic_table_panel_open": false,
  "inspector_panel_open": true,
  "guidance_dismissed": false,
  "quantum_backend": "PySCF",
  "display": {
    "show_bonds": true,
    "color_bonds": false,
    "show_atom_labels": false,
    "show_charge_labels": false
  }
}"#;
        std::fs::write(&path, invalid_json).expect("write invalid preferences");

        let mut state = ShellUiState {
            pending_backend: BackendKind::Xtb,
            ..Default::default()
        };
        let before = preferences_from_shell(&state);

        let result = load_preferences_from_path(&path, &mut state);

        assert!(result.is_err());
        assert_eq!(state.pending_backend, BackendKind::Xtb);
        // The rejected file declares `periodic_table_panel_open: false`; the
        // shell default of true must survive because nothing was applied.
        assert!(state.periodic_table_open);
        assert_eq!(preferences_from_shell(&state), before);
    }

    #[test]
    fn missing_preferences_file_reports_missing_without_touching_state() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("does-not-exist.json");
        let mut state = ShellUiState {
            pending_backend: BackendKind::Xtb,
            ..Default::default()
        };
        let before = preferences_from_shell(&state);

        let outcome = load_preferences_from_path(&path, &mut state)
            .expect("a missing preferences file is not an error");

        assert_eq!(outcome, PreferencesLoadOutcome::Missing);
        assert_eq!(state.pending_backend, BackendKind::Xtb);
        assert_eq!(preferences_from_shell(&state), before);
    }

    fn close_request_test_world(scene_dirty: bool) -> (World, Entity) {
        let mut world = World::new();
        world.init_resource::<Messages<WindowCloseRequested>>();
        world.insert_resource(ShellUiState {
            scene_dirty,
            ..Default::default()
        });
        let window = world.spawn((Window::default(), PrimaryWindow)).id();
        (world, window)
    }

    fn close_request_schedule() -> Schedule {
        let mut schedule = Schedule::default();
        schedule.add_systems(handle_window_close_requests);
        schedule
    }

    #[test]
    fn clean_close_request_marks_then_despawns_primary_window() {
        let (mut world, window) = close_request_test_world(false);
        world
            .resource_mut::<Messages<WindowCloseRequested>>()
            .write(WindowCloseRequested { window });

        let mut schedule = close_request_schedule();
        schedule.run(&mut world);

        assert!(world.get::<ClosingWindow>(window).is_some());
        assert!(!world.resource::<ShellUiState>().pending_exit_confirmation);

        schedule.run(&mut world);

        assert!(world.get_entity(window).is_err());
    }

    #[test]
    fn dirty_close_request_requires_confirmation_before_window_close() {
        let (mut world, window) = close_request_test_world(true);
        world
            .resource_mut::<Messages<WindowCloseRequested>>()
            .write(WindowCloseRequested { window });

        let mut schedule = close_request_schedule();
        schedule.run(&mut world);

        assert!(world.get::<ClosingWindow>(window).is_none());
        assert!(world.resource::<ShellUiState>().pending_exit_confirmation);
        assert!(world.get_entity(window).is_ok());

        world.resource_mut::<ShellUiState>().exit_confirmed = true;
        schedule.run(&mut world);

        assert!(world.get::<ClosingWindow>(window).is_some());
        assert!(!world.resource::<ShellUiState>().exit_confirmed);
        assert!(!world.resource::<ShellUiState>().pending_exit_confirmation);

        schedule.run(&mut world);

        assert!(world.get_entity(window).is_err());
    }

    #[test]
    fn rejected_backlog_time_is_reported_once_and_accumulated() {
        let mut state = ShellUiState::default();

        record_rejected_simulation_time(&mut state, 0.25);
        assert_eq!(state.rejected_simulation_fs_total, 0.25);
        assert!(state.backlog_rejection_active);
        let first_notice = state.control_notice.clone();
        assert!(
            first_notice
                .as_deref()
                .is_some_and(|notice| notice.contains("backlog is full"))
        );

        record_rejected_simulation_time(&mut state, 0.25);
        assert_eq!(state.rejected_simulation_fs_total, 0.5);
        assert_eq!(state.control_notice, first_notice);

        record_rejected_simulation_time(&mut state, 0.0);
        assert!(!state.backlog_rejection_active);
        assert_eq!(state.rejected_simulation_fs_total, 0.5);
        assert_eq!(
            rejected_simulation_time_text(state.rejected_simulation_fs_total),
            "Backpressure rejected requested time: 0.500 fs accumulated this session (rounded compact display)"
        );
    }

    #[test]
    fn unrepresentable_rejected_backlog_time_is_not_silent() {
        let mut state = ShellUiState::default();

        record_rejected_simulation_time(&mut state, f64::INFINITY);

        assert!(state.rejected_simulation_fs_total.is_infinite());
        assert!(state.backlog_rejection_active);
        assert_eq!(
            rejected_simulation_time_text(state.rejected_simulation_fs_total),
            "Backpressure rejected requested time: accumulated amount overflowed this session"
        );
        assert!(
            exact_rejected_simulation_time_detail_text(state.rejected_simulation_fs_total)
                .contains("overflowed")
        );
    }

    #[test]
    fn large_rejected_backlog_display_is_scaled_without_hiding_rounding() {
        let total_fs = 1.234567890123456e16;

        let summary = rejected_simulation_time_text(total_fs);

        assert!(summary.contains("1.235e16 fs"));
        assert!(summary.contains("approximately 12.346 s"));
        assert!(summary.contains("rounded compact display"));
        assert!(
            !summary.contains("12345678901234560"),
            "primary display must not be an overwhelming positional digit string: {summary}"
        );
        assert!(
            exact_rejected_simulation_time_detail_text(total_fs)
                .contains("1.234567890123456e16 fs")
        );
    }

    #[test]
    fn backlog_explanation_distinguishes_rejected_time_from_accepted_queue() {
        let text = rejected_backlog_explanation_text(0.5, 3, 128);

        assert!(text.contains("0.500 fs accumulated"));
        assert!(text.contains("Accepted queue: 3 ordered steps of maximum 128"));
        assert!(text.contains("backpressure for newly requested simulation time"));
        assert!(text.contains("accepted steps remain queued in order and were not skipped"));
        assert!(
            !text.contains("3 fs"),
            "queued step count must not be converted into or confused with femtoseconds: {text}"
        );
    }

    #[test]
    fn failed_autosave_is_not_marked_saved() {
        let mut state = ShellUiState::default();
        state.preferences_path_text.clear();
        let initial = preferences_from_shell(&state);
        let mut autosave = PreferencesAutosaveState {
            last_saved: Some(initial.clone()),
            last_saved_path: Some(state.preferences_path_text.clone()),
            failed_attempt: None,
        };

        state.show_bonds = false;
        autosave_preferences_if_changed(&mut state, &mut autosave);

        assert_eq!(autosave.last_saved.as_ref(), Some(&initial));
        assert!(autosave.failed_attempt.is_some());
        assert!(
            state
                .persistence_notice
                .as_deref()
                .is_some_and(|notice| notice.contains("not autosaved"))
        );
    }

    fn begin_pending_zero_atom_calculation() -> (SessionState, CalculationToken) {
        let mut session = distance_test_session();
        session.controller_mut().pause();
        session
            .controller_mut()
            .request_single_step()
            .expect("single-step request should enqueue zero-atom work");
        let token = session
            .controller_mut()
            .begin_next_calculation()
            .expect("single-step work should begin");
        (session, token)
    }

    #[test]
    fn verlet_error_mapping_uses_honest_existing_failure_kinds() {
        let atom_id = AtomId::new(1).expect("nonzero test atom ID");
        let nonconverged = VerletStepError::NonConverged {
            phase: VerletPhase::InitialSinglePoint,
            message: "SCF did not converge".to_owned(),
        };
        assert_eq!(
            calculation_failure_from_verlet_error(&nonconverged).kind(),
            CalculationFailureKind::ConvergenceFailed
        );

        let timeout = VerletStepError::Backend {
            phase: VerletPhase::EndSinglePoint,
            source: BackendError::Timeout("120 s elapsed".to_owned()),
        };
        assert_eq!(
            calculation_failure_from_verlet_error(&timeout).kind(),
            CalculationFailureKind::BackendFailed
        );
        assert_eq!(
            backend_error_failure_kind(&BackendError::Unavailable("missing".to_owned())),
            CalculationFailureKind::BackendUnavailable
        );

        let unstable = VerletStepError::Integration {
            phase: VerletPhase::PositionIntegration,
            source: IntegrationError::NonFinitePositionCalculation {
                atom_id,
                component_index: 0,
            },
        };
        assert_eq!(
            calculation_failure_from_verlet_error(&unstable).kind(),
            CalculationFailureKind::IntegrationUnstable
        );

        let wrong_shape = VerletStepError::ForceValidation {
            phase: VerletPhase::Completion,
            source: ForceValidationError::WrongLength {
                expected: 2,
                actual: 1,
            },
        };
        assert_eq!(
            calculation_failure_from_verlet_error(&wrong_shape).kind(),
            CalculationFailureKind::ForceShapeMismatch
        );

        let conversion_shape = VerletStepError::GradientConversion {
            phase: VerletPhase::VelocityIntegration,
            source: GradientConversionError::GradientCountMismatch {
                expected: 2,
                actual: 1,
            },
        };
        assert_eq!(
            calculation_failure_from_verlet_error(&conversion_shape).kind(),
            CalculationFailureKind::ForceShapeMismatch
        );
        assert_eq!(
            gradient_conversion_failure_kind(
                &GradientConversionError::NonFiniteConvertedForceComponent {
                    atom_id,
                    component_index: 2,
                }
            ),
            CalculationFailureKind::NonFiniteForce
        );

        assert_eq!(
            invalid_backend_output_failure_kind("backend gradient has 1 rows for 2 atoms"),
            CalculationFailureKind::ForceShapeMismatch
        );
        assert_eq!(
            invalid_backend_output_failure_kind("backend gradient contains a non-finite component"),
            CalculationFailureKind::NonFiniteForce
        );
        assert_eq!(
            invalid_backend_output_failure_kind(
                "backend bond-order matrix is not square in the input atom count"
            ),
            CalculationFailureKind::BackendFailed
        );
    }

    #[test]
    fn live_pending_guard_requires_exact_token_generation_and_revision() {
        let (session, token) = begin_pending_zero_atom_calculation();
        let status = session.controller().calculation_status();
        let generation = session.calculation_generation();
        let revision = session.scene().structure_revision();

        assert!(message_matches_live_pending(
            token, revision, &status, generation, revision
        ));
        assert!(!message_matches_live_pending(
            token,
            revision,
            &status,
            generation + 1,
            revision
        ));
        assert!(!message_matches_live_pending(
            token,
            revision + 1,
            &status,
            generation,
            revision
        ));
        assert!(!message_matches_live_pending(
            token,
            revision,
            &CalculationStatus::Idle,
            generation,
            revision
        ));
    }

    #[test]
    fn stale_active_worker_guard_does_not_cancel_merely_because_paused() {
        let (mut session, token) = begin_pending_zero_atom_calculation();
        let revision = session.scene().structure_revision();
        let generation = session.calculation_generation();
        session.controller_mut().pause();
        let paused_status = session.controller().calculation_status();

        assert!(matches!(
            session.controller().playback_state(),
            PlaybackState::Paused
        ));
        assert!(!active_worker_is_stale(
            token,
            revision,
            &paused_status,
            generation,
            revision
        ));
        assert!(active_worker_is_stale(
            token,
            revision,
            &paused_status,
            generation + 1,
            revision
        ));
        assert!(active_worker_is_stale(
            token,
            revision + 1,
            &paused_status,
            generation,
            revision
        ));
        assert!(active_worker_is_stale(
            token,
            revision,
            &CalculationStatus::Idle,
            generation,
            revision
        ));
    }

    #[test]
    fn zero_atom_bookkeeping_commits_through_session_api() {
        let mut session = distance_test_session();
        session.controller_mut().pause();
        let step = session
            .controller_mut()
            .request_single_step()
            .expect("single-step request should be accepted");

        let began = advance_zero_atom_bookkeeping_once(&mut session)
            .expect("zero-atom begin should be exact");
        let token = match began {
            ZeroAtomBookkeepingProgress::Began(token) => token,
            other => panic!("expected zero-atom calculation to begin, got {other:?}"),
        };
        assert_eq!(token.step_sequence(), step.sequence());

        let finished = advance_zero_atom_bookkeeping_once(&mut session)
            .expect("zero-atom finish should be exact");
        assert_eq!(
            finished,
            ZeroAtomBookkeepingProgress::Finished(token),
            "the empty validated batch belongs only to the exact token"
        );

        let committed = advance_zero_atom_bookkeeping_once(&mut session)
            .expect("zero-atom session commit should be exact");
        let commit = match committed {
            ZeroAtomBookkeepingProgress::Committed(commit) => commit,
            other => panic!("expected zero-atom commit, got {other:?}"),
        };
        assert_eq!(commit.sequence(), step.sequence());
        assert_eq!(
            commit.end_time().as_f64(),
            step.timestep().as_femtoseconds()
        );
        assert_eq!(
            session.controller().simulation_time().as_f64(),
            step.timestep().as_femtoseconds()
        );
        assert!(matches!(
            session.controller().playback_state(),
            PlaybackState::Paused
        ));
        assert_eq!(
            advance_zero_atom_bookkeeping_once(&mut session)
                .expect("bookkeeping state should remain inspectable"),
            ZeroAtomBookkeepingProgress::NoWork
        );
    }

    fn hydrogen_request_for_scene(session: &SessionState) -> SinglePointRequest {
        let atoms = session
            .scene()
            .atoms()
            .map(|atom| {
                assert_eq!(atom.species().z(), 1, "test helper only handles hydrogen");
                BackendGeometryAtom::new(atom.id(), 1, "H", atom.position())
            })
            .collect();
        SinglePointRequest::new(
            atoms,
            i32::try_from(session.scene().total_charge_e())
                .expect("small neutral test charge fits i32"),
            session.scene().electronic_state().multiplicity().get(),
        )
    }

    fn two_hydrogen_session() -> SessionState {
        let mut session = distance_test_session();
        add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite position"),
        );
        add_test_hydrogen(
            &mut session,
            Position::new(0.74, 0.0, 0.0).expect("finite position"),
        );
        session
    }

    #[test]
    fn single_point_scene_match_uses_exact_bits_not_geometry_tolerance() {
        let mut session = two_hydrogen_session();
        let request = hydrogen_request_for_scene(&session);
        assert!(single_point_request_matches_scene(
            &request,
            session.scene()
        ));

        let second = session
            .scene()
            .atoms()
            .nth(1)
            .expect("second hydrogen")
            .id();
        session
            .apply_command(DomainCommand::move_atom(
                second,
                Position::new(0.7400000000000001, 0.0, 0.0).expect("finite position"),
            ))
            .expect("test move should be valid");
        assert!(!single_point_request_matches_scene(
            &request,
            session.scene()
        ));

        session
            .apply_command(DomainCommand::move_atom(
                second,
                Position::new(0.74, 0.0, 0.0).expect("finite position"),
            ))
            .expect("test move back should be valid");
        assert!(
            single_point_request_matches_scene(&request, session.scene()),
            "exactly restored input may reuse the output even though edit generation/revision advanced"
        );

        let plus_zero = Position::new(0.0, 0.0, 0.0).expect("finite position");
        let minus_zero = Position::new(-0.0, 0.0, 0.0).expect("finite position");
        assert_eq!(plus_zero, minus_zero);
        assert!(
            !positions_match_bitwise(plus_zero, minus_zero),
            "bitwise comparison deliberately distinguishes signed zero"
        );
    }

    #[test]
    fn single_point_scene_match_includes_electronic_input() {
        let mut session = two_hydrogen_session();
        let request = hydrogen_request_for_scene(&session);
        assert!(single_point_request_matches_scene(
            &request,
            session.scene()
        ));

        session
            .apply_command(DomainCommand::set_total_multiplicity(
                crate::domain::Multiplicity::new(3).expect("valid test multiplicity"),
            ))
            .expect("two-electron triplet test state should be valid");
        assert!(!single_point_request_matches_scene(
            &request,
            session.scene()
        ));
    }

    #[test]
    fn solvation_ui_command_helper_edit_is_undoable_invalidating_and_preserves_chemical_input() {
        let mut session = two_hydrogen_session();
        let atoms_before = session.scene().atoms().copied().collect::<Vec<_>>();
        let electronic_before = session.scene().electronic_state();
        let charge_before = session.scene().total_charge_e();
        let undo_len_before = session.scene().undo_len();
        let generation_before = session.calculation_generation();
        let mut state = ShellUiState::default();
        let mut backend = unavailable_test_backend_resource_for_kind(BackendKind::Xtb);
        let environment =
            SolvationEnvironment::implicit(ImplicitSolvationModel::Alpb, CanonicalSolvent::Water);

        assert!(apply_solvation_environment_selection(
            &mut session,
            &mut state,
            &mut backend,
            environment,
        ));

        assert_eq!(session.scene().solvation_environment(), environment);
        assert_eq!(
            session.scene().atoms().copied().collect::<Vec<_>>(),
            atoms_before,
            "solvation metadata must not add, remove, or alter atoms"
        );
        assert_eq!(session.scene().electronic_state(), electronic_before);
        assert_eq!(session.scene().total_charge_e(), charge_before);
        assert_eq!(
            session.scene().electronic_state().multiplicity(),
            electronic_before.multiplicity()
        );
        assert_eq!(
            session.calculation_generation(),
            generation_before + 1,
            "the session command boundary must invalidate calculation-dependent state"
        );
        assert_eq!(session.scene().undo_len(), undo_len_before + 1);
        assert!(state.scene_dirty);
        let notice = state.control_notice.expect("solvation success notice");
        assert!(
            notice.contains("No explicit solvent atoms were added"),
            "unexpected notice: {notice}"
        );

        session
            .undo()
            .expect("one undo should invert only the solvation edit");
        assert_eq!(
            session.scene().solvation_environment(),
            SolvationEnvironment::GasPhase
        );
        assert_eq!(
            session.scene().atoms().copied().collect::<Vec<_>>(),
            atoms_before,
            "undoing solvation must not consume or alter the earlier atom-add history entries"
        );
        assert_eq!(session.scene().electronic_state(), electronic_before);
        assert_eq!(session.scene().undo_len(), undo_len_before);
        assert_eq!(session.scene().redo_len(), 1);

        session.redo().expect("the solvation edit should redo");
        assert_eq!(session.scene().solvation_environment(), environment);
        assert_eq!(
            session.scene().atoms().copied().collect::<Vec<_>>(),
            atoms_before
        );
        assert_eq!(session.scene().electronic_state(), electronic_before);
    }

    #[test]
    fn solvation_ui_model_and_solvent_selections_are_distinct_undoable_commands() {
        let mut session = two_hydrogen_session();
        let atoms_before = session.scene().atoms().copied().collect::<Vec<_>>();
        let mut state = ShellUiState::default();
        let mut backend = unavailable_test_backend_resource_for_kind(BackendKind::Xtb);
        let alpb_water =
            SolvationEnvironment::implicit(ImplicitSolvationModel::Alpb, CanonicalSolvent::Water);
        let gbsa_water =
            SolvationEnvironment::implicit(ImplicitSolvationModel::Gbsa, CanonicalSolvent::Water);
        let gbsa_dichloromethane = SolvationEnvironment::implicit(
            ImplicitSolvationModel::Gbsa,
            CanonicalSolvent::Dichloromethane,
        );

        for environment in [alpb_water, gbsa_water, gbsa_dichloromethane] {
            assert!(apply_solvation_environment_selection(
                &mut session,
                &mut state,
                &mut backend,
                environment,
            ));
            assert_eq!(session.scene().solvation_environment(), environment);
        }
        assert_eq!(
            session.scene().atoms().copied().collect::<Vec<_>>(),
            atoms_before
        );

        session.undo().expect("undo solvent selection");
        assert_eq!(session.scene().solvation_environment(), gbsa_water);
        session.undo().expect("undo model selection");
        assert_eq!(session.scene().solvation_environment(), alpb_water);
        session.undo().expect("undo initial implicit selection");
        assert_eq!(
            session.scene().solvation_environment(),
            SolvationEnvironment::GasPhase
        );
        assert_eq!(
            session.scene().atoms().copied().collect::<Vec<_>>(),
            atoms_before,
            "three solvation undo steps must not reach into the older atom-add history"
        );
        assert!(state.scene_dirty);
    }

    #[test]
    fn solvation_ui_command_helper_rejects_unsupported_selections_before_domain_mutation() {
        let mut session = two_hydrogen_session();
        let mut state = ShellUiState::default();
        let undo_len_before = session.scene().undo_len();
        let revision_before = session.scene().structure_revision();
        let generation_before = session.calculation_generation();
        let pyscf_environment =
            SolvationEnvironment::implicit(ImplicitSolvationModel::Alpb, CanonicalSolvent::Water);
        assert_eq!(
            solvation_support_rejection(pyscf_environment, BackendKind::Pyscf),
            Some(
                SolvationSupportRejection::BackendLacksXtbFamilyImplicitSolvation {
                    backend: BackendKind::Pyscf,
                    model: ImplicitSolvationModel::Alpb,
                    solvent: CanonicalSolvent::Water,
                }
            )
        );
        let mut pyscf_backend = unavailable_test_backend_resource_for_kind(BackendKind::Pyscf);

        assert!(!apply_solvation_environment_selection(
            &mut session,
            &mut state,
            &mut pyscf_backend,
            pyscf_environment,
        ));
        assert_eq!(
            session.scene().solvation_environment(),
            SolvationEnvironment::GasPhase
        );
        assert_eq!(session.scene().undo_len(), undo_len_before);
        assert_eq!(session.scene().structure_revision(), revision_before);
        assert_eq!(session.calculation_generation(), generation_before);
        assert!(!state.scene_dirty);
        let notice = state
            .control_notice
            .as_deref()
            .expect("PySCF rejection notice");
        assert!(
            notice.contains("does not implement xTB-family alpb implicit solvation"),
            "unexpected notice: {notice}"
        );
        assert!(notice.contains("No gas-phase"));

        let gbsa_ethanol =
            SolvationEnvironment::implicit(ImplicitSolvationModel::Gbsa, CanonicalSolvent::Ethanol);
        assert_eq!(
            solvation_support_rejection(gbsa_ethanol, BackendKind::Xtb),
            Some(
                SolvationSupportRejection::XtbFamilyCombinationNotParameterized {
                    backend: BackendKind::Xtb,
                    model: ImplicitSolvationModel::Gbsa,
                    solvent: CanonicalSolvent::Ethanol,
                }
            )
        );
        let mut xtb_backend = unavailable_test_backend_resource_for_kind(BackendKind::Xtb);
        assert!(!apply_solvation_environment_selection(
            &mut session,
            &mut state,
            &mut xtb_backend,
            gbsa_ethanol,
        ));
        assert_eq!(
            session.scene().solvation_environment(),
            SolvationEnvironment::GasPhase
        );
        assert_eq!(session.scene().undo_len(), undo_len_before);
        assert_eq!(session.scene().structure_revision(), revision_before);
        assert_eq!(session.calculation_generation(), generation_before);
        let notice = state
            .control_notice
            .as_deref()
            .expect("GBSA rejection notice");
        assert!(
            notice.contains("cannot use gbsa with canonical solvent `ethanol`"),
            "unexpected notice: {notice}"
        );
    }

    #[test]
    fn solvation_ui_support_matrix_is_closed_and_matches_xtb_family_rules() {
        assert_eq!(
            implicit_solvation_ui_baseline(SolvationEnvironment::GasPhase),
            DEFAULT_UI_IMPLICIT_SOLVATION
        );
        assert_eq!(CanonicalSolvent::ALL.len(), 25);
        for solvent in CanonicalSolvent::ALL {
            for backend in [BackendKind::Xtb, BackendKind::Tblite] {
                assert!(
                    implicit_solvation_supported_by_backend_kind(
                        ImplicitSolvationModel::Alpb,
                        solvent,
                        backend,
                    ),
                    "ALPB canonical solvent {} must be available for {backend:?}",
                    solvent.identifier()
                );
            }
            assert!(
                !implicit_solvation_supported_by_backend_kind(
                    ImplicitSolvationModel::Alpb,
                    solvent,
                    BackendKind::Pyscf,
                ),
                "PySCF must reject xTB-family implicit solvation explicitly"
            );
        }
        let gbsa_supported_count = CanonicalSolvent::ALL
            .iter()
            .filter(|solvent| {
                implicit_solvation_supported_by_backend_kind(
                    ImplicitSolvationModel::Gbsa,
                    **solvent,
                    BackendKind::Xtb,
                )
            })
            .count();
        assert_eq!(gbsa_supported_count, 14);
        assert!(implicit_solvation_supported_by_backend_kind(
            ImplicitSolvationModel::Gbsa,
            CanonicalSolvent::Water,
            BackendKind::Tblite,
        ));
        assert!(!implicit_solvation_supported_by_backend_kind(
            ImplicitSolvationModel::Gbsa,
            CanonicalSolvent::Ethanol,
            BackendKind::Tblite,
        ));
    }

    #[test]
    fn solvation_environment_is_part_of_backend_matching_and_request_identity() {
        let mut session = two_hydrogen_session();
        let gas_request = single_point_request_from_scene(session.scene(), &ReferenceDataLookup)
            .expect("gas request");
        assert!(single_point_request_matches_scene(
            &gas_request,
            session.scene()
        ));
        let environment =
            SolvationEnvironment::implicit(ImplicitSolvationModel::Alpb, CanonicalSolvent::Water);
        let mut state = ShellUiState::default();
        let mut backend = unavailable_test_backend_resource_for_kind(BackendKind::Xtb);
        assert!(apply_solvation_environment_selection(
            &mut session,
            &mut state,
            &mut backend,
            environment,
        ));

        assert!(
            !single_point_request_matches_scene(&gas_request, session.scene()),
            "gas-phase output must not be reused for implicit-solvent input"
        );
        let solvated_request =
            single_point_request_from_scene(session.scene(), &ReferenceDataLookup)
                .expect("solvated request");
        assert_eq!(solvated_request.solvation_environment(), environment);
        assert!(single_point_request_matches_scene(
            &solvated_request,
            session.scene()
        ));
        assert_ne!(
            gas_request, solvated_request,
            "request equality itself must include exact solvation metadata"
        );
        let methanol_request = SinglePointRequest::new_with_solvation(
            solvated_request.atoms().to_vec(),
            solvated_request.total_charge_e(),
            solvated_request.multiplicity(),
            SolvationEnvironment::implicit(
                ImplicitSolvationModel::Alpb,
                CanonicalSolvent::Methanol,
            ),
        );
        assert_ne!(
            solvated_request, methanol_request,
            "otherwise-identical requests must differ when only the canonical solvent differs"
        );
        assert!(
            !single_point_request_matches_scene(&methanol_request, session.scene()),
            "water output must not be reused for methanol input"
        );

        session.controller_mut().pause();
        let step = session
            .controller_mut()
            .request_single_step()
            .expect("single-step request should enqueue work");
        let token = session
            .controller_mut()
            .begin_next_calculation()
            .expect("queued single-step work should begin");
        let snapshot =
            CalculationSnapshot::from_scene(session.scene(), token, step, &ReferenceDataLookup)
                .expect("solvated two-hydrogen snapshot should validate");
        assert_eq!(snapshot.solvation_environment(), environment);
        assert_eq!(
            snapshot.initial_single_point_request(),
            solvated_request,
            "the dynamics snapshot must preserve the exact solvated request identity"
        );
    }

    #[test]
    fn solvation_ui_edit_round_trips_through_scene_save_load() {
        let mut session = two_hydrogen_session();
        let environment = SolvationEnvironment::implicit(
            ImplicitSolvationModel::Gbsa,
            CanonicalSolvent::Dichloromethane,
        );
        let atoms_before = session.scene().atoms().copied().collect::<Vec<_>>();
        let electronic_before = session.scene().electronic_state();
        let mut state = ShellUiState::default();
        let mut backend = unavailable_test_backend_resource_for_kind(BackendKind::Tblite);
        assert!(apply_solvation_environment_selection(
            &mut session,
            &mut state,
            &mut backend,
            environment,
        ));
        assert!(state.scene_dirty);

        let directory = tempfile::tempdir().expect("temporary scene directory");
        let path = directory.path().join("solvated-scene.interactive-qc.json");
        save_session(&path, &session).expect("solvated scene should save");
        let outcome = load_session_recovering_display_cache(&path)
            .expect("solvated scene should load through the normal recovering path");
        let (loaded, discarded_cache_issues) = outcome.into_parts();
        assert!(discarded_cache_issues.is_empty());
        assert_eq!(loaded.scene().solvation_environment(), environment);
        assert_eq!(
            loaded.scene().atoms().copied().collect::<Vec<_>>(),
            atoms_before
        );
        assert_eq!(loaded.scene().electronic_state(), electronic_before);
        assert!(
            !loaded.scene().can_undo(),
            "scene load intentionally starts with empty undo history"
        );
    }

    fn provenanced_two_atom_output_with_evidence(
        bond_order_evidence: Option<BondOrderEvidence>,
    ) -> SinglePointOutput {
        SinglePointOutput::new(
            -1.0,
            vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            bond_order_evidence,
            true,
            Some("test-backend 1.0".to_owned()),
            "test-method",
            Some("test-method-v1".to_owned()),
            Vec::new(),
        )
    }

    fn provenanced_two_atom_output(bond_order_matrix: Option<Vec<Vec<f64>>>) -> SinglePointOutput {
        provenanced_two_atom_output_with_evidence(
            bond_order_matrix.map(BondOrderEvidence::DenseMatrix),
        )
    }

    #[test]
    fn quantum_connectivity_conversion_can_update_session_without_real_backend() {
        let mut session = two_hydrogen_session();
        session.set_bond_analysis_mode(BondAnalysisMode::Quantum);
        let request = hydrogen_request_for_scene(&session);
        assert!(single_point_request_matches_scene(
            &request,
            session.scene()
        ));
        let output = provenanced_two_atom_output(Some(vec![vec![0.0, 1.0], vec![1.0, 0.0]]));

        let input = quantum_connectivity_input_from_single_point(
            BackendKind::Pyscf,
            &request,
            &output,
            &session.bond_analysis_thresholds(),
        )
        .expect("provenanced symmetric test matrix should convert");
        let generation = CalculationGeneration(session.calculation_generation());
        session
            .update_quantum_connectivity(
                input.observations().to_vec(),
                generation,
                input.provenance().clone(),
            )
            .expect("test observations should update the session cache");

        assert!(connectivity_is_current(&session));
        assert_eq!(session.scene().derived_connectivity().bonds().count(), 1);
    }

    #[test]
    fn sparse_quantum_evidence_can_update_session_without_zero_filling() {
        let mut session = two_hydrogen_session();
        session.set_bond_analysis_mode(BondAnalysisMode::Quantum);
        let request = hydrogen_request_for_scene(&session);
        let report = SparseBondOrderReport::new(
            vec![SparseBondOrderEntry::new(0, 1, 0.8).expect("valid sparse test entry")],
            0.1,
        )
        .expect("valid sparse test report");
        let output = provenanced_two_atom_output_with_evidence(Some(
            BondOrderEvidence::SparseUpperTriangle(report),
        ));

        let input = quantum_connectivity_input_from_single_point(
            BackendKind::Xtb,
            &request,
            &output,
            &session.bond_analysis_thresholds(),
        )
        .expect("default hysteresis is compatible with xTB's 0.1 sparse omission bound");
        assert_eq!(input.observations().len(), 1);
        assert_eq!(input.sparse_omission_upper_bound(), Some(0.1));
        let generation = CalculationGeneration(session.calculation_generation());
        session
            .update_quantum_connectivity(
                input.observations().to_vec(),
                generation,
                input.provenance().clone(),
            )
            .expect("sparse printed pair should update the session cache");

        assert!(connectivity_is_current(&session));
        assert_eq!(session.scene().derived_connectivity().bonds().count(), 1);
    }

    #[test]
    fn quantum_connectivity_conversion_missing_matrix_is_explicitly_unavailable() {
        let session = two_hydrogen_session();
        let request = hydrogen_request_for_scene(&session);
        let output = provenanced_two_atom_output(None);

        let error = quantum_connectivity_input_from_single_point(
            BackendKind::Xtb,
            &request,
            &output,
            &session.bond_analysis_thresholds(),
        )
        .expect_err("a missing matrix must not be converted into invented bonds");
        assert!(matches!(
            error,
            crate::backend::connectivity::QuantumConnectivityInputError::MissingBondOrderEvidence { .. }
        ));
    }

    struct FakeProbeBackend {
        kind: BackendKind,
        probe_result: Result<BackendDescriptor, BackendError>,
    }

    impl FakeProbeBackend {
        fn success() -> Self {
            Self {
                kind: BackendKind::Pyscf,
                probe_result: Ok(fake_backend_descriptor()),
            }
        }

        fn failure(error: BackendError) -> Self {
            Self {
                kind: BackendKind::Pyscf,
                probe_result: Err(error),
            }
        }
    }

    impl QuantumBackend for FakeProbeBackend {
        fn kind(&self) -> BackendKind {
            self.kind
        }

        fn probe(&self) -> Result<BackendDescriptor, BackendError> {
            self.probe_result.clone()
        }

        fn calculate_single_point(
            &self,
            _request: &SinglePointRequest,
            _cancel: &AtomicBool,
        ) -> Result<SinglePointOutput, BackendError> {
            Err(BackendError::Adapter(
                "the UI test fake does not calculate".to_owned(),
            ))
        }
    }

    struct BlockingCalcBackend {
        gate: AtomicBool,
        calls: AtomicUsize,
        saw_cancel: AtomicBool,
    }

    impl BlockingCalcBackend {
        fn new() -> Self {
            Self {
                gate: AtomicBool::new(false),
                calls: AtomicUsize::new(0),
                saw_cancel: AtomicBool::new(false),
            }
        }
    }

    impl QuantumBackend for BlockingCalcBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Pyscf
        }

        fn probe(&self) -> Result<BackendDescriptor, BackendError> {
            Ok(fake_backend_descriptor())
        }

        fn calculate_single_point(
            &self,
            _request: &SinglePointRequest,
            cancel: &AtomicBool,
        ) -> Result<SinglePointOutput, BackendError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let started = std::time::Instant::now();
            while !self.gate.load(Ordering::SeqCst) {
                if cancel.load(Ordering::SeqCst) {
                    self.saw_cancel.store(true, Ordering::SeqCst);
                    return Err(BackendError::Cancelled);
                }
                assert!(
                    started.elapsed() < Duration::from_secs(5),
                    "test gate was not opened; blocking backend would hang"
                );
                thread::sleep(Duration::from_millis(1));
            }
            Ok(provenanced_two_atom_output(None))
        }
    }

    fn fake_backend_descriptor_for_kind(kind: BackendKind) -> BackendDescriptor {
        let (method, executable) = match kind {
            BackendKind::Pyscf => ("fake-method/test-basis", "fake-python"),
            BackendKind::Xtb => ("fake-xtb-method/test-parameters", "fake-xtb"),
            BackendKind::Tblite => ("fake-tblite-method/test-parameters", "in-process-tblite"),
        };
        BackendDescriptor::new(
            kind,
            Some("0.0-test".to_owned()),
            method,
            Some("fake method implementation".to_owned()),
            Some(PathBuf::from(executable)),
        )
    }

    fn fake_backend_descriptor() -> BackendDescriptor {
        fake_backend_descriptor_for_kind(BackendKind::Pyscf)
    }

    struct ScriptedSinglePointBackend {
        result: Result<SinglePointOutput, BackendError>,
        calls: AtomicUsize,
        requests: std::sync::Mutex<Vec<SinglePointRequest>>,
        delay_ms: u64,
        honor_cancel: bool,
    }

    impl ScriptedSinglePointBackend {
        fn success(bond_order: f64) -> Self {
            Self::success_output(provenanced_two_atom_output(Some(vec![
                vec![0.0, bond_order],
                vec![bond_order, 0.0],
            ])))
        }

        fn success_output(output: SinglePointOutput) -> Self {
            Self {
                result: Ok(output),
                calls: AtomicUsize::new(0),
                requests: std::sync::Mutex::new(Vec::new()),
                delay_ms: 0,
                honor_cancel: true,
            }
        }

        fn failure(error: BackendError) -> Self {
            Self {
                result: Err(error),
                calls: AtomicUsize::new(0),
                requests: std::sync::Mutex::new(Vec::new()),
                delay_ms: 0,
                honor_cancel: true,
            }
        }
    }

    impl QuantumBackend for ScriptedSinglePointBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Pyscf
        }

        fn probe(&self) -> Result<BackendDescriptor, BackendError> {
            Ok(fake_backend_descriptor())
        }

        fn calculate_single_point(
            &self,
            request: &SinglePointRequest,
            cancel: &AtomicBool,
        ) -> Result<SinglePointOutput, BackendError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.requests
                .lock()
                .expect("test request recorder mutex")
                .push(request.clone());
            let started = std::time::Instant::now();
            while started.elapsed() < Duration::from_millis(self.delay_ms) {
                if self.honor_cancel && cancel.load(Ordering::SeqCst) {
                    return Err(BackendError::Cancelled);
                }
                thread::sleep(Duration::from_millis(1));
            }
            self.result.clone()
        }
    }

    fn available_test_backend_resource(
        calculation_backend: Arc<dyn QuantumBackend>,
    ) -> ActiveBackendResource {
        let runtime = BackendVerletRuntime::new(calculation_backend, fake_backend_descriptor());
        let reanalysis_runtime =
            BackendReanalysisRuntime::new(runtime.backend_handle(), fake_backend_descriptor());
        ActiveBackendResource {
            selected_kind: BackendKind::Pyscf,
            state: ActiveBackendState::Available {
                runtime: Box::new(runtime),
                reanalysis_runtime: Box::new(reanalysis_runtime),
                descriptor: fake_backend_descriptor(),
            },
            ready_computation: None,
            committed_quantum_output: None,
            pending_langevin_rng: None,
            pending_manual_bond_reanalysis: None,
        }
    }

    fn drain_manual_reanalysis_until_complete(
        session: &mut SessionState,
        backend: &mut ActiveBackendResource,
        shell: &mut ShellUiState,
    ) {
        for _ in 0..2_000 {
            drain_manual_bond_reanalysis_messages_inner(session, backend, shell);
            if backend.pending_manual_bond_reanalysis.is_none() {
                return;
            }
            thread::sleep(Duration::from_millis(1));
        }
        panic!("manual reanalysis did not reach drained terminal bookkeeping");
    }

    fn two_hydrogen_ids(session: &SessionState) -> (AtomId, AtomId) {
        let mut atoms = session.scene().atoms().map(|atom| atom.id());
        (
            atoms.next().expect("first hydrogen"),
            atoms.next().expect("second hydrogen"),
        )
    }

    fn prime_test_quantum_connectivity(session: &mut SessionState) {
        let (first, second) = two_hydrogen_ids(session);
        let endpoints = BondEndpoints::new(first, second).expect("distinct hydrogen endpoints");
        let provenance = AnalysisProvenance::quantum_backend(
            "test-backend",
            "test-backend-version",
            "test-method",
        )
        .expect("valid quantum test provenance");
        let generation = CalculationGeneration(session.calculation_generation());
        session
            .update_quantum_connectivity(
                [QuantumBondOrderObservation {
                    endpoints,
                    order: BondOrder::new(1.0).expect("valid test bond order"),
                    confidence: AnalysisConfidence::Unknown,
                }],
                generation,
                provenance,
            )
            .expect("test quantum connectivity should update");
        assert!(connectivity_is_current(session));
    }

    #[test]
    fn molecule_deletion_cancels_active_verlet_work_and_never_commits_stale_output() {
        let mut session = two_hydrogen_session();
        let (first, second) = two_hydrogen_ids(&session);
        let blocking_backend = Arc::new(BlockingCalcBackend::new());
        let mut backend = available_test_backend_resource(blocking_backend.clone());
        let mut shell = ShellUiState::default();
        let mut focus_model = FocusModel::default();
        session.controller_mut().pause();
        session
            .controller_mut()
            .request_single_step()
            .expect("single-step request should queue work");
        start_backend_calculation_if_needed(&mut session, &mut backend, &mut shell);
        assert!(matches!(
            session.controller().calculation_status(),
            CalculationStatus::Pending { .. }
        ));
        assert!(backend.verlet_worker_busy_or_active());
        for _ in 0..1_000 {
            if blocking_backend.calls.load(Ordering::SeqCst) != 0 {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            blocking_backend.calls.load(Ordering::SeqCst),
            1,
            "the blocking fake must be inside its cancellable calculation before deletion"
        );

        assert!(delete_focused_target_with_notice(
            &mut session,
            &mut focus_model,
            &mut shell,
            &mut backend,
            FocusedDeletionTarget::Molecule {
                atom_ids: vec![first, second],
            },
        ));
        assert_eq!(session.scene().atom_count(), 0);
        assert!(matches!(
            session.controller().calculation_status(),
            CalculationStatus::Idle
        ));
        assert!(backend.ready_computation.is_none());

        for _ in 0..1_000 {
            drain_backend_verlet_messages_inner(&mut session, &mut backend, &mut shell);
            if blocking_backend.saw_cancel.load(Ordering::SeqCst)
                || !backend.verlet_worker_busy_or_active()
            {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        let cancellation_observed = blocking_backend.saw_cancel.load(Ordering::SeqCst);
        // Open the gate even on failure so the test worker cannot outlive the
        // test. If deletion did not cancel it, this terminal success is still
        // required to be discarded by exact-token staleness guards.
        blocking_backend.gate.store(true, Ordering::SeqCst);
        for _ in 0..2_000 {
            drain_backend_verlet_messages_inner(&mut session, &mut backend, &mut shell);
            if !backend.verlet_worker_busy_or_active() {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }

        assert!(
            cancellation_observed,
            "deletion must cooperatively cancel the exact stale Verlet worker"
        );
        assert!(!backend.verlet_worker_busy_or_active());
        assert_eq!(session.scene().atom_count(), 0);
        assert_eq!(session.controller().simulation_time().as_f64(), 0.0);
        assert!(backend.ready_computation.is_none());
    }

    #[test]
    fn molecule_deletion_discards_ready_verlet_computation_for_invalidated_token() {
        let mut session = two_hydrogen_session();
        let (first, second) = two_hydrogen_ids(&session);
        let mut backend =
            available_test_backend_resource(Arc::new(ScriptedSinglePointBackend::success(0.8)));
        let mut shell = ShellUiState::default();
        let mut focus_model = FocusModel::default();
        session.controller_mut().pause();
        session
            .controller_mut()
            .request_single_step()
            .expect("single-step request should queue work");
        start_backend_calculation_if_needed(&mut session, &mut backend, &mut shell);
        for _ in 0..2_000 {
            drain_backend_verlet_messages_inner(&mut session, &mut backend, &mut shell);
            if backend.ready_computation.is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert!(
            backend.ready_computation.is_some(),
            "fast scripted backend should produce one paused ready computation"
        );
        assert!(matches!(
            session.controller().calculation_status(),
            CalculationStatus::ReadyToIntegrate { .. }
        ));

        assert!(delete_focused_target_with_notice(
            &mut session,
            &mut focus_model,
            &mut shell,
            &mut backend,
            FocusedDeletionTarget::Molecule {
                atom_ids: vec![first, second],
            },
        ));

        assert!(
            backend.ready_computation.is_none(),
            "the ready computation for the invalidated pre-delete token must be dropped"
        );
        assert!(matches!(
            session.controller().calculation_status(),
            CalculationStatus::Idle
        ));
        assert_eq!(session.scene().atom_count(), 0);
        assert_eq!(session.controller().simulation_time().as_f64(), 0.0);
    }

    #[test]
    fn molecule_deletion_supersedes_manual_reanalysis_and_drains_terminal_as_bookkeeping() {
        let mut session = two_hydrogen_session();
        session.set_bond_analysis_mode(BondAnalysisMode::Quantum);
        let (first, second) = two_hydrogen_ids(&session);
        let mut scripted = ScriptedSinglePointBackend::success(0.9);
        scripted.delay_ms = 30;
        scripted.honor_cancel = true;
        let mut backend = available_test_backend_resource(Arc::new(scripted));
        let mut shell = ShellUiState::default();
        let mut focus_model = FocusModel::default();
        let outcome =
            attempt_manual_bond_formation(&mut session, &mut backend, first, second, false);
        assert!(matches!(
            outcome,
            ManualBondFormationAttemptOutcome::Started { .. }
        ));
        assert!(backend.pending_manual_bond_reanalysis.is_some());

        assert!(delete_focused_target_with_notice(
            &mut session,
            &mut focus_model,
            &mut shell,
            &mut backend,
            FocusedDeletionTarget::Molecule {
                atom_ids: vec![first, second],
            },
        ));

        assert_eq!(session.scene().atom_count(), 0);
        assert!(backend.pending_manual_bond_reanalysis.is_none());
        assert!(shell.manual_bond_reanalysis_terminal_notice.is_none());
        assert!(
            shell.analysis_notice.as_deref().is_some_and(|notice| {
                notice.contains("superseded") && notice.contains("never committed")
            }),
            "deletion must explain exact manual-reanalysis supersession, got {:?}",
            shell.analysis_notice
        );

        for _ in 0..2_000 {
            drain_manual_bond_reanalysis_messages_inner(&mut session, &mut backend, &mut shell);
            if !backend.reanalysis_worker_busy_or_active() {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert!(!backend.reanalysis_worker_busy_or_active());
        assert_eq!(session.scene().derived_connectivity().bonds().count(), 0);
        assert_eq!(session.scene().atom_count(), 0);
    }

    #[test]
    fn manual_bond_formation_success_commits_only_validated_reanalysis_connectivity() {
        let mut session = two_hydrogen_session();
        session.set_bond_analysis_mode(BondAnalysisMode::Quantum);
        let (first, second) = two_hydrogen_ids(&session);
        let initial_revision = session.scene().structure_revision();
        let scripted_backend = Arc::new(ScriptedSinglePointBackend::success(0.8));
        let mut backend = available_test_backend_resource(scripted_backend.clone());
        let mut shell = ShellUiState::default();

        let outcome =
            attempt_manual_bond_formation(&mut session, &mut backend, first, second, false);
        let ManualBondFormationAttemptOutcome::Started {
            job_id,
            generation,
            structure_revision,
            ..
        } = outcome
        else {
            panic!("manual formation should start reanalysis, got {outcome:?}");
        };
        assert!(matches!(
            session.controller().playback_state(),
            PlaybackState::Paused
        ));
        assert!(structure_revision > initial_revision);
        assert_eq!(
            backend.pending_manual_bond_reanalysis.unwrap().job_id,
            job_id
        );
        assert_eq!(session.scene().derived_connectivity().bonds().count(), 0);
        let positions = session
            .scene()
            .atoms()
            .map(|atom| {
                (
                    atom.position().x().value(),
                    atom.position().y().value(),
                    atom.position().z().value(),
                )
            })
            .collect::<Vec<_>>();
        assert!((positions[0].0 - 0.06).abs() < 1e-12);
        assert!((positions[1].0 - 0.68).abs() < 1e-12);

        drain_manual_reanalysis_until_complete(&mut session, &mut backend, &mut shell);

        assert_eq!(scripted_backend.calls.load(Ordering::SeqCst), 1);
        let recorded_request = scripted_backend
            .requests
            .lock()
            .expect("request recorder")
            .first()
            .expect("one reanalysis request")
            .clone();
        assert!(single_point_request_matches_scene(
            &recorded_request,
            session.scene()
        ));
        assert_eq!(session.scene().derived_connectivity().bonds().count(), 1);
        assert!(matches!(
            session.scene().connectivity_status(),
            ConnectivityStatus::Current { generation: committed, .. } if committed == CalculationGeneration(generation)
        ));
        assert!(
            shell.analysis_notice.as_deref().is_some_and(|notice| {
                notice.contains("manual formation geometry") && notice.contains("1 formed")
            }),
            "success notice must be honest, got {:?}",
            shell.analysis_notice
        );
    }

    #[test]
    fn manual_bond_formation_backend_failure_never_commits_or_falls_back() {
        let mut session = two_hydrogen_session();
        session.set_bond_analysis_mode(BondAnalysisMode::Quantum);
        let (first, second) = two_hydrogen_ids(&session);
        let mut backend =
            available_test_backend_resource(Arc::new(ScriptedSinglePointBackend::failure(
                BackendError::BackendFailed("scripted exact failure".to_owned()),
            )));
        let mut shell = ShellUiState::default();

        let outcome =
            attempt_manual_bond_formation(&mut session, &mut backend, first, second, false);
        assert!(matches!(
            outcome,
            ManualBondFormationAttemptOutcome::Started { .. }
        ));
        drain_manual_reanalysis_until_complete(&mut session, &mut backend, &mut shell);

        assert_eq!(session.scene().derived_connectivity().bonds().count(), 0);
        assert!(!connectivity_is_current(&session));
        assert!(
            shell.analysis_notice.as_deref().is_some_and(|notice| {
                notice.contains("scripted exact failure")
                    && notice.contains("no distance fallback was substituted")
                    && !notice.contains("scientific backend failure; existing connectivity")
            }),
            "failure notice must preserve exact backend failure, got {:?}",
            shell.analysis_notice
        );
    }

    #[test]
    fn manual_bond_formation_cancellation_and_stale_success_are_bookkeeping_only() {
        for honor_cancel in [true, false] {
            let mut session = two_hydrogen_session();
            session.set_bond_analysis_mode(BondAnalysisMode::Quantum);
            let (first, second) = two_hydrogen_ids(&session);
            let mut scripted = ScriptedSinglePointBackend::success(0.9);
            scripted.delay_ms = 20;
            scripted.honor_cancel = honor_cancel;
            let mut backend = available_test_backend_resource(Arc::new(scripted));
            let mut shell = ShellUiState::default();
            let outcome =
                attempt_manual_bond_formation(&mut session, &mut backend, first, second, false);
            assert!(matches!(
                outcome,
                ManualBondFormationAttemptOutcome::Started { .. }
            ));

            session
                .apply_command(DomainCommand::move_atom(
                    second,
                    Position::new(1.5, 0.0, 0.0).expect("finite test position"),
                ))
                .expect("authoritative edit should supersede the job");
            drain_manual_reanalysis_until_complete(&mut session, &mut backend, &mut shell);
            assert_eq!(session.scene().derived_connectivity().bonds().count(), 0);
            assert!(
                shell.control_notice.as_deref().is_some_and(|notice| {
                    notice.contains("superseded") && notice.contains("never committed")
                }),
                "edit supersession must be explicit, got {:?}",
                shell.control_notice
            );
        }
    }

    #[test]
    fn manual_reanalysis_and_verlet_overlap_are_refused_in_both_directions() {
        let mut session = two_hydrogen_session();
        let (first, second) = two_hydrogen_ids(&session);
        let blocking_backend = Arc::new(BlockingCalcBackend::new());
        let mut backend = available_test_backend_resource(blocking_backend.clone());
        session.controller_mut().pause();
        session
            .controller_mut()
            .request_single_step()
            .expect("single-step request should queue work");
        let mut shell = ShellUiState::default();
        start_backend_calculation_if_needed(&mut session, &mut backend, &mut shell);
        assert!(backend.verlet_worker_busy_or_active());

        let before = session.scene().clone();
        let outcome =
            attempt_manual_bond_formation(&mut session, &mut backend, first, second, false);
        assert!(matches!(
            outcome,
            ManualBondFormationAttemptOutcome::RejectedBeforeEdit {
                reason: ManualBondFormationDisabledReason::VerletWorkerActiveOrBusy(_)
            }
        ));
        assert_eq!(session.scene(), &before);
        blocking_backend.gate.store(true, Ordering::SeqCst);
        for _ in 0..2_000 {
            drain_backend_verlet_messages_inner(&mut session, &mut backend, &mut shell);
            if !backend.verlet_worker_busy_or_active() {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert!(!backend.verlet_worker_busy_or_active());

        // A queued dynamics step must not start while manual reanalysis is busy.
        let mut reverse_session = two_hydrogen_session();
        let (first, second) = two_hydrogen_ids(&reverse_session);
        reverse_session.controller_mut().pause();
        reverse_session
            .controller_mut()
            .request_single_step()
            .expect("single-step request should queue work");
        let mut manual_backend_impl = ScriptedSinglePointBackend::success(0.8);
        manual_backend_impl.delay_ms = 30;
        let mut backend = available_test_backend_resource(Arc::new(manual_backend_impl));
        let outcome =
            attempt_manual_bond_formation(&mut reverse_session, &mut backend, first, second, false);
        assert!(matches!(
            outcome,
            ManualBondFormationAttemptOutcome::Started { .. }
        ));
        assert!(backend.reanalysis_worker_busy_or_active());
        let status_before = reverse_session.controller().calculation_status();
        start_backend_calculation_if_needed(&mut reverse_session, &mut backend, &mut shell);
        assert_eq!(
            reverse_session.controller().calculation_status(),
            status_before
        );
        assert!(!matches!(
            reverse_session.controller().calculation_status(),
            CalculationStatus::Pending { .. }
        ));
        drain_manual_reanalysis_until_complete(&mut reverse_session, &mut backend, &mut shell);
    }

    #[test]
    fn manual_bond_formation_invalid_endpoints_do_not_mutate_or_pause() {
        let mut session = two_hydrogen_session();
        let (first, _) = two_hydrogen_ids(&session);
        let playback_before = session.controller().playback_state();
        let scene_before = session.scene().clone();
        let mut backend =
            available_test_backend_resource(Arc::new(ScriptedSinglePointBackend::success(0.8)));

        let outcome =
            attempt_manual_bond_formation(&mut session, &mut backend, first, first, false);
        assert!(matches!(
            outcome,
            ManualBondFormationAttemptOutcome::RejectedBeforeEdit {
                reason: ManualBondFormationDisabledReason::GeometryNotPlannable(_)
            }
        ));
        assert_eq!(session.scene(), &scene_before);
        assert_eq!(session.controller().playback_state(), playback_before);

        let mut placement_session = two_hydrogen_session();
        let (first, second) = two_hydrogen_ids(&placement_session);
        let outcome = attempt_manual_bond_formation(
            &mut placement_session,
            &mut backend,
            first,
            second,
            true,
        );
        assert!(matches!(
            outcome,
            ManualBondFormationAttemptOutcome::RejectedBeforeEdit {
                reason: ManualBondFormationDisabledReason::PlacementActive
            }
        ));
        assert!(matches!(
            placement_session.controller().playback_state(),
            PlaybackState::Running
        ));

        // Berkelium intentionally has no sourced covalent radius in the real
        // reference data; the app gate must surface that exact absence rather
        // than substituting a radius by fiat.
        let mut missing_radius_session = distance_test_session();
        let hydrogen = add_test_hydrogen(
            &mut missing_radius_session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        let berkelium = add_test_species(
            &mut missing_radius_session,
            97,
            150,
            Position::new(2.0, 0.0, 0.0).expect("finite test position"),
        );
        let scene_before = missing_radius_session.scene().clone();
        let outcome = attempt_manual_bond_formation(
            &mut missing_radius_session,
            &mut backend,
            hydrogen,
            berkelium,
            false,
        );
        let ManualBondFormationAttemptOutcome::RejectedBeforeEdit {
            reason: ManualBondFormationDisabledReason::GeometryNotPlannable(error),
        } = outcome
        else {
            panic!("missing radius should reject before edit, got {outcome:?}");
        };
        assert!(error.contains("missing covalent radius"));
        assert!(error.contains("atomic number 97"));
        assert_eq!(missing_radius_session.scene(), &scene_before);
    }

    #[test]
    fn manual_bond_endpoint_capture_requires_raw_pointer_hit_and_prior_atom_focus() {
        let target = crate::interaction::AtomId::new(1);
        let focused = crate::interaction::AtomId::new(2);
        assert_eq!(
            manual_bond_endpoints_from_invocation(
                Some(HitTarget::Atom(target)),
                Some(&Focus::Atom(focused)),
            ),
            Some((target, focused))
        );
        assert_eq!(
            manual_bond_endpoints_from_invocation(None, Some(&Focus::Atom(focused))),
            None,
            "keyboard-opened menus cannot invent the second endpoint"
        );
        assert_eq!(
            manual_bond_endpoints_from_invocation(
                Some(HitTarget::Atom(target)),
                Some(&Focus::Atom(target)),
            ),
            None
        );
        assert_eq!(
            manual_bond_endpoints_from_invocation(
                Some(HitTarget::Atom(target)),
                Some(&Focus::Empty),
            ),
            None
        );
    }

    #[test]
    fn manual_bond_gate_reports_backend_unavailability_before_worker_gates() {
        let session = two_hydrogen_session();
        let (first, second) = two_hydrogen_ids(&session);
        let backend = ActiveBackendResource {
            selected_kind: BackendKind::Pyscf,
            state: ActiveBackendState::Unavailable {
                error: "scripted unavailable".to_owned(),
            },
            ready_computation: None,
            committed_quantum_output: None,
            pending_langevin_rng: None,
            pending_manual_bond_reanalysis: None,
        };
        let gate = manual_bond_formation_gate_for_domain_endpoints(
            session.scene(),
            &backend,
            false,
            first,
            second,
        );
        assert!(!gate.enabled);
        assert_eq!(
            gate.disabled_reason,
            Some(ManualBondFormationDisabledReason::BackendUnavailable(
                "scripted unavailable".to_owned()
            ))
        );
    }

    fn begin_langevin_single_step(
        session: &mut SessionState,
    ) -> (Xoshiro256StarStar, Xoshiro256StarStar) {
        session.set_thermostat(ThermostatSettings::Langevin(LangevinSettings::default()));
        session.controller_mut().pause();
        session
            .controller_mut()
            .request_single_step()
            .expect("single-step request should enqueue work");
        let authoritative_before = session.rng().clone();
        let mut expected_after = authoritative_before.clone();
        let atom_ids = session
            .scene()
            .atoms()
            .map(|atom| atom.id())
            .collect::<Vec<_>>();
        sample_langevin_noise(&atom_ids, &mut expected_after)
            .expect("unique test atom IDs should sample Langevin noise");
        (authoritative_before, expected_after)
    }

    fn pending_calculation_token(session: &SessionState) -> CalculationToken {
        match session.controller().calculation_status() {
            CalculationStatus::Pending { token, .. } => token,
            ref unexpected => panic!("expected a pending calculation, got {unexpected:?}"),
        }
    }

    #[test]
    fn langevin_start_samples_token_bound_candidate_without_advancing_session_rng() {
        let mut session = two_hydrogen_session();
        let (authoritative_before, expected_after) = begin_langevin_single_step(&mut session);
        let calculation_backend = Arc::new(BlockingCalcBackend::new());
        calculation_backend.gate.store(true, Ordering::SeqCst);
        let mut backend = available_test_backend_resource(calculation_backend);
        let mut shell = ShellUiState::default();

        start_backend_calculation_if_needed(&mut session, &mut backend, &mut shell);

        let token = pending_calculation_token(&session);
        let (candidate_token, candidate_rng) = backend
            .pending_langevin_rng
            .as_ref()
            .expect("the started Langevin attempt must retain a token-bound RNG candidate");
        assert_eq!(*candidate_token, token);
        assert_eq!(candidate_rng.state(), expected_after.state());
        assert_eq!(
            session.rng().state(),
            authoritative_before.state(),
            "sampling is commit-only: starting the worker must not advance authoritative RNG state"
        );
        assert!(
            shell.control_notice.is_none(),
            "valid Langevin startup should not produce a control notice: {:?}",
            shell.control_notice
        );
    }

    #[test]
    fn committed_langevin_step_adopts_exactly_the_pre_sampled_rng_candidate() {
        let mut session = two_hydrogen_session();
        let (authoritative_before, expected_after) = begin_langevin_single_step(&mut session);
        assert_ne!(
            authoritative_before.state(),
            expected_after.state(),
            "the two-hydrogen test must consume twelve standard-normal draws"
        );
        let calculation_backend = Arc::new(BlockingCalcBackend::new());
        calculation_backend.gate.store(true, Ordering::SeqCst);
        let mut backend = available_test_backend_resource(calculation_backend);
        let mut shell = ShellUiState::default();

        start_backend_calculation_if_needed(&mut session, &mut backend, &mut shell);
        let token = pending_calculation_token(&session);
        for _ in 0..2_000 {
            drain_backend_verlet_messages_inner(&mut session, &mut backend, &mut shell);
            if backend.ready_computation.is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert!(
            backend
                .ready_computation
                .as_ref()
                .is_some_and(|computation| computation.token() == token
                    && computation.langevin_settings().is_some()),
            "the exact Langevin computation should be ready for commit"
        );
        assert!(backend.pending_langevin_rng.is_some());

        commit_ready_backend_step_if_possible(&mut session, &mut backend, &mut shell);

        assert_eq!(session.rng().state(), expected_after.state());
        assert!(backend.pending_langevin_rng.is_none());
        assert!(backend.ready_computation.is_none());
        assert_eq!(
            session.controller().simulation_time().as_f64(),
            session.controller().timestep().as_femtoseconds()
        );
        assert!(matches!(
            session.controller().playback_state(),
            PlaybackState::Paused
        ));
    }

    #[test]
    fn committed_quantum_step_refreshes_connectivity_at_the_commit_boundary() {
        let mut session = two_hydrogen_session();
        session.set_bond_analysis_mode(BondAnalysisMode::Quantum);
        session.controller_mut().pause();
        session
            .controller_mut()
            .request_single_step()
            .expect("single-step request should queue work");
        let mut backend =
            available_test_backend_resource(Arc::new(ScriptedSinglePointBackend::success(0.8)));
        let mut shell = ShellUiState::default();

        start_backend_calculation_if_needed(&mut session, &mut backend, &mut shell);
        for _ in 0..2_000 {
            drain_backend_verlet_messages_inner(&mut session, &mut backend, &mut shell);
            if backend.ready_computation.is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert!(
            backend.ready_computation.is_some(),
            "fast scripted backend should produce one ready computation"
        );
        assert!(
            !connectivity_is_current(&session),
            "the pre-commit test scene must not accidentally already contain current connectivity"
        );

        commit_ready_backend_step_if_possible(&mut session, &mut backend, &mut shell);

        assert!(
            connectivity_is_current(&session),
            "connectivity must be refreshed before the next render after generation invalidation"
        );
        assert_eq!(session.scene().derived_connectivity().bonds().count(), 1);
        assert!(
            session.display_connectivity_cache_is_current(),
            "the same successful conversion should install the current display-only cache"
        );
    }

    #[test]
    fn committed_distance_step_refreshes_connectivity_at_the_commit_boundary() {
        let mut session = two_hydrogen_session();
        assert_eq!(
            session.bond_analysis_mode(),
            BondAnalysisMode::DistanceFallback
        );
        session.controller_mut().pause();
        session
            .controller_mut()
            .request_single_step()
            .expect("single-step request should queue work");
        let mut backend =
            available_test_backend_resource(Arc::new(ScriptedSinglePointBackend::success(0.8)));
        let mut shell = ShellUiState::default();

        start_backend_calculation_if_needed(&mut session, &mut backend, &mut shell);
        for _ in 0..2_000 {
            drain_backend_verlet_messages_inner(&mut session, &mut backend, &mut shell);
            if backend.ready_computation.is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert!(
            backend.ready_computation.is_some(),
            "fast scripted backend should produce one ready computation"
        );
        assert!(
            !connectivity_is_current(&session),
            "the pre-commit test scene must not accidentally already contain current connectivity"
        );

        commit_ready_backend_step_if_possible(&mut session, &mut backend, &mut shell);

        assert!(
            connectivity_is_current(&session),
            "distance connectivity must be refreshed before the next render after generation invalidation"
        );
        assert_eq!(session.scene().derived_connectivity().bonds().count(), 1);
        assert_eq!(
            session.scene().derived_connectivity().last_mode(),
            Some(BondAnalysisMode::DistanceFallback)
        );
    }

    fn insert_test_render_assets(world: &mut World) {
        let mut meshes = Assets::<Mesh>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let render_assets = SceneRenderAssets {
            atom_mesh: meshes.add(Sphere::new(1.0)),
            bond_mesh: meshes.add(Cylinder::new(1.0, 1.0)),
            atom_outline_material: materials.add(StandardMaterial::default()),
            bond_outline_material: materials.add(StandardMaterial::default()),
            bond_material: materials.add(StandardMaterial::default()),
            cached_bond_material: materials.add(StandardMaterial::default()),
            placement_ghost_material: materials.add(StandardMaterial::default()),
            placement_plane_material: materials.add(StandardMaterial::default()),
            hidden_bond_hover_material: materials.add(StandardMaterial::default()),
        };
        world.insert_resource(meshes);
        world.insert_resource(materials);
        world.insert_resource(render_assets);
    }

    fn render_test_world(session: SessionState, shell: ShellUiState) -> World {
        let mut world = World::new();
        world.insert_resource(SessionResource(session));
        world.insert_resource(shell);
        world.insert_resource(FocusResource::default());
        world.insert_resource(HoverState::default());
        world.insert_resource(PlacementGhostResource::default());
        world.insert_resource(PlacementMachineResource::default());
        world.insert_resource(SceneRenderState::default());
        insert_test_render_assets(&mut world);
        world
    }

    fn bond_visual_count(world: &mut World) -> usize {
        let mut query = world.query_filtered::<Entity, With<BondVisual>>();
        query.iter(world).count()
    }

    /// Test stand-in for the authoritative placement commit that viewport input
    /// can perform after the earlier connectivity-maintenance system has run.
    /// It uses the same pointer-release completion helper as the production
    /// viewport system rather than committing through a test-only shortcut.
    fn placement_style_authoritative_edit_system(
        mut session: ResMut<SessionResource>,
        mut shell: ResMut<ShellUiState>,
        mut placement_machine: ResMut<PlacementMachineResource>,
        mut placement_ghost: ResMut<PlacementGhostResource>,
    ) {
        shell.atom_placement_payload = Some(AddAtomForm::quick_add(
            element_by_number(1).expect("hydrogen data"),
        ));
        placement_machine.0 = begun_placement_machine();
        let ray = InteractionRay::new(Vec3::ZERO, Vec3::Z).expect("valid test ray");
        complete_pointer_placement_release(
            &mut placement_machine.0,
            Some(ray),
            Vec2::new(50.0, 50.0),
            InputGate::INSIDE_VIEWPORT,
            &mut session.0,
            &mut shell,
            &mut placement_ghost,
        );
        assert_eq!(
            session.0.scene().atom_count(),
            2,
            "the placement-style test edit must commit before the render barrier: {:?}",
            shell.control_notice
        );
    }

    #[test]
    fn placement_edit_refreshes_distance_connectivity_before_render_sync_in_one_schedule_pass() {
        let mut session = distance_test_session();
        add_test_hydrogen(
            &mut session,
            Position::new(0.74, 0.0, 0.0).expect("finite test position"),
        );
        refresh_test_distance_connectivity(&mut session);
        assert!(connectivity_is_current(&session));
        let generation_before = session.calculation_generation();
        let revision_before = session.scene().structure_revision();
        let mut world = render_test_world(session, ShellUiState::default());

        // This chain mirrors the relevant production ordering: a viewport-input
        // authoritative mutation, the post-mutation distance barrier, then the
        // scene-to-render synchronization boundary.
        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                placement_style_authoritative_edit_system,
                refresh_stale_distance_connectivity_before_render,
                sync_scene_rendering,
                ApplyDeferred,
            )
                .chain(),
        );
        schedule.run(&mut world);

        let session = &world.resource::<SessionResource>().0;
        assert!(
            session.calculation_generation() > generation_before,
            "the placement command must invalidate the pre-edit calculation generation"
        );
        assert!(
            session.scene().structure_revision() > revision_before,
            "the placement command must invalidate the pre-edit structure revision"
        );
        assert!(
            connectivity_is_current(session),
            "distance connectivity must be current when render synchronization consumes it"
        );
        assert_eq!(session.scene().derived_connectivity().bonds().count(), 1);

        let signature = world
            .resource::<SceneRenderState>()
            .signature
            .as_ref()
            .expect("render synchronization should record one signature");
        assert!(signature.connectivity_current);
        assert_eq!(signature.connectivity_len, 1);
        assert_eq!(
            signature.active_analysis_mode,
            BondAnalysisMode::DistanceFallback
        );
        assert_eq!(
            bond_visual_count(&mut world),
            1,
            "the render boundary should see exactly the newly derived H-H bond"
        );
    }

    #[test]
    fn zero_atom_bookkeeping_commit_preserves_current_distance_connectivity_without_reanalysis() {
        let mut session = distance_test_session();
        refresh_test_distance_connectivity(&mut session);
        assert!(connectivity_is_current(&session));
        let generation_before = session.calculation_generation();
        let revision_before = session.scene().structure_revision();
        session.controller_mut().pause();
        session
            .controller_mut()
            .request_single_step()
            .expect("single-step request should queue exact zero-atom bookkeeping");
        let shell = ShellUiState {
            analysis_notice: Some("distance barrier no-op sentinel".to_owned()),
            ..Default::default()
        };
        let mut world = render_test_world(session, shell);
        world.insert_resource(Time::<()>::default());
        world.insert_resource(unavailable_test_backend_resource());

        // Use the production simulation system rather than duplicating its loop:
        // zero-atom bookkeeping may commit time, but it has no authoritative
        // positions/electronic input to mutate and therefore must not invalidate
        // connectivity or trigger another pair-analysis pass.
        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                simulation_tick,
                refresh_stale_distance_connectivity_before_render,
                sync_scene_rendering,
                ApplyDeferred,
            )
                .chain(),
        );
        schedule.run(&mut world);

        let session = &world.resource::<SessionResource>().0;
        assert!(
            session.controller().simulation_time().as_f64() > 0.0,
            "the test must actually commit zero-atom simulation-time bookkeeping"
        );
        assert_eq!(session.calculation_generation(), generation_before);
        assert_eq!(session.scene().structure_revision(), revision_before);
        assert!(connectivity_is_current(session));
        assert!(
            !distance_connectivity_refresh_needed(session),
            "an exact zero-atom time commit is not an authoritative connectivity invalidation"
        );
        assert_eq!(
            world.resource::<ShellUiState>().analysis_notice.as_deref(),
            Some("distance barrier no-op sentinel"),
            "the post-mutation barrier must not reanalyze or overwrite notices when connectivity is already current"
        );
        let signature = world
            .resource::<SceneRenderState>()
            .signature
            .as_ref()
            .expect("render synchronization should record one signature");
        assert!(signature.connectivity_current);
        assert_eq!(signature.connectivity_len, 0);
    }

    #[test]
    fn post_mutation_distance_refresh_is_noop_when_distance_connectivity_is_already_current() {
        let mut session = two_hydrogen_session();
        refresh_test_distance_connectivity(&mut session);
        assert!(connectivity_is_current(&session));
        assert!(!distance_connectivity_refresh_needed(&session));
        let generation_before = session.calculation_generation();
        let cache_generation_before = session.scene().derived_connectivity().last_generation();
        let bond_ids_before = session
            .scene()
            .derived_connectivity()
            .bonds()
            .map(|bond| bond.id())
            .collect::<Vec<_>>();
        let shell = ShellUiState {
            analysis_notice: Some("current-cache sentinel".to_owned()),
            ..Default::default()
        };
        let mut world = render_test_world(session, shell);

        let mut schedule = Schedule::default();
        schedule.add_systems(refresh_stale_distance_connectivity_before_render);
        schedule.run(&mut world);

        let session = &world.resource::<SessionResource>().0;
        assert_eq!(session.calculation_generation(), generation_before);
        assert_eq!(
            session.scene().derived_connectivity().last_generation(),
            cache_generation_before
        );
        assert_eq!(
            session
                .scene()
                .derived_connectivity()
                .bonds()
                .map(|bond| bond.id())
                .collect::<Vec<_>>(),
            bond_ids_before
        );
        assert_eq!(
            world.resource::<ShellUiState>().analysis_notice.as_deref(),
            Some("current-cache sentinel"),
            "a current cache is already presentable, so the barrier must not pay for another analysis"
        );
    }

    #[test]
    fn post_mutation_distance_refresh_keeps_stale_quantum_connectivity_fail_closed() {
        let mut session = two_hydrogen_session();
        session.set_bond_analysis_mode(BondAnalysisMode::Quantum);
        prime_test_quantum_connectivity(&mut session);
        assert!(connectivity_is_current(&session));
        let quantum_cache_generation = session.scene().derived_connectivity().last_generation();
        let second = session
            .scene()
            .atoms()
            .nth(1)
            .expect("second hydrogen")
            .id();
        session
            .apply_command(DomainCommand::move_atom(
                second,
                Position::new(0.75, 0.0, 0.0).expect("finite test position"),
            ))
            .expect("test move should invalidate quantum connectivity");
        assert!(!connectivity_is_current(&session));
        let shell = ShellUiState {
            analysis_notice: Some("quantum fail-closed sentinel".to_owned()),
            ..Default::default()
        };
        let mut world = render_test_world(session, shell);

        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                refresh_stale_distance_connectivity_before_render,
                sync_scene_rendering,
                ApplyDeferred,
            )
                .chain(),
        );
        schedule.run(&mut world);

        let session = &world.resource::<SessionResource>().0;
        assert!(
            !connectivity_is_current(session),
            "the distance-only barrier must not freshen or reinterpret quantum connectivity"
        );
        assert_eq!(
            session.scene().derived_connectivity().last_mode(),
            Some(BondAnalysisMode::Quantum)
        );
        assert_eq!(
            session.scene().derived_connectivity().last_generation(),
            quantum_cache_generation
        );
        assert_eq!(
            world.resource::<ShellUiState>().analysis_notice.as_deref(),
            Some("quantum fail-closed sentinel")
        );
        let signature = world
            .resource::<SceneRenderState>()
            .signature
            .as_ref()
            .expect("render synchronization should record one signature");
        assert!(!signature.connectivity_current);
        assert_eq!(
            bond_visual_count(&mut world),
            0,
            "stale quantum connectivity must remain hidden rather than re-presented"
        );
    }

    #[test]
    fn committed_quantum_step_missing_end_bond_order_evidence_fails_closed() {
        let mut session = two_hydrogen_session();
        session.set_bond_analysis_mode(BondAnalysisMode::Quantum);
        prime_test_quantum_connectivity(&mut session);
        session.controller_mut().pause();
        session
            .controller_mut()
            .request_single_step()
            .expect("single-step request should queue work");
        let mut backend = available_test_backend_resource(Arc::new(
            ScriptedSinglePointBackend::success_output(provenanced_two_atom_output(None)),
        ));
        let mut shell = ShellUiState::default();

        start_backend_calculation_if_needed(&mut session, &mut backend, &mut shell);
        assert!(
            connectivity_is_current(&session),
            "merely starting the next step must not hide the connectivity that is still current"
        );
        for _ in 0..2_000 {
            drain_backend_verlet_messages_inner(&mut session, &mut backend, &mut shell);
            if backend.ready_computation.is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert!(
            backend.ready_computation.is_some(),
            "fast scripted backend should produce one ready computation"
        );

        commit_ready_backend_step_if_possible(&mut session, &mut backend, &mut shell);

        assert!(
            !connectivity_is_current(&session),
            "missing end-position bond-order evidence must fail closed rather than reuse stale connectivity"
        );
        assert!(
            session.display_connectivity_cache().is_none(),
            "the invalidation path must not bridge the gap with an unprovenanced display cache"
        );
        assert_eq!(graph_snapshot_from_session(&session).bond_count(), 0);
    }

    #[test]
    fn pending_quantum_step_does_not_hide_current_connectivity() {
        let mut session = two_hydrogen_session();
        session.set_bond_analysis_mode(BondAnalysisMode::Quantum);
        prime_test_quantum_connectivity(&mut session);
        session.controller_mut().pause();
        session
            .controller_mut()
            .request_single_step()
            .expect("single-step request should queue work");
        let mut backend =
            available_test_backend_resource(Arc::new(ScriptedSinglePointBackend::success(0.8)));
        let mut shell = ShellUiState::default();

        start_backend_calculation_if_needed(&mut session, &mut backend, &mut shell);

        assert!(matches!(
            session.controller().calculation_status(),
            CalculationStatus::Pending { .. }
        ));
        assert!(
            connectivity_is_current(&session),
            "pending future evidence is not a reason to hide connectivity that still matches the live scene"
        );
        assert!(
            session.display_connectivity_cache_is_current(),
            "the display-only mirror may remain current while the domain cache is authoritative"
        );
    }

    #[test]
    fn cancelled_langevin_step_discards_candidate_without_advancing_session_rng() {
        let mut session = two_hydrogen_session();
        let (authoritative_before, _) = begin_langevin_single_step(&mut session);
        let calculation_backend = Arc::new(BlockingCalcBackend::new());
        let mut backend = available_test_backend_resource(calculation_backend.clone());
        let mut shell = ShellUiState::default();

        start_backend_calculation_if_needed(&mut session, &mut backend, &mut shell);
        let token = pending_calculation_token(&session);
        assert!(backend.pending_langevin_rng.is_some());
        assert!(
            backend
                .runtime_mut()
                .expect("test runtime is available")
                .cancel_active_token(token)
        );
        calculation_backend.gate.store(true, Ordering::SeqCst);

        for _ in 0..2_000 {
            drain_backend_verlet_messages_inner(&mut session, &mut backend, &mut shell);
            if matches!(
                session.controller().calculation_status(),
                CalculationStatus::Idle
            ) {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }

        assert!(matches!(
            session.controller().calculation_status(),
            CalculationStatus::Idle
        ));
        assert!(backend.pending_langevin_rng.is_none());
        assert!(backend.ready_computation.is_none());
        assert_eq!(session.rng().state(), authoritative_before.state());
        assert!(
            shell.control_notice.is_none(),
            "cooperative cancellation is bookkeeping, not a failure notice: {:?}",
            shell.control_notice
        );
    }

    #[test]
    fn failed_langevin_step_discards_candidate_without_advancing_session_rng() {
        let mut session = two_hydrogen_session();
        let (authoritative_before, _) = begin_langevin_single_step(&mut session);
        let mut backend = available_test_backend_resource(Arc::new(FakeProbeBackend::success()));
        let mut shell = ShellUiState::default();

        start_backend_calculation_if_needed(&mut session, &mut backend, &mut shell);
        assert!(backend.pending_langevin_rng.is_some());

        for _ in 0..2_000 {
            drain_backend_verlet_messages_inner(&mut session, &mut backend, &mut shell);
            if matches!(
                session.controller().calculation_status(),
                CalculationStatus::Held { .. }
            ) {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }

        assert!(matches!(
            session.controller().calculation_status(),
            CalculationStatus::Held { .. }
        ));
        assert!(backend.pending_langevin_rng.is_none());
        assert!(backend.ready_computation.is_none());
        assert_eq!(session.rng().state(), authoritative_before.state());
    }

    #[test]
    fn winding_down_worker_does_not_convert_retryable_step_into_spurious_hold() {
        let mut session = two_hydrogen_session();
        session.controller_mut().pause();
        let step = session
            .controller_mut()
            .request_single_step()
            .expect("single-step request should enqueue work");
        let token = session
            .controller_mut()
            .begin_next_calculation()
            .expect("queued single-step work should begin");
        let revision = session.scene().structure_revision();
        let snapshot =
            CalculationSnapshot::from_scene(session.scene(), token, step, &ReferenceDataLookup)
                .expect("two-hydrogen test snapshot should validate");

        let calculation_backend = Arc::new(BlockingCalcBackend::new());
        let mut backend = available_test_backend_resource(
            Arc::clone(&calculation_backend) as Arc<dyn QuantumBackend>
        );
        backend
            .runtime_mut()
            .expect("test runtime is available")
            .start_snapshot(snapshot, revision)
            .expect("first worker should start");
        for _ in 0..2_000 {
            if calculation_backend.calls.load(Ordering::SeqCst) == 1 {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(calculation_backend.calls.load(Ordering::SeqCst), 1);

        let second = session
            .scene()
            .atoms()
            .nth(1)
            .expect("second hydrogen")
            .id();
        session
            .apply_command(DomainCommand::move_atom(
                second,
                Position::new(0.75, 0.0, 0.0).expect("finite position"),
            ))
            .expect("test edit should invalidate the active calculation");
        assert!(session.controller().calculation_needed());
        assert!(matches!(
            session.controller().calculation_status(),
            CalculationStatus::Idle
        ));

        let mut shell = ShellUiState::default();
        start_backend_calculation_if_needed(&mut session, &mut backend, &mut shell);

        assert!(
            matches!(
                session.controller().calculation_status(),
                CalculationStatus::Idle
            ),
            "the ordered step must remain queued while the stale worker winds down, not become a spurious held failure: {:?}",
            session.controller().calculation_status()
        );
        assert!(
            shell.control_notice.is_none(),
            "transient worker occupancy must not be reported as a scientific failure"
        );

        calculation_backend.gate.store(true, Ordering::SeqCst);
    }

    #[test]
    fn backend_status_lines_report_exact_provenance_without_validation_claims() {
        let backend = available_test_backend_resource(
            Arc::new(FakeProbeBackend::success()) as Arc<dyn QuantumBackend>
        );

        let text = backend_status_lines(&backend).join("\n");
        assert!(text.contains("PySCF"));
        assert!(text.contains("0.0-test"));
        assert!(text.contains("fake-method/test-basis"));
        assert!(text.contains("fake method implementation"));
        assert!(text.contains("fake-python"));
        assert!(text.contains("startup probe"));

        let unavailable = ActiveBackendResource {
            selected_kind: BackendKind::Xtb,
            state: ActiveBackendState::Unavailable {
                error: "exact probe failure".to_owned(),
            },
            ready_computation: None,
            committed_quantum_output: None,
            pending_langevin_rng: None,
            pending_manual_bond_reanalysis: None,
        };
        let unavailable_text = backend_status_lines(&unavailable).join("\n");
        assert!(unavailable_text.contains("xTB"));
        assert!(unavailable_text.contains("UNAVAILABLE"));
        assert!(unavailable_text.contains("exact probe failure"));
        assert!(unavailable_text.contains("No fallback to the other quantum backend"));
    }

    struct CountingProbeBackend {
        kind: BackendKind,
        probe_result: Result<BackendDescriptor, BackendError>,
        probe_calls: AtomicUsize,
    }

    impl CountingProbeBackend {
        fn new(kind: BackendKind, probe_result: Result<BackendDescriptor, BackendError>) -> Self {
            Self {
                kind,
                probe_result,
                probe_calls: AtomicUsize::new(0),
            }
        }

        fn probe_calls(&self) -> usize {
            self.probe_calls.load(Ordering::SeqCst)
        }
    }

    impl QuantumBackend for CountingProbeBackend {
        fn kind(&self) -> BackendKind {
            self.kind
        }

        fn probe(&self) -> Result<BackendDescriptor, BackendError> {
            self.probe_calls.fetch_add(1, Ordering::SeqCst);
            self.probe_result.clone()
        }

        fn calculate_single_point(
            &self,
            _request: &SinglePointRequest,
            _cancel: &AtomicBool,
        ) -> Result<SinglePointOutput, BackendError> {
            Err(BackendError::Adapter(
                "the startup lifecycle counting backend does not calculate".to_owned(),
            ))
        }
    }

    #[derive(Clone)]
    struct RecordingProbeFactory {
        launches: Arc<std::sync::Mutex<Vec<(BackendKind, BackendDiscoveryOptions)>>>,
        backends: Arc<std::sync::Mutex<Vec<Arc<CountingProbeBackend>>>>,
        xtb_probe_result: Result<BackendDescriptor, BackendError>,
        mismatch_xtb_ready: bool,
    }

    impl RecordingProbeFactory {
        fn success() -> Self {
            Self {
                launches: Arc::new(std::sync::Mutex::new(Vec::new())),
                backends: Arc::new(std::sync::Mutex::new(Vec::new())),
                xtb_probe_result: Ok(fake_backend_descriptor_for_kind(BackendKind::Xtb)),
                mismatch_xtb_ready: false,
            }
        }

        fn xtb_failure(error: BackendError) -> Self {
            Self {
                xtb_probe_result: Err(error),
                ..Self::success()
            }
        }

        fn mismatched_xtb_ready() -> Self {
            Self {
                mismatch_xtb_ready: true,
                ..Self::success()
            }
        }

        fn launcher(&self) -> BackendProbeLauncher {
            let recorder = self.clone();
            let launch: Arc<StartupProbeLaunchFn> =
                Arc::new(move |kind, options| recorder.launch_backend(kind, options));
            BackendProbeLauncher { launch }
        }

        fn launch_backend(
            &self,
            requested_kind: BackendKind,
            options: BackendDiscoveryOptions,
        ) -> BackendProbeHandle {
            self.launches
                .lock()
                .expect("launch recorder mutex")
                .push((requested_kind, options));
            let backend_kind = if self.mismatch_xtb_ready && requested_kind == BackendKind::Xtb {
                BackendKind::Pyscf
            } else {
                requested_kind
            };
            let probe_result = if self.mismatch_xtb_ready && requested_kind == BackendKind::Xtb {
                Ok(fake_backend_descriptor_for_kind(BackendKind::Pyscf))
            } else {
                match backend_kind {
                    BackendKind::Xtb => self.xtb_probe_result.clone(),
                    BackendKind::Pyscf | BackendKind::Tblite => {
                        Ok(fake_backend_descriptor_for_kind(backend_kind))
                    }
                }
            };
            let backend = Arc::new(CountingProbeBackend::new(backend_kind, probe_result));
            self.backends
                .lock()
                .expect("backend recorder mutex")
                .push(Arc::clone(&backend));
            BackendProbeHandle::start_with_backend(backend)
        }

        fn launch_kinds(&self) -> Vec<BackendKind> {
            self.launches
                .lock()
                .expect("launch recorder mutex")
                .iter()
                .map(|(kind, _)| *kind)
                .collect()
        }

        fn launch_options(&self) -> Vec<(BackendKind, BackendDiscoveryOptions)> {
            self.launches.lock().expect("launch recorder mutex").clone()
        }

        fn launch_count(&self, kind: BackendKind) -> usize {
            self.launches
                .lock()
                .expect("launch recorder mutex")
                .iter()
                .filter(|(launched, _)| *launched == kind)
                .count()
        }

        fn probe_count(&self, kind: BackendKind) -> usize {
            self.backends
                .lock()
                .expect("backend recorder mutex")
                .iter()
                .filter(|backend| backend.kind == kind)
                .map(|backend| backend.probe_calls())
                .sum()
        }
    }

    fn startup_lifecycle_world(path: &Path, launcher: BackendProbeLauncher) -> World {
        let mut world = World::new();
        world.insert_resource(ShellUiState {
            preferences_path_text: path.to_string_lossy().into_owned(),
            ..Default::default()
        });
        world.insert_resource(PreferencesAutosaveState::default());
        world.insert_resource(BackendSelectionResource::default());
        world.insert_resource(launcher);
        world
    }

    fn run_startup_lifecycle_system(world: &mut World) {
        let mut schedule = Schedule::default();
        schedule.add_systems(initialize_startup_preferences_and_backend);
        schedule.run(world);
    }

    fn run_probe_lifecycle_frame(world: &mut World) {
        let mut schedule = Schedule::default();
        schedule.add_systems(poll_backend_probe);
        schedule.run(world);
    }

    fn run_probe_until_terminal(world: &mut World) {
        for _ in 0..2_000 {
            run_probe_lifecycle_frame(world);
            if !matches!(
                world.resource::<ActiveBackendResource>().state,
                ActiveBackendState::Probing { .. }
            ) {
                return;
            }
            thread::sleep(Duration::from_millis(1));
        }
        panic!("startup lifecycle test probe did not produce a terminal outcome");
    }

    fn simulate_clean_primary_window_close(world: &mut World) {
        world.init_resource::<Messages<WindowCloseRequested>>();
        let window = world.spawn((Window::default(), PrimaryWindow)).id();
        world
            .resource_mut::<Messages<WindowCloseRequested>>()
            .write(WindowCloseRequested { window });
        let mut schedule = Schedule::default();
        schedule.add_systems(handle_window_close_requests);
        schedule.run(world);
        assert!(world.get::<ClosingWindow>(window).is_some());
        schedule.run(world);
        assert!(world.get_entity(window).is_err());
    }

    fn write_xtb_preferences(path: &Path) {
        let mut preferences = AppPreferencesDto::new_defaults();
        preferences.quantum_backend = "xtb".to_owned();
        save_preferences_file(path, &preferences).expect("write xTB startup preference");
    }

    #[test]
    fn saved_xtb_preference_activates_xtb_exactly_once_on_next_startup() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("preferences.json");
        let recorder = RecordingProbeFactory::success();

        let mut first_world = startup_lifecycle_world(&path, recorder.launcher());
        run_startup_lifecycle_system(&mut first_world);
        assert_eq!(recorder.launch_kinds(), vec![BackendKind::Pyscf]);
        assert_eq!(
            first_world.resource::<ShellUiState>().pending_backend,
            BackendKind::Pyscf
        );
        assert_eq!(
            first_world.resource::<BackendSelectionResource>().active,
            BackendKind::Pyscf
        );
        assert_eq!(
            first_world
                .resource::<ActiveBackendResource>()
                .selected_kind,
            BackendKind::Pyscf
        );
        run_probe_until_terminal(&mut first_world);
        assert_eq!(recorder.probe_count(BackendKind::Pyscf), 1);
        assert!(matches!(
            first_world.resource::<ActiveBackendResource>().state,
            ActiveBackendState::Available { .. }
        ));

        first_world.resource_mut::<ShellUiState>().pending_backend = BackendKind::Xtb;
        {
            let shell = first_world.resource::<ShellUiState>();
            save_preferences_to_path(&path, shell).expect("save pending xTB preference");
        }
        let loaded = load_preferences_file(&path).expect("saved xTB preference loads");
        assert_eq!(loaded.quantum_backend, "xtb");
        assert_eq!(
            first_world.resource::<BackendSelectionResource>().active,
            BackendKind::Pyscf,
            "the first process must remain restart-fixed on PySCF after saving xTB"
        );
        assert_eq!(recorder.launch_count(BackendKind::Xtb), 0);
        simulate_clean_primary_window_close(&mut first_world);
        drop(first_world);

        let mut second_world = startup_lifecycle_world(&path, recorder.launcher());
        run_startup_lifecycle_system(&mut second_world);
        assert_eq!(
            recorder.launch_kinds(),
            vec![BackendKind::Pyscf, BackendKind::Xtb]
        );
        assert_eq!(
            second_world.resource::<ShellUiState>().pending_backend,
            BackendKind::Xtb
        );
        assert_eq!(
            second_world.resource::<BackendSelectionResource>().active,
            BackendKind::Xtb
        );
        assert_eq!(
            second_world
                .resource::<ActiveBackendResource>()
                .selected_kind,
            BackendKind::Xtb
        );

        run_probe_until_terminal(&mut second_world);
        assert_eq!(recorder.probe_count(BackendKind::Xtb), 1);
        let backend = second_world.resource::<ActiveBackendResource>();
        match &backend.state {
            ActiveBackendState::Available { descriptor, .. } => {
                assert_eq!(descriptor.kind(), BackendKind::Xtb);
            }
            ActiveBackendState::Probing { .. } | ActiveBackendState::Unavailable { .. } => {
                panic!("successful scripted xTB probe must activate xTB")
            }
        }
        let launches_after_terminal = recorder.launch_kinds();
        let xtb_probe_count_after_terminal = recorder.probe_count(BackendKind::Xtb);
        for _ in 0..8 {
            run_probe_lifecycle_frame(&mut second_world);
        }
        assert_eq!(recorder.launch_kinds(), launches_after_terminal);
        assert_eq!(
            recorder.probe_count(BackendKind::Xtb),
            xtb_probe_count_after_terminal,
            "repeated frames must not reprobe the startup-fixed backend"
        );
    }

    #[test]
    fn xtb_temperature_preference_is_passed_exactly_once_to_startup_discovery() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("preferences.json");
        let mut preferences = AppPreferencesDto::new_defaults();
        preferences.quantum_backend = "xtb".to_owned();
        preferences.xtb_electronic_temperature_override_kelvin = Some(1500.0);
        save_preferences_file(&path, &preferences).expect("write xTB numerical preference");
        let recorder = RecordingProbeFactory::success();

        let mut world = startup_lifecycle_world(&path, recorder.launcher());
        run_startup_lifecycle_system(&mut world);

        let launches = recorder.launch_options();
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].0, BackendKind::Xtb);
        assert_eq!(
            launches[0].1.xtb_electronic_temperature_override_kelvin,
            Some(1500.0)
        );
        assert_eq!(
            world
                .resource::<BackendSelectionResource>()
                .active_xtb_electronic_temperature_override_kelvin,
            Some(1500.0)
        );

        // A later pending edit is restart-required: neither the pinned startup
        // snapshot nor the already launched discovery options change.
        world
            .resource_mut::<ShellUiState>()
            .pending_xtb_electronic_temperature_override_kelvin = Some(900.0);
        assert_eq!(
            world
                .resource::<BackendSelectionResource>()
                .active_xtb_electronic_temperature_override_kelvin,
            Some(1500.0)
        );
        assert_eq!(recorder.launch_options().len(), 1);
        assert!(
            xtb_etemp_restart_warning(
                BackendKind::Xtb,
                BackendKind::Xtb,
                Some(1500.0),
                Some(900.0)
            )
            .is_some()
        );
    }

    #[test]
    fn xtb_temperature_override_is_dormant_for_non_xtb_startup_backend() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("preferences.json");
        let mut preferences = AppPreferencesDto::new_defaults();
        preferences.xtb_electronic_temperature_override_kelvin = Some(1500.0);
        save_preferences_file(&path, &preferences).expect("write dormant xTB numerical preference");
        let recorder = RecordingProbeFactory::success();

        let mut world = startup_lifecycle_world(&path, recorder.launcher());
        run_startup_lifecycle_system(&mut world);

        let launches = recorder.launch_options();
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].0, BackendKind::Pyscf);
        assert_eq!(
            launches[0].1.xtb_electronic_temperature_override_kelvin, None,
            "the xTB-specific override must not leak into another backend family's construction"
        );
        assert!(
            xtb_etemp_restart_warning(
                BackendKind::Pyscf,
                BackendKind::Xtb,
                Some(1500.0),
                Some(900.0)
            )
            .is_none()
        );
    }

    #[test]
    fn failed_xtb_probe_after_restart_never_launches_or_probes_pyscf() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("preferences.json");
        write_xtb_preferences(&path);
        let recorder = RecordingProbeFactory::xtb_failure(BackendError::Unavailable(
            "scripted xtb probe failure".to_owned(),
        ));

        let mut world = startup_lifecycle_world(&path, recorder.launcher());
        run_startup_lifecycle_system(&mut world);
        assert_eq!(recorder.launch_kinds(), vec![BackendKind::Xtb]);
        run_probe_until_terminal(&mut world);

        let backend = world.resource::<ActiveBackendResource>();
        assert_eq!(backend.selected_kind, BackendKind::Xtb);
        assert!(backend.runtime().is_none());
        assert!(backend.reanalysis_runtime().is_none());
        assert!(
            backend
                .unavailable_error()
                .is_some_and(|error| error.contains("scripted xtb probe failure"))
        );
        assert!(
            world
                .resource::<ShellUiState>()
                .control_notice
                .as_deref()
                .is_some_and(|notice| notice.contains("No fallback to the other quantum backend"))
        );
        assert_eq!(recorder.probe_count(BackendKind::Xtb), 1);
        assert_eq!(recorder.launch_count(BackendKind::Pyscf), 0);
        assert_eq!(recorder.probe_count(BackendKind::Pyscf), 0);

        for _ in 0..8 {
            run_probe_lifecycle_frame(&mut world);
        }
        assert_eq!(recorder.launch_kinds(), vec![BackendKind::Xtb]);
        assert_eq!(recorder.probe_count(BackendKind::Xtb), 1);
        assert_eq!(recorder.probe_count(BackendKind::Pyscf), 0);
        assert!(matches!(
            world.resource::<ActiveBackendResource>().state,
            ActiveBackendState::Unavailable { .. }
        ));
    }

    #[test]
    fn mismatched_startup_probe_runtime_is_unavailable_and_not_used() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("preferences.json");
        write_xtb_preferences(&path);
        let recorder = RecordingProbeFactory::mismatched_xtb_ready();

        let mut world = startup_lifecycle_world(&path, recorder.launcher());
        run_startup_lifecycle_system(&mut world);
        assert_eq!(recorder.launch_kinds(), vec![BackendKind::Xtb]);
        run_probe_until_terminal(&mut world);

        let backend = world.resource::<ActiveBackendResource>();
        assert_eq!(backend.selected_kind, BackendKind::Xtb);
        assert!(backend.runtime().is_none());
        assert!(backend.reanalysis_runtime().is_none());
        assert!(backend.unavailable_error().is_some_and(|error| {
            error.contains("internal backend probe mismatch")
                && error.contains("produced a PySCF runtime")
                && error.contains("no fallback was attempted")
        }));
        assert_eq!(recorder.probe_count(BackendKind::Pyscf), 1);
        assert_eq!(recorder.probe_count(BackendKind::Xtb), 0);
        for _ in 0..8 {
            run_probe_lifecycle_frame(&mut world);
        }
        assert_eq!(recorder.launch_kinds(), vec![BackendKind::Xtb]);
        assert!(matches!(
            world.resource::<ActiveBackendResource>().state,
            ActiveBackendState::Unavailable { .. }
        ));
    }

    fn probing_test_resource(backend: FakeProbeBackend) -> ActiveBackendResource {
        ActiveBackendResource {
            selected_kind: BackendKind::Pyscf,
            state: ActiveBackendState::Probing {
                handle: BackendProbeHandle::start_with_backend(
                    Arc::new(backend) as Arc<dyn QuantumBackend>
                ),
            },
            ready_computation: None,
            committed_quantum_output: None,
            pending_langevin_rng: None,
            pending_manual_bond_reanalysis: None,
        }
    }

    fn wait_for_probe_transition(backend: &mut ActiveBackendResource, shell: &mut ShellUiState) {
        for _ in 0..2_000 {
            if finish_backend_probe_if_ready(backend, shell) {
                return;
            }
            thread::sleep(Duration::from_millis(1));
        }
        panic!("asynchronous test probe did not produce a terminal outcome");
    }

    #[test]
    fn successful_async_probe_transitions_to_available_with_exact_provenance() {
        let mut backend = probing_test_resource(FakeProbeBackend::success());
        let mut shell = ShellUiState::default();

        assert!(backend.probe_in_progress());
        assert!(
            backend_status_lines(&backend)
                .join("\n")
                .contains("startup probe in progress")
        );

        wait_for_probe_transition(&mut backend, &mut shell);

        assert!(!backend.probe_in_progress());
        assert_eq!(backend.descriptor(), Some(&fake_backend_descriptor()));
        assert!(
            shell
                .control_notice
                .as_deref()
                .is_some_and(|notice| notice.contains("startup probe succeeded"))
        );
        assert!(
            backend_status_lines(&backend)
                .join("\n")
                .contains("startup probe succeeded")
        );
    }

    #[test]
    fn failed_async_probe_preserves_exact_error_without_fallback() {
        let mut backend = probing_test_resource(FakeProbeBackend::failure(
            BackendError::Unavailable("exact scripted probe failure".to_owned()),
        ));
        let mut shell = ShellUiState::default();

        wait_for_probe_transition(&mut backend, &mut shell);

        assert!(!backend.probe_in_progress());
        assert!(backend.descriptor().is_none());
        assert!(
            backend
                .unavailable_error()
                .is_some_and(|error| error.contains("exact scripted probe failure"))
        );
        assert!(
            shell
                .control_notice
                .as_deref()
                .is_some_and(|notice| notice.contains("No fallback to the other quantum backend"))
        );
        let text = backend_status_lines(&backend).join("\n");
        assert!(text.contains("UNAVAILABLE"));
        assert!(text.contains("exact scripted probe failure"));
    }

    fn quantum_bonded_session_with_separation(separation_angstrom: f64) -> SessionState {
        let mut session = distance_test_session();
        add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        add_test_hydrogen(
            &mut session,
            Position::new(separation_angstrom, 0.0, 0.0).expect("finite test position"),
        );
        session.set_bond_analysis_mode(BondAnalysisMode::Quantum);
        let request = hydrogen_request_for_scene(&session);
        let output = provenanced_two_atom_output(Some(vec![vec![0.0, 1.0], vec![1.0, 0.0]]));
        let input = quantum_connectivity_input_from_single_point(
            BackendKind::Pyscf,
            &request,
            &output,
            &session.bond_analysis_thresholds(),
        )
        .expect("provenanced symmetric test matrix should convert");
        let generation = CalculationGeneration(session.calculation_generation());
        session
            .update_quantum_connectivity(
                input.observations().to_vec(),
                generation,
                input.provenance().clone(),
            )
            .expect("test observations should update the session cache");
        session
    }

    #[test]
    fn undo_redo_control_enabled_requires_history_and_exactly_zero_time() {
        assert!(undo_redo_control_enabled(true, 0.0));
        assert!(!undo_redo_control_enabled(false, 0.0));
        assert!(
            !undo_redo_control_enabled(true, 1.0e-9),
            "even a very small committed step disables the control"
        );
        assert!(!undo_redo_control_enabled(true, 12.5));
        assert!(!undo_redo_control_enabled(false, 12.5));
    }

    #[test]
    fn undo_redo_disabled_explanation_distinguishes_no_history_from_nonzero_time() {
        let no_history_undo = undo_redo_disabled_explanation(false, 0.0, false);
        assert!(no_history_undo.contains("no authoritative edit to undo"));
        let no_history_redo = undo_redo_disabled_explanation(false, 0.0, true);
        assert!(no_history_redo.contains("no undone authoritative edit to redo"));
        assert!(
            undo_redo_disabled_explanation(false, 3.0, false)
                .contains("no authoritative edit to undo"),
            "no-history wording takes precedence because the session reports the empty-history error before its time gate"
        );

        let timed_undo = undo_redo_disabled_explanation(true, 2.5, false);
        assert!(timed_undo.contains("Undo is unavailable"));
        assert!(timed_undo.contains("2.5 fs"));
        assert!(timed_undo.contains("never rewinds the monotonic simulation clock"));
        assert!(timed_undo.contains("history is retained, not discarded"));
        let timed_redo = undo_redo_disabled_explanation(true, 2.5, true);
        assert!(timed_redo.contains("Redo is unavailable"));
    }

    fn commit_single_zero_atom_step(session: &mut SessionState) {
        session.controller_mut().pause();
        session
            .controller_mut()
            .request_single_step()
            .expect("single-step request should be accepted");
        for _ in 0..8 {
            match advance_zero_atom_bookkeeping_once(session)
                .expect("zero-atom bookkeeping should be exact")
            {
                ZeroAtomBookkeepingProgress::Committed(_) => return,
                ZeroAtomBookkeepingProgress::NoWork => {
                    panic!("bookkeeping reported no work before the commit")
                }
                _ => {}
            }
        }
        panic!("zero-atom bookkeeping did not commit within eight advances");
    }

    #[test]
    fn undo_control_mirrors_session_gate_once_committed_time_is_nonzero() {
        let mut session = distance_test_session();
        add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        assert!(session.scene().can_undo());
        assert_eq!(session.controller().simulation_time().as_f64(), 0.0);
        assert!(undo_redo_control_enabled(
            session.scene().can_undo(),
            session.controller().simulation_time().as_f64()
        ));

        session.undo().expect("zero-time undo succeeds");
        session.redo().expect("zero-time redo succeeds");

        // Delete the atom so the zero-atom bookkeeping path can advance the
        // committed clock while structural undo history is retained.
        let atom = session.scene().atoms().next().expect("one test atom").id();
        session
            .apply_command(DomainCommand::delete_atom(
                atom,
                MultiplicitySelection::AutomaticLowestValid,
            ))
            .expect("test deletion should be valid");
        assert_eq!(session.scene().atoms().count(), 0);
        assert!(session.scene().can_undo());

        commit_single_zero_atom_step(&mut session);
        let time = session.controller().simulation_time().as_f64();
        assert!(time > 0.0);
        assert!(
            session.scene().can_undo(),
            "structural history is retained rather than discarded at nonzero time"
        );
        assert!(!undo_redo_control_enabled(session.scene().can_undo(), time));
        let error = session
            .undo()
            .expect_err("undo must fail explicitly at nonzero committed time");
        assert!(matches!(
            error,
            crate::session::SessionUndoRedoError::UnavailableAtNonzeroSimulationTime { .. }
        ));
    }

    #[test]
    fn redo_control_mirrors_session_gate_once_committed_time_is_nonzero() {
        let mut session = distance_test_session();
        add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        session.undo().expect("zero-time undo succeeds");
        assert!(session.scene().can_redo());
        assert_eq!(session.scene().atoms().count(), 0);

        commit_single_zero_atom_step(&mut session);
        let time = session.controller().simulation_time().as_f64();
        assert!(time > 0.0);
        assert!(
            session.scene().can_redo(),
            "redo history is retained rather than discarded at nonzero time"
        );
        assert!(!undo_redo_control_enabled(session.scene().can_redo(), time));
        let error = session
            .redo()
            .expect_err("redo must fail explicitly at nonzero committed time");
        assert!(matches!(
            error,
            crate::session::SessionUndoRedoError::UnavailableAtNonzeroSimulationTime { .. }
        ));
    }

    #[test]
    fn connectivity_is_current_rejects_never_analyzed_and_structurally_stale_caches() {
        let mut session = quantum_bonded_session_with_separation(2.0);
        assert!(connectivity_is_current(&session));

        add_test_hydrogen(
            &mut session,
            Position::new(9.0, 9.0, 9.0).expect("finite test position"),
        );
        assert!(
            !connectivity_is_current(&session),
            "a structural edit must stale the cache even when mode and generation aspects are unaffected"
        );

        let never_analyzed = distance_test_session();
        assert!(!connectivity_is_current(&never_analyzed));
    }

    #[test]
    fn graph_snapshot_converts_ids_and_gates_bonds_on_shell_currentness() {
        let mut session = quantum_bonded_session_with_separation(2.0);
        assert!(connectivity_is_current(&session));

        let graph = graph_snapshot_from_session(&session);
        assert_eq!(graph.atom_count(), 2);
        for atom in session.scene().atoms() {
            assert!(
                graph.contains_atom(interaction_atom_id(atom.id())),
                "the interaction graph must contain the converted stable atom ID"
            );
        }
        assert_eq!(graph.bond_count(), 1);
        let domain_bond = session
            .scene()
            .derived_connectivity()
            .bonds()
            .next()
            .expect("one derived test bond");
        let (graph_bond, endpoints) = graph.bonds().next().expect("one graph bond");
        assert_eq!(graph_bond, interaction_bond_id(domain_bond.id()));
        assert_eq!(graph_bond.raw(), domain_bond.id().get());
        let expected_endpoints = crate::interaction::BondEndpoints::new(
            interaction_atom_id(domain_bond.endpoints().first()),
            interaction_atom_id(domain_bond.endpoints().second()),
        );
        assert_eq!(endpoints, expected_endpoints);

        add_test_hydrogen(
            &mut session,
            Position::new(9.0, 9.0, 9.0).expect("finite test position"),
        );
        assert!(!connectivity_is_current(&session));
        let stale_graph = graph_snapshot_from_session(&session);
        assert_eq!(
            stale_graph.atom_count(),
            3,
            "atoms are always included regardless of connectivity freshness"
        );
        assert_eq!(
            stale_graph.bond_count(),
            0,
            "stale connectivity must not enter the selection graph"
        );
    }

    #[test]
    fn pick_hit_resolves_atom_through_adopted_scene_shapes() {
        // No connectivity update: atoms remain pickable while no bond targets exist.
        let session = two_hydrogen_session();
        let first = session
            .scene()
            .atoms()
            .next()
            .expect("first test atom")
            .id();
        let ray = InteractionRay::new(Vec3::new(0.0, 5.0, 0.0), Vec3::new(0.0, -1.0, 0.0))
            .expect("test ray is valid");

        let hit = pick_hit(&session, ray, true).expect("the atom under the ray is hit");
        assert_eq!(hit.target, HitTarget::Atom(interaction_atom_id(first)));
    }

    #[test]
    fn pick_hit_resolves_visible_and_hidden_bond_targets() {
        // The atoms are four angstrom apart so their display spheres cannot
        // interfere with a ray through the bond midpoint; the quantum-evidence
        // bond exists independently of that geometry.
        let session = quantum_bonded_session_with_separation(4.0);
        assert!(connectivity_is_current(&session));
        let domain_bond = session
            .scene()
            .derived_connectivity()
            .bonds()
            .next()
            .expect("one derived test bond");
        let ray = InteractionRay::new(Vec3::new(2.0, 5.0, 0.0), Vec3::new(0.0, -1.0, 0.0))
            .expect("test ray is valid");

        let visible_hit = pick_hit(&session, ray, true).expect("the visible bond cylinder is hit");
        assert_eq!(
            visible_hit.target,
            HitTarget::Bond(interaction_bond_id(domain_bond.id()))
        );

        let hidden_hit = pick_hit(&session, ray, false)
            .expect("the hidden bond capsule remains pickable as fallback geometry");
        assert_eq!(
            hidden_hit.target,
            HitTarget::Bond(interaction_bond_id(domain_bond.id()))
        );
    }

    #[test]
    fn pick_hit_omits_bonds_once_thresholds_are_superseded() {
        // The presentation connectivity policy does not model the shell's
        // hysteresis-threshold aspect: after a threshold-only change the cache
        // is still structurally current with a matching mode and generation,
        // so `scene_pick_shapes` alone would keep the bond targets. The shell
        // integration must clear them through its stricter predicate.
        let mut session = quantum_bonded_session_with_separation(4.0);
        assert!(connectivity_is_current(&session));
        let ray = InteractionRay::new(Vec3::new(2.0, 5.0, 0.0), Vec3::new(0.0, -1.0, 0.0))
            .expect("test ray is valid");
        assert!(pick_hit(&session, ray, true).is_some());

        let changed_thresholds = crate::domain::BondAnalysisThresholds::new(
            BondOrder::new(0.30).expect("valid quantum formation threshold"),
            BondOrder::new(0.25).expect("valid quantum removal threshold"),
            UnitlessRatio::new(1.10).expect("valid distance formation threshold"),
            UnitlessRatio::new(1.30).expect("valid distance removal threshold"),
        )
        .expect("threshold ordering should be valid");
        assert!(session.set_bond_analysis_thresholds(changed_thresholds));
        assert!(!connectivity_is_current(&session));
        assert!(
            matches!(
                session.scene().connectivity_status(),
                ConnectivityStatus::Current { .. }
            ),
            "the cache itself remains structurally current after a threshold-only change"
        );

        assert_eq!(
            pick_hit(&session, ray, true),
            None,
            "superseded-threshold connectivity must not remain pickable"
        );
        assert_eq!(pick_hit(&session, ray, false), None);
    }

    #[test]
    fn pick_hit_per_object_fallback_keeps_representable_atoms_pickable() {
        // One atom sits at a position that is finite in the authoritative f64
        // domain representation but overflows finite f32 world geometry.
        // Wholesale pick-shape construction must therefore fail, and the
        // per-object fallback has to skip exactly that object (with a logged
        // diagnostic) while keeping every representable object pickable
        // instead of failing the whole pick.
        let mut session = distance_test_session();
        add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        add_test_hydrogen(
            &mut session,
            Position::new(3.5e38, 0.0, 0.0)
                .expect("finite in f64 even though it overflows f32 world geometry"),
        );
        let origin_atom = session
            .scene()
            .atoms()
            .find(|atom| atom.position().x().value() == 0.0)
            .expect("the origin test atom exists")
            .id();
        let overflow_atom = session
            .scene()
            .atoms()
            .find(|atom| atom.position().x().value() != 0.0)
            .expect("the overflow test atom exists");
        assert!(
            atom_world_position(overflow_atom.position()).is_err(),
            "the overflow test atom must actually be unrepresentable, or this test does not exercise the fallback"
        );
        assert!(
            scene_pick_shapes(
                session.scene(),
                ViewportVisualSettings::default(),
                session.bond_analysis_mode(),
                CalculationGeneration(session.calculation_generation()),
            )
            .is_err(),
            "wholesale pick-shape construction must fail for the poisoned scene"
        );

        let ray = InteractionRay::new(Vec3::new(0.0, 5.0, 0.0), Vec3::new(0.0, -1.0, 0.0))
            .expect("test ray is valid");
        let hit = pick_hit(&session, ray, true)
            .expect("the representable atom remains pickable through the per-object fallback");
        assert_eq!(
            hit.target,
            HitTarget::Atom(interaction_atom_id(origin_atom))
        );
    }

    #[test]
    fn reset_transient_input_on_loss_cancels_tracked_left_click() {
        let mut interaction = ViewportInteraction::new();
        let mut tracker = ViewportLeftClickTracker::default();
        let mut machine = PlacementStateMachine::new();
        let mut ghost = PlacementGhostResource::default();
        let mut shell = ShellUiState::default();
        let mut context_menu = ContextMenuState::default();
        let mut session = distance_test_session();

        tracker.begin(Vec2::new(10.0, 10.0), InputGate::INSIDE_VIEWPORT, false);
        assert!(tracker.is_tracking());

        reset_transient_input_on_loss(
            &mut interaction,
            &mut tracker,
            &mut machine,
            &mut ghost,
            &mut shell,
            &mut context_menu,
            &mut session,
            "test input loss",
            false,
            false,
        );

        assert!(!tracker.is_tracking());
        assert!(
            !tracker.finish(Vec2::new(10.0, 10.0), InputGate::INSIDE_VIEWPORT, false),
            "a cancelled press must never complete as a selection click"
        );
    }

    #[test]
    fn context_menu_target_from_focus_preserves_object_identity() {
        let atom = InteractionAtomId::new(7);
        let bond = crate::interaction::BondId::new(3);
        assert_eq!(
            context_menu_target_from_focus(&Focus::Atom(atom)),
            Some(ShellContextMenuTarget::Atom(atom))
        );
        assert_eq!(
            context_menu_target_from_focus(&Focus::Bond(bond)),
            Some(ShellContextMenuTarget::Bond(bond))
        );
        assert_eq!(context_menu_target_from_focus(&Focus::Empty), None);
    }

    #[test]
    fn refresh_context_menu_target_does_not_consult_current_focus() {
        let mut session = distance_test_session();
        let atom_id = add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        let interaction_atom = interaction_atom_id(atom_id);
        let target = ShellContextMenuTarget::Atom(interaction_atom);
        let mut focus_model = FocusModel::default();
        focus_model.clear();

        assert_eq!(
            refresh_context_menu_target(&session, &target),
            Some(target.clone()),
            "an atom menu target remains valid independently of current focus"
        );
    }

    #[test]
    fn refresh_context_menu_target_invalidates_missing_atom_and_stale_bond() {
        let mut session = distance_test_session();
        let atom_id = add_test_hydrogen(
            &mut session,
            Position::new(0.0, 0.0, 0.0).expect("finite test position"),
        );
        let atom_target = ShellContextMenuTarget::Atom(interaction_atom_id(atom_id));
        session
            .apply_command(DomainCommand::delete_atom(
                atom_id,
                MultiplicitySelection::AutomaticLowestValid,
            ))
            .expect("test atom deletion should succeed");
        assert_eq!(refresh_context_menu_target(&session, &atom_target), None);

        let mut bonded = quantum_bonded_session_with_separation(0.74);
        let bond_id = bonded
            .scene()
            .derived_connectivity()
            .bonds()
            .next()
            .expect("quantum test session has one derived bond")
            .id();
        let bond_target = ShellContextMenuTarget::Bond(interaction_bond_id(bond_id));
        assert!(refresh_context_menu_target(&bonded, &bond_target).is_some());
        bonded.set_bond_analysis_mode(BondAnalysisMode::DistanceFallback);
        assert_eq!(
            refresh_context_menu_target(&bonded, &bond_target),
            None,
            "a mode-stale derived bond must invalidate the object target rather than being reused"
        );
    }

    #[test]
    fn refresh_molecule_context_menu_target_follows_anchor_component() {
        let session = quantum_bonded_session_with_separation(0.74);
        let mut atoms = session.scene().atoms().map(|atom| atom.id());
        let anchor = interaction_atom_id(atoms.next().expect("first test atom"));
        let stale_members = std::collections::BTreeSet::new();
        let target = ShellContextMenuTarget::Molecule {
            anchor,
            members: stale_members,
        };

        let refreshed = refresh_context_menu_target(&session, &target)
            .expect("molecule target anchored at an existing component should refresh");
        match refreshed {
            ShellContextMenuTarget::Molecule { members, .. } => {
                assert_eq!(members.len(), 2);
                assert!(members.contains(&anchor));
            }
            other => panic!("unexpected refreshed target: {other:?}"),
        }
    }

    #[test]
    fn cursor_loss_preserves_only_keyboard_opened_context_menu() {
        for (opened_by_keyboard, preserve_on_cursor_loss, expected_open) in [
            (true, true, true),
            (false, true, false),
            (true, false, false),
        ] {
            let mut interaction = ViewportInteraction::new();
            let mut tracker = ViewportLeftClickTracker::default();
            let mut machine = PlacementStateMachine::new();
            let mut ghost = PlacementGhostResource::default();
            let mut shell = ShellUiState::default();
            let mut context_menu = ContextMenuState {
                requested_position_physical: Some(Vec2::new(40.0, 30.0)),
                target: Some(ShellContextMenuTarget::EmptySpace),
                opened_by_keyboard,
                keyboard_focus_pending: opened_by_keyboard,
                invocation_hit: None,
                pre_invocation_focus: None,
            };
            let mut session = distance_test_session();

            reset_transient_input_on_loss(
                &mut interaction,
                &mut tracker,
                &mut machine,
                &mut ghost,
                &mut shell,
                &mut context_menu,
                &mut session,
                "test cursor loss",
                preserve_on_cursor_loss,
                false,
            );

            assert_eq!(
                context_menu.requested_position_physical.is_some(),
                expected_open,
                "opened_by_keyboard={opened_by_keyboard}, preserve_on_cursor_loss={preserve_on_cursor_loss}"
            );
            assert_eq!(
                context_menu.opened_by_keyboard, expected_open,
                "the keyboard-menu provenance must survive only together with the menu itself"
            );
            assert_eq!(
                context_menu.keyboard_focus_pending, expected_open,
                "the pending initial-focus state must survive only together with the keyboard-opened menu"
            );
        }
    }

    #[test]
    fn adopted_left_click_tracker_rejects_mid_drag_excursion_even_when_release_is_close() {
        // The adopted presentation tracker deliberately tightens the old
        // release-endpoint-only displacement check into a whole-drag maximum.
        // Pin that adopted click-hygiene semantic at the integration point.
        let press = Vec2::new(100.0, 100.0);
        let mut tracker = ViewportLeftClickTracker::default();
        tracker.begin(press, InputGate::INSIDE_VIEWPORT, false);
        tracker.track(press + Vec2::new(20.0, 0.0), false);
        tracker.track(press + Vec2::new(1.0, 0.0), false);
        assert!(
            !tracker.finish(
                press + Vec2::new(1.0, 0.0),
                InputGate::INSIDE_VIEWPORT,
                false
            ),
            "a drag that left the tolerance mid-gesture is not a click even if the release returns close"
        );

        tracker.begin(press, InputGate::INSIDE_VIEWPORT, false);
        tracker.track(press + Vec2::new(3.0, 0.0), false);
        assert!(
            tracker.finish(
                press + Vec2::new(2.0, 0.0),
                InputGate::INSIDE_VIEWPORT,
                false
            ),
            "a drag that stays within the shared five-pixel tolerance remains a click"
        );
    }

    #[test]
    fn element_matches_shell_search_combines_presentation_matching_with_atomic_number() {
        let gold = element_by_number(79).expect("gold is in the reference table");
        assert!(element_matches_shell_search(gold, "gold"));
        assert!(element_matches_shell_search(gold, "GOLD"));
        assert!(element_matches_shell_search(gold, "gol"));
        assert!(element_matches_shell_search(gold, "au"));
        assert!(element_matches_shell_search(gold, "  Au  "));
        assert!(
            element_matches_shell_search(gold, "79"),
            "the shell keeps its exact atomic-number equality extension"
        );
        assert!(
            !element_matches_shell_search(gold, "7"),
            "atomic-number matching is exact equality, not a substring or prefix"
        );
        assert!(!element_matches_shell_search(gold, ""));
        assert!(!element_matches_shell_search(gold, "   "));
        assert!(!element_matches_shell_search(gold, "platinum"));

        let nitrogen = element_by_number(7).expect("nitrogen is in the reference table");
        assert!(element_matches_shell_search(nitrogen, "7"));
    }

    #[test]
    fn orbit_center_indicator_layout_scales_with_zoom_and_clamps() {
        let center = Vec3::new(2.0, -1.0, 4.0);
        let layout = orbit_center_indicator_layout(center, 12.0);

        assert_eq!(layout.center, center);
        assert!((layout.axis_length_world - 3.0).abs() < 1.0e-6);
        assert!(
            (layout.center_marker_radius_world - 3.0 * ORBIT_CENTER_MARKER_RADIUS_PER_AXIS_LENGTH)
                .abs()
                < 1.0e-6
        );
        assert!(
            (layout.label_height_world - 3.0 * ORBIT_CENTER_LABEL_HEIGHT_PER_AXIS_LENGTH).abs()
                < 1.0e-6
        );

        assert_eq!(
            orbit_center_indicator_layout(center, 0.0).axis_length_world,
            ORBIT_CENTER_AXIS_MIN_LENGTH_WORLD
        );
        assert_eq!(
            orbit_center_indicator_layout(center, 10_000.0).axis_length_world,
            ORBIT_CENTER_AXIS_MAX_LENGTH_WORLD
        );
    }

    #[test]
    fn orbit_center_label_segments_lie_in_the_camera_facing_plane() {
        let rotation = Quat::from_rotation_y(core::f32::consts::FRAC_PI_2);
        let (camera_right, camera_up) = camera_plane_basis(rotation);
        let plane_normal = camera_right.cross(camera_up);
        let label_center = Vec3::new(3.0, 2.0, -4.0);
        let label_height = 0.4;

        for axis in OrbitCenterAxis::ALL {
            let segments = orbit_axis_label_segments(
                axis,
                label_center,
                camera_right,
                camera_up,
                label_height,
            );
            assert_eq!(
                segments.len(),
                axis.label_strokes().len(),
                "every vector stroke for {axis:?} must be emitted"
            );
            for (start, end) in segments {
                for point in [start, end] {
                    assert!(point.is_finite());
                    assert!(
                        (point - label_center).dot(plane_normal).abs() < 1.0e-5,
                        "label point {point:?} for {axis:?} left the camera-facing plane"
                    );
                }
                assert!(
                    end.distance(start) > 0.0,
                    "label strokes for {axis:?} must have nonzero world-space length"
                );
            }
        }
    }

    #[test]
    fn orbit_center_label_anchor_offsets_outward_and_up_from_each_positive_axis_tip() {
        let axis_end = Vec3::new(1.0, 2.0, 3.0);
        let camera_up = Vec3::Y;
        let label_height = 0.4;

        for axis in OrbitCenterAxis::ALL {
            let anchor = orbit_axis_label_anchor(axis, axis_end, camera_up, label_height);
            let offset = anchor - axis_end;
            assert!(
                offset.dot(axis.direction()) > 0.0,
                "{axis:?} label must move outward beyond the positive axis tip"
            );
            assert!(
                offset.dot(camera_up) > 0.0,
                "{axis:?} label must remain visibly above its arrow tip"
            );
        }
    }

    #[test]
    fn orbit_center_gizmo_system_runs_without_domain_session_and_spawns_no_entities() {
        use bevy::gizmos::config::{GizmoConfig, GizmoConfigStore};
        use bevy::gizmos::gizmos::GizmoStorage;

        let mut world = World::new();
        let mut configs = GizmoConfigStore::default();
        configs.insert(GizmoConfig::default(), OrbitCenterGizmoGroup);
        world.insert_resource(configs);
        world.init_resource::<GizmoStorage<OrbitCenterGizmoGroup, ()>>();
        world.insert_resource(CameraRigResource(CameraRig::default()));
        world.insert_resource(CameraPanIndicator { active: true });
        // Deliberately no SessionResource, ChemicalScene, undo history, or persistence state:
        // the helper must remain a pure presentation effect rather than authoritative data.
        let camera_entity = world.spawn((MainCamera, Transform::default())).id();

        let mut schedule = Schedule::default();
        schedule.add_systems(draw_orbit_center_indicator_gizmos);
        schedule.run(&mut world);

        let mut entities = world.query::<Entity>();
        let all_entities = entities.iter(&world).collect::<Vec<_>>();
        assert_eq!(
            all_entities,
            vec![camera_entity],
            "immediate-mode gizmos must not become scene/domain entities"
        );
    }
}
