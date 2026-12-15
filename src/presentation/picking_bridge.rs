//! Analytic Bevy ray/picking bridge with stable atom and bond IDs.
//!
//! Picking in this module is analytical and renderer-independent: atom spheres
//! and bond cylinders/capsules are intersected through
//! [`crate::presentation::geometry`], then ordered exclusively by
//! [`crate::interaction::picking`].  Bevy mesh picking is not used as an object
//! authority.  This means tessellation, mesh picking acceleration structures and
//! renderer visibility implementations cannot change the semantic pick result.
//!
//! The analytic tests do not perform depth-buffer occlusion.  Visible objects
//! are ordered by nearest ray distance according to the shared interaction
//! policy; hidden-bond targets participate only as that policy's fallback tier.

use crate::i18n::{tr, tr_args};
use bevy::camera::ViewportConversionError;
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use bevy_egui::input::EguiWantsInput;

use crate::domain::{BondAnalysisMode, CalculationGeneration, ChemicalScene};
use crate::interaction::ids::{AtomId as InteractionAtomId, BondId as InteractionBondId};
use crate::interaction::{
    InputPhase, PickHit, Ray, RayError, ResolvedHit, contains_ui_hit, ordered_pickable_hits,
    resolve_pick,
};
use crate::presentation::geometry::{
    AtomDisplayRadiusSource, BondHitVisibility, GeometryError, atom_world_position,
    ray_atom_sphere_hit, ray_capsule_bond_hit, ray_cylinder_bond_hit,
};
use crate::presentation::viewport_input::{
    ViewportContextMenuRequest, ViewportLeftClick, ViewportPointer, ViewportRect,
    egui_pointer_capture, input_gate_for_pointer,
};
use crate::presentation::viewport_state::{
    PresentationSession, ViewportCamera, ViewportState, ViewportVisualSettings,
    interaction_atom_id, interaction_bond_id, scene_interaction_graph,
};

/// Atom geometry used for analytic picking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtomPickShape {
    /// Stable interaction atom ID.
    pub atom: InteractionAtomId,
    /// World-space center.
    pub center: Vec3,
    /// Display-sphere radius in world units.
    pub radius_world: f32,
    /// Whether radius data came from sourced covalent radii or the explicit
    /// presentation fallback.  This is diagnostic metadata, not scientific data.
    pub radius_source: AtomDisplayRadiusSource,
}

/// Bond geometry used for analytic picking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondPickShape {
    /// Stable interaction bond ID.
    pub bond: InteractionBondId,
    /// First canonical endpoint in world coordinates.
    pub first: Vec3,
    /// Second canonical endpoint in world coordinates.
    pub second: Vec3,
    /// Radius used for the active hit representation.
    pub hit_radius_world: f32,
    /// Whether this target represents visible geometry or hidden-bond fallback geometry.
    pub visibility: BondHitVisibility,
    /// Approximate analysis mode that produced this derived bond.
    pub mode: BondAnalysisMode,
}

/// Complete analytic picking geometry for one scene snapshot.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ScenePickShapes {
    /// Visible atom spheres.
    pub atoms: Vec<AtomPickShape>,
    /// Visible or hidden derived-bond targets.
    pub bonds: Vec<BondPickShape>,
}

impl ScenePickShapes {
    /// Generates all analytic hits along `ray` in deterministic target order.
    ///
    /// Ordering/eligibility policy is not applied here; pass the result to
    /// [`resolve_pick`] or [`ordered_pickable_hits`].
    pub fn hits(&self, ray: Ray) -> Result<Vec<PickHit>, GeometryError> {
        let mut hits = Vec::new();
        for atom in &self.atoms {
            if let Some(hit) = ray_atom_sphere_hit(ray, atom.atom, atom.center, atom.radius_world)?
            {
                hits.push(hit);
            }
        }
        for bond in &self.bonds {
            let hit = match bond.visibility {
                BondHitVisibility::Visible => ray_cylinder_bond_hit(
                    ray,
                    bond.bond,
                    bond.first,
                    bond.second,
                    bond.hit_radius_world,
                    bond.visibility,
                )?,
                BondHitVisibility::HiddenBond => ray_capsule_bond_hit(
                    ray,
                    bond.bond,
                    bond.first,
                    bond.second,
                    bond.hit_radius_world,
                    bond.visibility,
                )?,
            };
            if let Some(hit) = hit {
                hits.push(hit);
            }
        }
        Ok(hits)
    }
}

/// Errors while constructing analytic pick geometry from authoritative scene data.
#[derive(Debug, Clone)]
pub enum PickGeometryError {
    /// Shared geometry validation/conversion failed.
    Geometry(GeometryError),
    /// A derived bond referenced an endpoint absent from the scene.
    MissingEndpoint {
        /// Bond containing the endpoint reference.
        bond: InteractionBondId,
        /// Missing atom endpoint.
        endpoint: InteractionAtomId,
    },
    /// A presentation radius setting cannot define hit geometry.
    InvalidBondRadius {
        /// Which radius was invalid.
        field: &'static str,
        /// Invalid value.
        value: f32,
    },
}

impl core::fmt::Display for PickGeometryError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            // Transparent wrapper: display delegates to the inner error exactly.
            Self::Geometry(error) => core::fmt::Display::fmt(error, formatter),
            Self::MissingEndpoint { bond, endpoint } => write!(
                formatter,
                "{}",
                tr_args(
                    "pick-geometry-missing-endpoint",
                    &crate::i18n_args!(
                        "bond" => bond.to_string(),
                        "endpoint" => endpoint.to_string(),
                    ),
                )
            ),
            Self::InvalidBondRadius { field, value } => write!(
                formatter,
                "{}",
                tr_args(
                    "pick-geometry-invalid-bond-radius",
                    &crate::i18n_args!(
                        "field" => *field,
                        "value" => value.to_string(),
                    ),
                )
            ),
        }
    }
}

impl std::error::Error for PickGeometryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            // Transparent wrapper: the source chain forwards the inner error's source.
            Self::Geometry(error) => std::error::Error::source(error),
            Self::MissingEndpoint { .. } | Self::InvalidBondRadius { .. } => None,
        }
    }
}

impl From<GeometryError> for PickGeometryError {
    fn from(error: GeometryError) -> Self {
        Self::Geometry(error)
    }
}

/// Builds analytic picking shapes from authoritative atoms and policy-permitted derived bonds.
///
/// When `settings.show_bonds` is false, current derived bonds still receive
/// hidden capsule targets.  Those hits carry
/// [`crate::interaction::HitVisibility::HiddenBond`] and
/// therefore remain fallback-only in the shared resolver.  Stale connectivity is
/// omitted under the default current-only policy, connectivity whose analysis
/// generation has been superseded is omitted under that same policy, and
/// connectivity whose cache mode differs from `active_mode` is omitted under
/// every policy.
pub fn scene_pick_shapes(
    scene: &ChemicalScene,
    settings: ViewportVisualSettings,
    active_mode: BondAnalysisMode,
    current_generation: CalculationGeneration,
) -> Result<ScenePickShapes, PickGeometryError> {
    if !settings.visible_bond_radius_world.is_finite() || settings.visible_bond_radius_world <= 0.0
    {
        return Err(PickGeometryError::InvalidBondRadius {
            field: "visible_bond_radius_world",
            value: settings.visible_bond_radius_world,
        });
    }
    if !settings.hidden_bond_hit_radius_world.is_finite()
        || settings.hidden_bond_hit_radius_world <= 0.0
    {
        return Err(PickGeometryError::InvalidBondRadius {
            field: "hidden_bond_hit_radius_world",
            value: settings.hidden_bond_hit_radius_world,
        });
    }

    let mut atom_positions = std::collections::BTreeMap::new();
    let mut atoms = Vec::new();
    for atom in scene.atoms() {
        let interaction_atom = interaction_atom_id(atom.id());
        let center = atom_world_position(atom.position())?;
        let radius = settings
            .atom_radius_policy
            .radius_for_atomic_number(atom.species().z())?;
        atom_positions.insert(interaction_atom, center);
        atoms.push(AtomPickShape {
            atom: interaction_atom,
            center,
            radius_world: radius.radius_world,
            radius_source: radius.source,
        });
    }

    let mut bonds = Vec::new();
    if settings.connectivity_policy.allows(
        scene.connectivity_status(),
        active_mode,
        current_generation,
    ) {
        for bond in scene.derived_connectivity().bonds() {
            let interaction_bond = interaction_bond_id(bond.id());
            let first_domain = bond.endpoints().first();
            let second_domain = bond.endpoints().second();
            let first_interaction = interaction_atom_id(first_domain);
            let second_interaction = interaction_atom_id(second_domain);
            let first = *atom_positions.get(&first_interaction).ok_or(
                PickGeometryError::MissingEndpoint {
                    bond: interaction_bond,
                    endpoint: first_interaction,
                },
            )?;
            let second = *atom_positions.get(&second_interaction).ok_or(
                PickGeometryError::MissingEndpoint {
                    bond: interaction_bond,
                    endpoint: second_interaction,
                },
            )?;
            let visibility = if settings.show_bonds {
                BondHitVisibility::Visible
            } else {
                BondHitVisibility::HiddenBond
            };
            let hit_radius_world = if settings.show_bonds {
                settings.visible_bond_radius_world
            } else {
                settings.hidden_bond_hit_radius_world
            };
            bonds.push(BondPickShape {
                bond: interaction_bond,
                first,
                second,
                hit_radius_world,
                visibility,
                mode: bond.mode(),
            });
        }
    }

    Ok(ScenePickShapes { atoms, bonds })
}

/// Errors converting a physical window position into an interaction ray.
#[derive(Debug, Clone)]
pub enum RayConversionError {
    /// Pointer position was not finite.
    NonFinitePosition {
        /// Invalid physical position.
        position: Vec2,
    },
    /// Window scale factor was not finite and positive.
    InvalidScaleFactor {
        /// Invalid scale factor.
        scale_factor: f32,
    },
    /// Bevy camera projection conversion failed.
    ViewportConversion(ViewportConversionError),
    /// Bevy produced a ray that cannot satisfy the interaction ray contract.
    InvalidRay(RayError),
}

impl core::fmt::Display for RayConversionError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NonFinitePosition { position } => write!(
                formatter,
                "{}",
                tr_args(
                    "ray-conversion-non-finite-position",
                    &crate::i18n_args!("position" => format!("{position:?}")),
                )
            ),
            Self::InvalidScaleFactor { scale_factor } => write!(
                formatter,
                "{}",
                tr_args(
                    "ray-conversion-invalid-scale-factor",
                    &crate::i18n_args!("scale-factor" => scale_factor.to_string()),
                )
            ),
            // Transparent wrappers: display delegates to the inner error exactly.
            Self::ViewportConversion(error) => core::fmt::Display::fmt(error, formatter),
            Self::InvalidRay(error) => core::fmt::Display::fmt(error, formatter),
        }
    }
}

impl std::error::Error for RayConversionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NonFinitePosition { .. } | Self::InvalidScaleFactor { .. } => None,
            // Transparent wrappers: the source chain forwards the inner error's source.
            Self::ViewportConversion(error) => std::error::Error::source(error),
            Self::InvalidRay(error) => std::error::Error::source(error),
        }
    }
}

impl From<ViewportConversionError> for RayConversionError {
    fn from(error: ViewportConversionError) -> Self {
        Self::ViewportConversion(error)
    }
}

impl From<RayError> for RayConversionError {
    fn from(error: RayError) -> Self {
        Self::InvalidRay(error)
    }
}

/// Converts a physical primary-window position into a validated world-space ray.
///
/// Bevy's [`Camera::viewport_to_world`] expects logical render-target/window
/// coordinates in the same absolute space as [`Window::cursor_position`]; its
/// implementation subtracts the camera viewport origin internally.  The physical
/// input is therefore divided by the target window scale factor and passed
/// without a second viewport-origin adjustment.  No independent camera-projection
/// math is duplicated here.  The resulting Bevy ray origin is on the camera near
/// plane; distances from analytic intersection helpers are therefore measured
/// from that near-plane origin.
pub fn interaction_ray_from_physical_window_position(
    camera: &Camera,
    camera_transform: &GlobalTransform,
    position_physical: Vec2,
    scale_factor: f32,
) -> Result<Ray, RayConversionError> {
    if !position_physical.is_finite() {
        return Err(RayConversionError::NonFinitePosition {
            position: position_physical,
        });
    }
    if !scale_factor.is_finite() || scale_factor <= 0.0 {
        return Err(RayConversionError::InvalidScaleFactor { scale_factor });
    }

    let viewport_position_logical = position_physical / scale_factor;
    let ray = camera.viewport_to_world(camera_transform, viewport_position_logical)?;
    Ok(Ray::new(ray.origin, ray.direction.as_vec3())?)
}

/// Errors during analytic scene picking.
#[derive(Debug, thiserror::Error)]
pub enum ScenePickError {
    /// Pointer ray conversion failed.
    #[error(transparent)]
    Ray(#[from] RayConversionError),
    /// Scene geometry adaptation failed.
    #[error(transparent)]
    Geometry(#[from] PickGeometryError),
}

/// Physical pointer/camera input for one analytic picking operation.
#[derive(Debug, Clone, Copy)]
pub struct PhysicalPickInput<'a> {
    /// Camera used for ray projection.
    pub camera: &'a Camera,
    /// Camera global transform used for ray projection.
    pub camera_transform: &'a GlobalTransform,
    /// Physical-pixel position in the primary window.
    pub position_physical: Vec2,
    /// Primary-window scale factor converting physical to logical coordinates.
    pub scale_factor: f32,
}

/// Generates every analytic hit at a physical window position.
pub fn pick_all_at_physical_position(
    scene: &ChemicalScene,
    settings: ViewportVisualSettings,
    active_mode: BondAnalysisMode,
    current_generation: CalculationGeneration,
    input: PhysicalPickInput<'_>,
) -> Result<Vec<PickHit>, ScenePickError> {
    let ray = interaction_ray_from_physical_window_position(
        input.camera,
        input.camera_transform,
        input.position_physical,
        input.scale_factor,
    )?;
    let shapes = scene_pick_shapes(scene, settings, active_mode, current_generation)?;
    Ok(shapes.hits(ray).map_err(PickGeometryError::from)?)
}

/// Resolves the winning analytic hit at a physical window position.
pub fn resolve_pick_at_physical_position(
    scene: &ChemicalScene,
    settings: ViewportVisualSettings,
    active_mode: BondAnalysisMode,
    current_generation: CalculationGeneration,
    input: PhysicalPickInput<'_>,
) -> Result<Option<ResolvedHit>, ScenePickError> {
    Ok(resolve_pick(&pick_all_at_physical_position(
        scene,
        settings,
        active_mode,
        current_generation,
        input,
    )?))
}

/// Combines egui capture with an optional UI hit list for gate construction.
///
/// The analytic world picker in this module never fabricates UI hits.  This
/// helper exists for integrations that additionally classify overlay hits and
/// need the interaction layer's UI-first precedence.
pub fn ui_capture_for_gate(egui_captured: bool, hits: &[PickHit]) -> bool {
    egui_captured || contains_ui_hit(hits)
}

/// Object target resolved for a context-menu invocation.
#[derive(Message, Debug, Clone, Copy, PartialEq)]
pub struct ViewportContextMenuSelection {
    /// Physical-pixel position where the menu was requested.
    pub position_physical: Vec2,
    /// Winning object hit, or `None` for empty viewport space.
    pub hit: Option<ResolvedHit>,
}

/// Diagnostics for selection/picking integration.
#[derive(Resource, Debug, Default)]
pub struct PickingDiagnostics {
    /// Most recent picking or graph-adaptation error.
    pub last_error: Option<String>,
    /// Most recent click focus transition in debug form.  The authoritative
    /// focus itself remains in [`ViewportState`].
    pub last_click_transition: Option<String>,
    /// Most recent context-menu focus transition in debug form.
    pub last_context_menu_transition: Option<String>,
    /// Most recent graph reconciliation in debug form.
    pub last_reconciliation: Option<String>,
}

/// Current pointer hover result for UI affordances.
#[derive(Resource, Debug, Default, Clone)]
pub struct ViewportHoverState {
    /// Physical pointer position used for the current result.
    pub position_physical: Option<Vec2>,
    /// Winning resolved hit, if any.
    pub hit: Option<ResolvedHit>,
    /// Every eligible hit in interaction resolution order.
    pub ordered_hits: Vec<ResolvedHit>,
}

impl ViewportHoverState {
    /// Clears all hover data.
    pub fn clear(&mut self) {
        self.position_physical = None;
        self.hit = None;
        self.ordered_hits.clear();
    }
}

/// Applies left-click selection using analytic picking and the shared focus model.
///
/// Click input messages are produced only after the input gate accepts the
/// activation.  Empty space clears focus; bond/atom modifier rules are owned by
/// [`crate::interaction::FocusModel`].
pub fn apply_click_selection_system(
    mut clicks: MessageReader<ViewportLeftClick>,
    cameras: Query<(&Camera, &GlobalTransform), With<ViewportCamera>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    session: Res<PresentationSession>,
    settings: Res<ViewportVisualSettings>,
    mut viewport: ResMut<ViewportState>,
    mut diagnostics: ResMut<PickingDiagnostics>,
) {
    if clicks.is_empty() {
        return;
    }
    let Ok((camera, camera_transform)) = cameras.single() else {
        diagnostics.last_error = Some(tr(
            "presentation-expected-exactly-one-viewport-camera-for-picking",
        ));
        for _ in clicks.read() {}
        return;
    };
    let Ok(window) = windows.single() else {
        diagnostics.last_error = Some(tr(
            "presentation-expected-exactly-one-primary-window-for-picking",
        ));
        for _ in clicks.read() {}
        return;
    };

    let scene = session.scene();
    let active_mode = session.state().bond_analysis_mode();
    let current_generation = CalculationGeneration(session.state().calculation_generation());
    let shapes = match scene_pick_shapes(scene, *settings, active_mode, current_generation) {
        Ok(shapes) => shapes,
        Err(error) => {
            diagnostics.last_error = Some(error.to_string());
            for _ in clicks.read() {}
            return;
        }
    };
    let graph = match scene_interaction_graph(
        scene,
        settings.connectivity_policy,
        active_mode,
        current_generation,
    ) {
        Ok(graph) => graph,
        Err(error) => {
            diagnostics.last_error = Some(error.to_string());
            for _ in clicks.read() {}
            return;
        }
    };

    for click in clicks.read() {
        let ray = match interaction_ray_from_physical_window_position(
            camera,
            camera_transform,
            click.position_physical,
            window.scale_factor(),
        ) {
            Ok(ray) => ray,
            Err(error) => {
                diagnostics.last_error = Some(error.to_string());
                continue;
            }
        };
        let hits = match shapes.hits(ray) {
            Ok(hits) => hits,
            Err(error) => {
                diagnostics.last_error = Some(error.to_string());
                continue;
            }
        };
        let resolved = resolve_pick(&hits);
        let transition =
            viewport.apply_click_focus(resolved.map(|hit| hit.target), click.modifiers, &graph);
        diagnostics.last_click_transition = Some(format!("{transition:?}"));
        diagnostics.last_error = None;
    }
}

#[derive(SystemParam)]
pub struct ContextMenuPickingResources<'w> {
    session: Res<'w, PresentationSession>,
    settings: Res<'w, ViewportVisualSettings>,
}

/// Applies context-menu target focus and emits object-target messages for UI.
///
/// Empty space does not alter focus but is still reported so a UI may choose to
/// open a scene-level menu.  Object focus semantics remain in the shared
/// selection model.
pub fn apply_context_menu_selection_system(
    mut requests: MessageReader<ViewportContextMenuRequest>,
    cameras: Query<(&Camera, &GlobalTransform), With<ViewportCamera>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    resources: ContextMenuPickingResources,
    mut viewport: ResMut<ViewportState>,
    mut diagnostics: ResMut<PickingDiagnostics>,
    mut selection_writer: MessageWriter<ViewportContextMenuSelection>,
) {
    let ContextMenuPickingResources { session, settings } = resources;
    if requests.is_empty() {
        return;
    }
    let Ok((camera, camera_transform)) = cameras.single() else {
        diagnostics.last_error = Some(tr(
            "presentation-expected-exactly-one-viewport-camera-for-picking",
        ));
        for _ in requests.read() {}
        return;
    };
    let Ok(window) = windows.single() else {
        diagnostics.last_error = Some(tr(
            "presentation-expected-exactly-one-primary-window-for-picking",
        ));
        for _ in requests.read() {}
        return;
    };

    let scene = session.scene();
    let active_mode = session.state().bond_analysis_mode();
    let current_generation = CalculationGeneration(session.state().calculation_generation());
    let shapes = match scene_pick_shapes(scene, *settings, active_mode, current_generation) {
        Ok(shapes) => shapes,
        Err(error) => {
            diagnostics.last_error = Some(error.to_string());
            for _ in requests.read() {}
            return;
        }
    };
    let graph = match scene_interaction_graph(
        scene,
        settings.connectivity_policy,
        active_mode,
        current_generation,
    ) {
        Ok(graph) => graph,
        Err(error) => {
            diagnostics.last_error = Some(error.to_string());
            for _ in requests.read() {}
            return;
        }
    };

    for request in requests.read() {
        let ray = match interaction_ray_from_physical_window_position(
            camera,
            camera_transform,
            request.position_physical,
            window.scale_factor(),
        ) {
            Ok(ray) => ray,
            Err(error) => {
                diagnostics.last_error = Some(error.to_string());
                continue;
            }
        };
        let hits = match shapes.hits(ray) {
            Ok(hits) => hits,
            Err(error) => {
                diagnostics.last_error = Some(error.to_string());
                continue;
            }
        };
        let resolved = resolve_pick(&hits);
        let transition = viewport.apply_context_menu_focus(resolved.map(|hit| hit.target), &graph);
        diagnostics.last_context_menu_transition = Some(format!("{transition:?}"));
        diagnostics.last_error = None;
        selection_writer.write(ViewportContextMenuSelection {
            position_physical: request.position_physical,
            hit: resolved,
        });
    }
}

/// Updates hover state from the same analytic pick representation used for clicks.
///
/// Hover is cleared while egui captures the pointer or the pointer is outside
/// the viewport.  It is informational only and does not affect focus.
#[allow(clippy::too_many_arguments)]
pub fn update_viewport_hover_system(
    pointer: Res<ViewportPointer>,
    viewport_rect: Res<ViewportRect>,
    egui_wants_input: Option<Res<EguiWantsInput>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    viewport: Res<ViewportState>,
    cameras: Query<(&Camera, &GlobalTransform), With<ViewportCamera>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    session: Res<PresentationSession>,
    settings: Res<ViewportVisualSettings>,
    mut hover: ResMut<ViewportHoverState>,
    mut diagnostics: ResMut<PickingDiagnostics>,
) {
    let ui_captured = egui_pointer_capture(egui_wants_input.as_deref());
    let gate = input_gate_for_pointer(ui_captured, pointer.physical_position(), *viewport_rect);
    let Some(position) = pointer.physical_position() else {
        hover.clear();
        return;
    };
    if !gate.decide(InputPhase::Activate).allows_viewport()
        || viewport.placement().is_active()
        || mouse_buttons.pressed(MouseButton::Left)
        || mouse_buttons.pressed(MouseButton::Right)
        || mouse_buttons.pressed(MouseButton::Middle)
    {
        hover.clear();
        return;
    }

    let Ok((camera, camera_transform)) = cameras.single() else {
        hover.clear();
        return;
    };
    let Ok(window) = windows.single() else {
        hover.clear();
        return;
    };

    match pick_all_at_physical_position(
        session.scene(),
        *settings,
        session.state().bond_analysis_mode(),
        CalculationGeneration(session.state().calculation_generation()),
        PhysicalPickInput {
            camera,
            camera_transform,
            position_physical: position,
            scale_factor: window.scale_factor(),
        },
    ) {
        Ok(hits) => {
            hover.position_physical = Some(position);
            hover.hit = resolve_pick(&hits);
            hover.ordered_hits = ordered_pickable_hits(&hits);
        }
        Err(error) => {
            hover.clear();
            diagnostics.last_error = Some(error.to_string());
        }
    }
}

/// Reconciles selection focus after atom/connectivity graph changes.
///
/// This system rebuilds a small graph snapshot from authoritative scene data.
/// It does not treat derived connectivity as chemistry; it merely keeps the
/// interaction graph aligned with the connectivity that the active visual
/// policy is allowed to present.
pub fn reconcile_focus_system(
    session: Res<PresentationSession>,
    settings: Res<ViewportVisualSettings>,
    mut viewport: ResMut<ViewportState>,
    mut diagnostics: ResMut<PickingDiagnostics>,
) {
    match scene_interaction_graph(
        session.scene(),
        settings.connectivity_policy,
        session.state().bond_analysis_mode(),
        CalculationGeneration(session.state().calculation_generation()),
    ) {
        Ok(graph) => {
            let reconciliation = viewport.reconcile_focus(&graph);
            diagnostics.last_reconciliation = Some(format!("{reconciliation:?}"));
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
    use crate::interaction::Focus;
    use crate::session::SessionState;

    fn add_hydrogen(scene: &mut ChemicalScene, x: f64) -> crate::domain::AtomId {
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

    fn scene_with_close_hydrogens() -> ChemicalScene {
        let mut scene = ChemicalScene::new();
        add_hydrogen(&mut scene, 0.0);
        add_hydrogen(&mut scene, 0.5);
        scene
            .update_distance_connectivity(
                &ReferenceDataLookup,
                CalculationGeneration(1),
                &BondAnalysisThresholds::default(),
                AnalysisProvenance::distance_thresholds(
                    "picking-bridge unit-test sourced data use",
                )
                .expect("valid provenance"),
            )
            .expect("close hydrogens form a distance fallback cache bond");
        scene
    }

    #[test]
    fn atom_sphere_is_hit_only_when_the_ray_reaches_it() {
        let mut scene = ChemicalScene::new();
        add_hydrogen(&mut scene, 0.0);
        let settings = ViewportVisualSettings::default();
        let shapes = scene_pick_shapes(
            &scene,
            settings,
            BondAnalysisMode::DistanceFallback,
            CalculationGeneration(1),
        )
        .expect("valid pick shapes");
        assert_eq!(shapes.atoms.len(), 1);
        let radius = shapes.atoms[0].radius_world;

        let toward =
            Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0)).expect("valid ray");
        let hits = shapes.hits(toward).expect("hit evaluation is valid");
        assert_eq!(hits.len(), 1, "ray passes through the atom sphere");

        let away = Ray::new(
            Vec3::new(0.0, radius * 3.0 + 5.0, 5.0),
            Vec3::new(0.0, 0.0, -1.0),
        )
        .expect("valid ray");
        assert!(
            shapes
                .hits(away)
                .expect("hit evaluation is valid")
                .is_empty(),
            "a parallel ray outside the radius must miss"
        );
    }

    #[test]
    fn derived_bond_targets_follow_display_settings_and_mode() {
        let scene = scene_with_close_hydrogens();
        let settings = ViewportVisualSettings::default();

        let visible = scene_pick_shapes(
            &scene,
            settings,
            BondAnalysisMode::DistanceFallback,
            CalculationGeneration(1),
        )
        .expect("valid pick shapes");
        assert_eq!(visible.bonds.len(), 1);
        assert_eq!(visible.bonds[0].visibility, BondHitVisibility::Visible);

        let hidden_settings = ViewportVisualSettings {
            show_bonds: false,
            ..settings
        };
        let hidden = scene_pick_shapes(
            &scene,
            hidden_settings,
            BondAnalysisMode::DistanceFallback,
            CalculationGeneration(1),
        )
        .expect("valid pick shapes");
        assert_eq!(hidden.bonds.len(), 1);
        assert_eq!(hidden.bonds[0].visibility, BondHitVisibility::HiddenBond);

        let wrong_mode = scene_pick_shapes(
            &scene,
            settings,
            BondAnalysisMode::Quantum,
            CalculationGeneration(1),
        )
        .expect("valid pick shapes");
        assert!(
            wrong_mode.bonds.is_empty(),
            "a distance-fallback cache must not be presented in quantum mode"
        );

        let superseded_generation = scene_pick_shapes(
            &scene,
            settings,
            BondAnalysisMode::DistanceFallback,
            CalculationGeneration(2),
        )
        .expect("valid pick shapes");
        assert!(
            superseded_generation.bonds.is_empty(),
            "current-only picking must not use a superseded calculation generation"
        );
    }

    #[test]
    fn invalid_bond_radius_settings_are_structured_errors() {
        let scene = scene_with_close_hydrogens();
        let settings = ViewportVisualSettings {
            visible_bond_radius_world: 0.0,
            ..ViewportVisualSettings::default()
        };
        let error = scene_pick_shapes(
            &scene,
            settings,
            BondAnalysisMode::DistanceFallback,
            CalculationGeneration(1),
        )
        .expect_err("zero visible radius is rejected");
        assert!(matches!(
            error,
            PickGeometryError::InvalidBondRadius {
                field: "visible_bond_radius_world",
                ..
            }
        ));
    }

    #[test]
    fn ray_conversion_rejects_non_finite_input_and_bad_scale() {
        let camera = Camera::default();
        let transform = GlobalTransform::default();
        let non_finite = interaction_ray_from_physical_window_position(
            &camera,
            &transform,
            Vec2::new(f32::NAN, 0.0),
            1.0,
        );
        assert!(matches!(
            non_finite,
            Err(RayConversionError::NonFinitePosition { .. })
        ));
        let bad_scale = interaction_ray_from_physical_window_position(
            &camera,
            &transform,
            Vec2::new(10.0, 10.0),
            0.0,
        );
        assert!(matches!(
            bad_scale,
            Err(RayConversionError::InvalidScaleFactor { .. })
        ));
    }

    #[test]
    fn ui_capture_gate_combines_egui_with_ui_hits() {
        assert!(ui_capture_for_gate(true, &[]));
        assert!(!ui_capture_for_gate(false, &[]));
    }

    #[test]
    fn localized_pick_geometry_errors_preserve_exact_default_english_wording() {
        assert_eq!(
            PickGeometryError::MissingEndpoint {
                bond: InteractionBondId::new(9),
                endpoint: InteractionAtomId::new(4),
            }
            .to_string(),
            "bond-9 references missing endpoint atom-4"
        );
        assert_eq!(
            PickGeometryError::InvalidBondRadius {
                field: "visible_bond_radius_world",
                value: 0.0,
            }
            .to_string(),
            "visible_bond_radius_world must be finite and positive, got 0"
        );
        assert_eq!(
            PickGeometryError::InvalidBondRadius {
                field: "hidden_bond_hit_radius_world",
                value: -1.5,
            }
            .to_string(),
            "hidden_bond_hit_radius_world must be finite and positive, got -1.5"
        );
        assert_eq!(
            PickGeometryError::InvalidBondRadius {
                field: "visible_bond_radius_world",
                value: f32::NAN,
            }
            .to_string(),
            "visible_bond_radius_world must be finite and positive, got NaN"
        );
        // The transparent wrapper delegates display to the inner error unchanged.
        assert_eq!(
            PickGeometryError::Geometry(GeometryError::NonPositiveRadius).to_string(),
            GeometryError::NonPositiveRadius.to_string()
        );
    }

    #[test]
    fn localized_ray_conversion_errors_preserve_exact_default_english_wording() {
        assert_eq!(
            RayConversionError::NonFinitePosition {
                position: Vec2::new(f32::NAN, 0.0),
            }
            .to_string(),
            "pointer position is not finite: Vec2(NaN, 0.0)"
        );
        assert_eq!(
            RayConversionError::InvalidScaleFactor { scale_factor: 0.0 }.to_string(),
            "window scale factor must be finite and positive, got 0"
        );
        assert_eq!(
            RayConversionError::InvalidScaleFactor {
                scale_factor: -1.25,
            }
            .to_string(),
            "window scale factor must be finite and positive, got -1.25"
        );
    }

    #[test]
    fn pick_error_source_chains_match_the_former_thiserror_semantics() {
        use std::error::Error as _;
        // Transparent wrappers forward the inner error's own source (none for leaf errors).
        assert!(
            PickGeometryError::Geometry(GeometryError::NonFinitePoint)
                .source()
                .is_none()
        );
        assert!(
            RayConversionError::InvalidRay(RayError::InvalidDirection)
                .source()
                .is_none()
        );
        // Structured variants never had a source.
        assert!(
            PickGeometryError::MissingEndpoint {
                bond: InteractionBondId::new(1),
                endpoint: InteractionAtomId::new(2),
            }
            .source()
            .is_none()
        );
        assert!(
            RayConversionError::InvalidScaleFactor { scale_factor: 0.0 }
                .source()
                .is_none()
        );
    }

    /// Camera whose computed values make `viewport_to_world` usable headless.
    fn headless_camera(width: u32, height: u32) -> Camera {
        let mut camera = Camera::default();
        camera.computed.target_info = Some(bevy::camera::RenderTargetInfo {
            physical_size: UVec2::new(width, height),
            scale_factor: 1.0,
        });
        camera.computed.clip_from_view =
            Mat4::perspective_infinite_reverse_rh(1.0, width as f32 / height as f32, 0.1);
        camera
    }

    fn picking_test_world(session: PresentationSession) -> World {
        let mut world = World::new();
        world.insert_resource(session);
        world.init_resource::<ViewportVisualSettings>();
        world.init_resource::<ViewportState>();
        world.init_resource::<PickingDiagnostics>();
        world.init_resource::<ViewportHoverState>();
        world.init_resource::<ViewportPointer>();
        world.init_resource::<ViewportRect>();
        world.init_resource::<ButtonInput<MouseButton>>();
        world.init_resource::<Messages<ViewportLeftClick>>();
        world.init_resource::<Messages<ViewportContextMenuRequest>>();
        world.init_resource::<Messages<ViewportContextMenuSelection>>();
        world
    }

    fn spawn_pick_environment(world: &mut World) {
        world.spawn((
            headless_camera(800, 600),
            Transform::default(),
            GlobalTransform::default(),
            ViewportCamera,
        ));
        world.spawn((Window::default(), PrimaryWindow));
    }

    #[test]
    fn click_selection_on_empty_space_clears_focus_and_records_transition() {
        let mut world = picking_test_world(PresentationSession::new(SessionState::new(11)));
        spawn_pick_environment(&mut world);
        world
            .resource_mut::<Messages<ViewportLeftClick>>()
            .write(ViewportLeftClick {
                position_physical: Vec2::new(400.0, 300.0),
                modifiers: crate::interaction::PointerModifiers::default(),
            });

        let mut schedule = Schedule::default();
        schedule.add_systems(apply_click_selection_system);
        schedule.run(&mut world);

        let diagnostics = world.resource::<PickingDiagnostics>();
        assert!(
            diagnostics.last_click_transition.is_some(),
            "the click transition is recorded for UI diagnostics: {:?}",
            diagnostics.last_error
        );
        assert_eq!(
            world.resource::<ViewportState>().focus_model().focus(),
            &Focus::Empty,
            "empty-space clicks clear focus"
        );
    }

    #[test]
    fn click_selection_selects_atom_under_the_ray() {
        let mut session = PresentationSession::new(SessionState::new(13));
        // Place the atom self-consistently on the ray that the click produces,
        // so the full camera/picking pipeline is exercised without hardcoding
        // projection internals.
        let camera = headless_camera(800, 600);
        let transform = GlobalTransform::default();
        let ray = camera
            .viewport_to_world(&transform, Vec2::new(400.0, 300.0))
            .expect("headless camera conversion succeeds");
        let origin = ray.origin;
        let direction = ray.direction.as_vec3();
        let point = origin + direction * 5.0;
        let species = NuclearSpecies::new(1, 0).expect("valid hydrogen species");
        let position = Position::new(f64::from(point.x), f64::from(point.y), f64::from(point.z))
            .expect("finite point");
        let spec = AtomSpec::neutral(species, position, Velocity::zero());
        let outcome = session
            .state_mut()
            .apply_command(DomainCommand::add_atom(
                spec,
                MultiplicitySelection::AutomaticLowestValid,
            ))
            .expect("atom addition is valid");
        let domain_atom = match outcome.outcome().effect() {
            CommandEffect::AtomAdded { atom_id } => *atom_id,
            other => panic!("unexpected command effect: {other:?}"),
        };

        let mut world = picking_test_world(session);
        spawn_pick_environment(&mut world);
        world
            .resource_mut::<Messages<ViewportLeftClick>>()
            .write(ViewportLeftClick {
                position_physical: Vec2::new(400.0, 300.0),
                modifiers: crate::interaction::PointerModifiers::default(),
            });

        let mut schedule = Schedule::default();
        schedule.add_systems(apply_click_selection_system);
        schedule.run(&mut world);

        assert_eq!(
            world.resource::<ViewportState>().focus_model().focus(),
            &Focus::Atom(interaction_atom_id(domain_atom)),
            "the ray-threaded atom is selected; last error: {:?}",
            world.resource::<PickingDiagnostics>().last_error
        );
    }

    #[test]
    fn context_menu_system_emits_selection_message() {
        let mut world = picking_test_world(PresentationSession::new(SessionState::new(17)));
        spawn_pick_environment(&mut world);
        world
            .resource_mut::<Messages<ViewportContextMenuRequest>>()
            .write(ViewportContextMenuRequest {
                position_physical: Vec2::new(120.0, 200.0),
            });

        let mut schedule = Schedule::default();
        schedule.add_systems(apply_context_menu_selection_system);
        schedule.run(&mut world);

        let selections: Vec<_> = world
            .resource_mut::<Messages<ViewportContextMenuSelection>>()
            .drain()
            .collect();
        assert_eq!(selections.len(), 1);
        assert_eq!(selections[0].position_physical, Vec2::new(120.0, 200.0));
        assert!(
            selections[0].hit.is_none(),
            "an empty scene has no object hit"
        );
    }

    #[test]
    fn hover_system_records_pointer_position_without_a_hit() {
        let mut world = picking_test_world(PresentationSession::new(SessionState::new(19)));
        spawn_pick_environment(&mut world);
        world
            .resource_mut::<ViewportRect>()
            .set_physical_rect(Vec2::ZERO, Vec2::new(800.0, 600.0));
        world
            .resource_mut::<ViewportPointer>()
            .set_physical_position(Some(Vec2::new(400.0, 300.0)));

        let mut schedule = Schedule::default();
        schedule.add_systems(update_viewport_hover_system);
        schedule.run(&mut world);

        let hover = world.resource::<ViewportHoverState>();
        assert_eq!(hover.position_physical, Some(Vec2::new(400.0, 300.0)));
        assert!(hover.hit.is_none(), "an empty scene produces no hover hit");
    }

    #[test]
    fn hover_system_clears_when_pointer_leaves() {
        let mut world = picking_test_world(PresentationSession::new(SessionState::new(23)));
        spawn_pick_environment(&mut world);
        world
            .resource_mut::<ViewportRect>()
            .set_physical_rect(Vec2::ZERO, Vec2::new(800.0, 600.0));

        let mut schedule = Schedule::default();
        schedule.add_systems(update_viewport_hover_system);
        schedule.run(&mut world);

        let hover = world.resource::<ViewportHoverState>();
        assert!(hover.position_physical.is_none());
        assert!(hover.hit.is_none());
        assert!(hover.ordered_hits.is_empty());
    }

    #[test]
    fn reconcile_focus_system_records_reconciliation() {
        let mut world = picking_test_world(PresentationSession::new(SessionState::new(29)));
        let mut schedule = Schedule::default();
        schedule.add_systems(reconcile_focus_system);
        schedule.run(&mut world);

        let diagnostics = world.resource::<PickingDiagnostics>();
        assert!(
            diagnostics.last_reconciliation.is_some(),
            "reconciliation output is recorded for diagnostics: {:?}",
            diagnostics.last_error
        );
    }
}
