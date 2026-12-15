//! Stable-ID scene rendering synchronization and atom-placement application.
//!
//! Rendering is driven by authoritative atoms and explicitly policy-filtered
//! derived connectivity.  Entities are keyed by stable interaction IDs and are
//! reused across frames: positions/transforms/material visibility are updated,
//! removed objects are despawned, and new objects are spawned.  The system does
//! not rebuild the scene merely because a revision changed.
//!
//! Derived bonds are approximate analysis output, never authoritative chemical
//! bonding.  Atom radii, bond thickness and colors are illustrative viewport
//! styling.  Selection uses thickened translucent geometry in addition to any
//! color distinction so selection state is not carried by color alone.

use crate::i18n::{tr, tr_args};
use std::collections::{BTreeMap, BTreeSet};

use bevy::math::primitives::{Cylinder, Sphere};
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use bevy_egui::input::EguiWantsInput;

use crate::data::element_by_number;
use crate::domain::{
    AnalysisConfidence, AnalysisProvenance, BondAnalysisMode, BondOrder, CalculationGeneration,
    CommandOutcome, ConnectivityStatus, DomainCommand, DomainError, Position, Velocity,
};
use crate::interaction::ids::{AtomId as InteractionAtomId, BondId as InteractionBondId};
use crate::interaction::{Focus, HitTarget, HitVisibility, PlacementEffect};
use crate::presentation::add_atom::{
    AddAtomForm, AddAtomValidationErrors, FinishContext, ValidatedAtomAddition,
};
use crate::presentation::bond_color::{bond_order_color_band, bond_order_color_rgb};
use crate::presentation::geometry::{
    AtomDisplayRadiusPolicy, AtomDisplayRadiusSource, WORLD_UNITS_PER_ANGSTROM,
    atom_world_position, bond_cylinder_transform, selected_atom_outline_radius,
    selected_bond_outline_radius,
};
use crate::presentation::picking_bridge::{
    ViewportHoverState, interaction_ray_from_physical_window_position,
};
use crate::presentation::placement_overlap::{
    PlacementOverlapCheckError, first_display_sphere_overlap,
};
use crate::presentation::viewport_input::{
    ViewportPlacementCancelled, ViewportPointer, ViewportRect, egui_pointer_over_area,
    input_gate_for_pointer,
};
use crate::presentation::viewport_state::{
    PresentationSession, ViewportCamera, ViewportState, ViewportVisualSettings,
    connectivity_cache_requires_stale_label, interaction_atom_id, interaction_atom_positions,
    interaction_bond_id, scene_interaction_graph,
};
use crate::session::{SessionEditOutcome, SessionState};
use crate::simulation::{
    AtomicMass, MaxwellSamplingError, QuantityError, sample_initial_velocity_components,
};

const PLACEMENT_MARKER_RADIUS_WORLD: f32 = 0.18;
const PLACEMENT_MARKER_THICKNESS_WORLD: f32 = 0.015;
const PLACEMENT_MARKER_FORWARD_OFFSET_WORLD: f32 = 0.002;

/// Render entity for one authoritative atom.
#[derive(Component, Debug, Clone, Copy, PartialEq)]
pub struct AtomRender {
    /// Stable interaction atom ID adapted from the domain ID.
    pub atom: InteractionAtomId,
    /// Atomic number used for presentation color/radius lookup.
    pub atomic_number: u16,
    /// Whether the radius was scaled reference data or explicit presentation fallback.
    pub radius_source: AtomDisplayRadiusSource,
}

/// Render entity for one derived bond cache record.
///
/// The provenance/confidence metadata is copied onto the render entity so UI
/// inspection does not have to treat a colored cylinder as self-describing.
/// It remains approximate analysis metadata and never makes the connectivity
/// authoritative chemistry.
#[derive(Component, Debug, Clone, PartialEq)]
pub struct BondRender {
    /// Stable interaction bond ID adapted from the domain runtime ID.
    pub bond: InteractionBondId,
    /// First canonical endpoint.
    pub first: InteractionAtomId,
    /// Second canonical endpoint.
    pub second: InteractionAtomId,
    /// Approximate analysis mode.  This metadata does not make the bond authoritative.
    pub mode: BondAnalysisMode,
    /// Exact backend-derived order copied for non-color inspection when quantum
    /// analysis supplied one. Distance fallback records keep `None` because
    /// geometry alone does not supply a bond order.
    pub order: Option<BondOrder>,
    /// Source-reported confidence or explicit unknown.
    pub confidence: AnalysisConfidence,
    /// Versioned analysis provenance supplied with the derived cache record.
    pub provenance: AnalysisProvenance,
}

/// Object represented by a geometric selection outline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RenderedSelectionTarget {
    /// Atom outline.
    Atom(InteractionAtomId),
    /// Bond outline.
    Bond(InteractionBondId),
}

/// Geometric selection-cue entity.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SelectionOutlineRender {
    /// Outlined object.
    pub target: RenderedSelectionTarget,
}

/// Marker for the translucent atom-placement ghost.
#[derive(Component, Debug, Clone, Copy, Default)]
pub struct PlacementGhost;

/// Marker for the small disc indicating the captured placement plane.
#[derive(Component, Debug, Clone, Copy, Default)]
pub struct PlacementPlaneMarker;

/// Geometry-only hover cue for a hidden-bond fallback target.
///
/// Hidden derived bonds remain analytically pickable so users can discover the
/// connectivity cache while bond rendering is disabled.  This cue is translucent
/// presentation feedback only.  It does not make hidden connectivity visible as
/// authoritative chemistry and never participates in semantic picking itself.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HiddenBondHoverRender {
    /// Stable interaction bond currently hovered through hidden fallback geometry.
    pub bond: InteractionBondId,
}

/// Shared mesh/material handles used by scene rendering.
///
/// Element materials are cached by atomic number. Bond-order colors are fixed
/// illustrative presentation bands; they are never the sole representation of
/// exact order, selection, confidence, provenance, or backend availability.
#[derive(Resource, Debug, Clone)]
pub struct SceneRenderAssets {
    /// Unit-radius sphere mesh scaled per atom.
    pub atom_mesh: Handle<Mesh>,
    /// Unit-radius, unit-height Y-aligned cylinder mesh scaled per bond.
    pub bond_mesh: Handle<Mesh>,
    /// Material used when an element is outside the packaged color table.
    pub fallback_atom_material: Handle<StandardMaterial>,
    /// Neutral bond material when bond-order coloring is disabled or no order exists.
    pub neutral_bond_material: Handle<StandardMaterial>,
    /// Translucent selected-atom outline material.
    pub atom_outline_material: Handle<StandardMaterial>,
    /// Translucent selected-bond outline material.
    pub bond_outline_material: Handle<StandardMaterial>,
    /// Translucent geometry-only hover cue for hidden-bond fallback targets.
    pub hidden_bond_hover_material: Handle<StandardMaterial>,
    /// Translucent placement ghost material.
    pub placement_ghost_material: Handle<StandardMaterial>,
    /// Translucent placement-plane marker material.
    pub placement_marker_material: Handle<StandardMaterial>,
    atom_materials: BTreeMap<u16, Handle<StandardMaterial>>,
    bond_order_materials: BTreeMap<u8, Handle<StandardMaterial>>,
}

impl SceneRenderAssets {
    /// Creates shared meshes and fixed presentation materials.
    pub fn new(meshes: &mut Assets<Mesh>, materials: &mut Assets<StandardMaterial>) -> Self {
        let atom_mesh = meshes.add(Sphere::new(1.0));
        let bond_mesh = meshes.add(Cylinder::new(1.0, 1.0));
        let fallback_atom_material = materials.add(StandardMaterial {
            base_color: Color::srgb_u8(180, 180, 190),
            ..Default::default()
        });
        let neutral_bond_material = materials.add(StandardMaterial {
            base_color: Color::srgb_u8(150, 150, 150),
            ..Default::default()
        });
        let atom_outline_material = materials.add(StandardMaterial {
            base_color: Color::srgba_u8(255, 215, 80, 72),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            ..Default::default()
        });
        let bond_outline_material = materials.add(StandardMaterial {
            base_color: Color::srgba_u8(255, 215, 80, 64),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            ..Default::default()
        });
        let hidden_bond_hover_material = materials.add(StandardMaterial {
            base_color: Color::srgba_u8(100, 220, 255, 72),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            ..Default::default()
        });
        let placement_ghost_material = materials.add(StandardMaterial {
            base_color: Color::srgba_u8(120, 220, 255, 110),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            ..Default::default()
        });
        let placement_marker_material = materials.add(StandardMaterial {
            base_color: Color::srgba_u8(255, 230, 100, 88),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            ..Default::default()
        });
        Self {
            atom_mesh,
            bond_mesh,
            fallback_atom_material,
            neutral_bond_material,
            atom_outline_material,
            bond_outline_material,
            hidden_bond_hover_material,
            placement_ghost_material,
            placement_marker_material,
            atom_materials: BTreeMap::new(),
            bond_order_materials: BTreeMap::new(),
        }
    }

    fn atom_material(
        &mut self,
        materials: &mut Assets<StandardMaterial>,
        atomic_number: u16,
    ) -> Handle<StandardMaterial> {
        let Some(element) = u8::try_from(atomic_number).ok().and_then(element_by_number) else {
            return self.fallback_atom_material.clone();
        };
        if let Some(handle) = self.atom_materials.get(&atomic_number) {
            return handle.clone();
        }
        let color = element.color;
        let handle = materials.add(StandardMaterial {
            base_color: Color::srgb_u8(color.red, color.green, color.blue),
            ..Default::default()
        });
        self.atom_materials.insert(atomic_number, handle.clone());
        handle
    }

    fn bond_material(
        &mut self,
        materials: &mut Assets<StandardMaterial>,
        order: Option<BondOrder>,
        color_bonds: bool,
    ) -> Handle<StandardMaterial> {
        bond_order_material(
            materials,
            &mut self.bond_order_materials,
            &self.neutral_bond_material,
            order,
            color_bonds,
        )
    }
}

/// Selects or creates the bounded illustrative material for a derived bond.
///
/// Coloring is enabled only when a quantum bond order exists. Distance-fallback
/// records therefore remain neutral rather than inventing an order. The cache
/// key is the fixed color band, not the continuous order, so arbitrarily many
/// backend values cannot create unbounded materials.
pub fn bond_order_material(
    materials: &mut Assets<StandardMaterial>,
    material_cache: &mut BTreeMap<u8, Handle<StandardMaterial>>,
    neutral_material: &Handle<StandardMaterial>,
    order: Option<BondOrder>,
    color_bonds: bool,
) -> Handle<StandardMaterial> {
    if !color_bonds {
        return neutral_material.clone();
    }
    let Some(order) = order else {
        return neutral_material.clone();
    };
    let band = bond_order_color_band(order);
    if let Some(handle) = material_cache.get(&band) {
        return handle.clone();
    }
    let [red, green, blue] = bond_order_color_rgb(order);
    let handle = materials.add(StandardMaterial {
        base_color: Color::srgb_u8(red, green, blue),
        perceptual_roughness: 0.7,
        metallic: 0.0,
        ..Default::default()
    });
    material_cache.insert(band, handle.clone());
    handle
}

/// Initializes shared scene render assets once.
pub fn setup_scene_render_assets_system(
    mut commands: Commands,
    existing: Option<Res<SceneRenderAssets>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if existing.is_some() {
        return;
    }
    commands.insert_resource(SceneRenderAssets::new(&mut meshes, &mut materials));
}

/// Stable-ID entity maps used for deterministic render synchronization.
#[derive(Resource, Debug, Default)]
pub struct SceneRenderEntities {
    atom_entities: BTreeMap<InteractionAtomId, Entity>,
    atom_outline_entities: BTreeMap<InteractionAtomId, Entity>,
    bond_entities: BTreeMap<InteractionBondId, Entity>,
    bond_outline_entities: BTreeMap<InteractionBondId, Entity>,
    hidden_bond_hover_entity: Option<Entity>,
    placement_ghost_entity: Option<Entity>,
    placement_marker_entity: Option<Entity>,
}

impl SceneRenderEntities {
    /// Entity currently used for an atom, if any.
    pub fn atom_entity(&self, atom: InteractionAtomId) -> Option<Entity> {
        self.atom_entities.get(&atom).copied()
    }

    /// Entity currently used for a bond, if any.
    pub fn bond_entity(&self, bond: InteractionBondId) -> Option<Entity> {
        self.bond_entities.get(&bond).copied()
    }

    /// Number of atom base entities currently tracked.
    pub fn atom_entity_count(&self) -> usize {
        self.atom_entities.len()
    }

    /// Number of bond base entities currently tracked.
    pub fn bond_entity_count(&self) -> usize {
        self.bond_entities.len()
    }

    /// Entity currently used for the hidden-bond hover cue, if it has been created.
    pub fn hidden_bond_hover_entity(&self) -> Option<Entity> {
        self.hidden_bond_hover_entity
    }
}

/// UI-readable diagnostics produced by render synchronization.
#[derive(Resource, Debug, Default)]
pub struct SceneRenderDiagnostics {
    /// Connectivity freshness/mode observed during the last sync.
    pub connectivity_status: Option<ConnectivityStatus>,
    /// Whether the last sync intentionally displayed or analyzed stale connectivity.
    ///
    /// When this is true, integration UI must label the connectivity as a stale
    /// approximate cache.  It must never present it as current chemistry.
    pub stale_connectivity_in_use: bool,
    /// Number of atom entities visible after the last sync.
    pub rendered_atom_count: usize,
    /// Number of atoms using the explicit presentation-only fallback radius.
    pub fallback_radius_atom_count: usize,
    /// Number of derived bonds drawn as visible cylinders.
    pub rendered_bond_count: usize,
    /// Number of current derived bonds represented only by hidden pick targets.
    pub hidden_bond_target_count: usize,
    /// Geometry/adaptation problems from the last sync.  Affected entities are
    /// hidden or omitted rather than replaced with fabricated geometry.
    pub geometry_errors: Vec<String>,
}

/// Optional atom-addition form currently attached to a viewport placement drag.
///
/// The form remains the authoritative UI-independent input state machine.  A
/// drop is applied only through [`apply_placement_effect`] or the lower-level
/// preparation/application functions in this module.
#[derive(Resource, Debug, Clone)]
pub struct PendingAtomPlacement {
    form: AddAtomForm,
    viewport_placement_armed: bool,
}

impl PendingAtomPlacement {
    /// Creates a pending placement payload attached to an active viewport drag.
    pub const fn new(form: AddAtomForm) -> Self {
        Self {
            form,
            viewport_placement_armed: true,
        }
    }

    /// Immutable form access.
    pub const fn form(&self) -> &AddAtomForm {
        &self.form
    }

    /// Mutable form access for detailed-add UI editing.
    pub fn form_mut(&mut self) -> &mut AddAtomForm {
        &mut self.form
    }

    /// Whether the payload should currently participate in viewport placement.
    ///
    /// A failed drop disarms viewport placement but deliberately retains the
    /// resource so detailed-add UI can preserve the user's input for correction.
    pub const fn viewport_placement_armed(&self) -> bool {
        self.viewport_placement_armed
    }

    /// Re-arms viewport placement for a user-initiated retry drag.
    pub fn arm_viewport_placement(&mut self) {
        self.viewport_placement_armed = true;
    }

    /// Detaches the payload from viewport placement without discarding form input.
    pub fn disarm_viewport_placement(&mut self) {
        self.viewport_placement_armed = false;
    }
}

impl From<AddAtomForm> for PendingAtomPlacement {
    fn from(form: AddAtomForm) -> Self {
        Self::new(form)
    }
}

/// UI-readable diagnostics for drag-and-drop atom placement.
///
/// These strings are diagnostic metadata only.  Authoritative placement state
/// remains in [`ViewportState`], form state remains in [`PendingAtomPlacement`],
/// and successful edits are applied only through [`PresentationSession`].
#[derive(Resource, Debug, Default)]
pub struct PlacementBridgeDiagnostics {
    /// Most recent placement bridging or authoritative application error.
    pub last_error: Option<String>,
    /// Most recent informational cancellation/success notice.
    pub last_notice: Option<String>,
    /// Most recent shared placement-machine effect in debug form.
    pub last_effect: Option<String>,
}

macro_rules! write_mesh_entity {
    ($query:expr, $entity:expr, $transform:expr, $visible:expr, $material:expr) => {{
        if let Ok((mut transform, mut visibility, mut material)) = $query.get_mut($entity) {
            *transform = $transform;
            *visibility = if $visible {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
            material.0 = $material;
        }
    }};
}

fn despawn_stale<K>(
    commands: &mut Commands<'_, '_>,
    entities: &mut BTreeMap<K, Entity>,
    live: &BTreeSet<K>,
) where
    K: Copy + Ord,
{
    let stale: Vec<K> = entities
        .keys()
        .copied()
        .filter(|id| !live.contains(id))
        .collect();
    for id in stale {
        if let Some(entity) = entities.remove(&id) {
            commands.entity(entity).despawn();
        }
    }
}

fn focused_atoms(focus: &Focus) -> BTreeSet<InteractionAtomId> {
    match focus {
        Focus::Empty | Focus::Bond(_) => BTreeSet::new(),
        Focus::Atom(atom) => BTreeSet::from([*atom]),
        Focus::Molecule { members, .. } => members.clone(),
    }
}

fn focused_bond(focus: &Focus) -> Option<InteractionBondId> {
    match focus {
        Focus::Bond(bond) => Some(*bond),
        _ => None,
    }
}

fn hide_if_present(
    query: &mut Query<
        '_,
        '_,
        (
            &mut Transform,
            &mut Visibility,
            &mut MeshMaterial3d<StandardMaterial>,
        ),
    >,
    entity: Option<Entity>,
    material: Handle<StandardMaterial>,
) {
    if let Some(entity) = entity {
        write_mesh_entity!(query, entity, Transform::default(), false, material);
    }
}

/// Synchronizes scene meshes with authoritative state using stable IDs.
///
/// The system intentionally does not require a scene-revision fast path.  Atom
/// counts in the target application are low, and rewriting transforms on existing
/// entities is cheaper and less error-prone than reconstructing the scene.  The
/// stable-ID maps are the correctness mechanism: creation, update and removal are
/// deterministic even when undo/redo restores previous domain IDs.
#[allow(clippy::too_many_arguments)]
pub fn sync_scene_rendering_system(
    mut commands: Commands,
    session: Res<PresentationSession>,
    settings: Res<ViewportVisualSettings>,
    viewport: Res<ViewportState>,
    hover: Option<Res<ViewportHoverState>>,
    mut assets: ResMut<SceneRenderAssets>,
    mut entities: ResMut<SceneRenderEntities>,
    mut diagnostics: ResMut<SceneRenderDiagnostics>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut render_query: Query<(
        &mut Transform,
        &mut Visibility,
        &mut MeshMaterial3d<StandardMaterial>,
    )>,
    mut atom_components: Query<&mut AtomRender>,
    mut bond_components: Query<&mut BondRender>,
    mut hidden_hover_components: Query<&mut HiddenBondHoverRender>,
    pending_placement: Option<Res<PendingAtomPlacement>>,
) {
    diagnostics.geometry_errors.clear();
    diagnostics.rendered_atom_count = 0;
    diagnostics.fallback_radius_atom_count = 0;
    diagnostics.rendered_bond_count = 0;
    diagnostics.hidden_bond_target_count = 0;
    diagnostics.stale_connectivity_in_use = false;

    let scene = session.scene();
    let focus = viewport.focus_model().focus();
    let selected_atoms = focused_atoms(focus);
    let selected_bond = focused_bond(focus);
    let mut live_atoms = BTreeSet::new();
    let mut live_bonds = BTreeSet::new();

    for atom in scene.atoms() {
        let interaction_atom = interaction_atom_id(atom.id());
        live_atoms.insert(interaction_atom);
        let atomic_number = atom.species().z();

        let visual = (|| {
            let center = atom_world_position(atom.position())?;
            let radius = settings
                .atom_radius_policy
                .radius_for_atomic_number(atomic_number)?;
            Ok::<_, crate::presentation::geometry::GeometryError>((center, radius))
        })();

        let (center, radius) = match visual {
            Ok(visual) => visual,
            Err(error) => {
                diagnostics.geometry_errors.push(tr_args(
                    "scene-render-atom-not-representable",
                    &crate::i18n_args!(
                        "atom" => interaction_atom.raw().to_string(),
                        "error" => error.to_string(),
                    ),
                ));
                if let Some(entity) = entities.atom_entities.get(&interaction_atom).copied() {
                    write_mesh_entity!(
                        render_query,
                        entity,
                        Transform::default(),
                        false,
                        assets.fallback_atom_material.clone()
                    );
                }
                if let Some(entity) = entities
                    .atom_outline_entities
                    .get(&interaction_atom)
                    .copied()
                {
                    write_mesh_entity!(
                        render_query,
                        entity,
                        Transform::default(),
                        false,
                        assets.atom_outline_material.clone()
                    );
                }
                continue;
            }
        };

        if radius.is_presentation_fallback() {
            diagnostics.fallback_radius_atom_count += 1;
        }
        let material = assets.atom_material(&mut materials, atomic_number);
        let transform =
            Transform::from_translation(center).with_scale(Vec3::splat(radius.radius_world));
        let atom_mesh = assets.atom_mesh.clone();
        let atom_component = AtomRender {
            atom: interaction_atom,
            atomic_number,
            radius_source: radius.source,
        };
        let entity = *entities
            .atom_entities
            .entry(interaction_atom)
            .or_insert_with(|| {
                commands
                    .spawn((
                        Mesh3d(atom_mesh.clone()),
                        MeshMaterial3d(material.clone()),
                        transform,
                        Visibility::Visible,
                        atom_component,
                    ))
                    .id()
            });
        write_mesh_entity!(render_query, entity, transform, true, material.clone());
        if let Ok(mut component) = atom_components.get_mut(entity) {
            *component = atom_component;
        }
        diagnostics.rendered_atom_count += 1;

        let selected = selected_atoms.contains(&interaction_atom);
        let outline_visual = selected_atom_outline_radius(radius.radius_world);
        let (outline_transform, outline_visible) = match outline_visual {
            Ok(outline_radius) => (
                Transform::from_translation(center).with_scale(Vec3::splat(outline_radius)),
                selected,
            ),
            Err(error) => {
                diagnostics.geometry_errors.push(tr_args(
                    "scene-render-atom-outline-radius-invalid",
                    &crate::i18n_args!(
                        "atom" => interaction_atom.raw().to_string(),
                        "error" => error.to_string(),
                    ),
                ));
                (Transform::default(), false)
            }
        };
        let outline_material = assets.atom_outline_material.clone();
        let outline_mesh = assets.atom_mesh.clone();
        let outline_component = SelectionOutlineRender {
            target: RenderedSelectionTarget::Atom(interaction_atom),
        };
        let outline_entity = *entities
            .atom_outline_entities
            .entry(interaction_atom)
            .or_insert_with(|| {
                commands
                    .spawn((
                        Mesh3d(outline_mesh.clone()),
                        MeshMaterial3d(outline_material.clone()),
                        outline_transform,
                        if outline_visible {
                            Visibility::Visible
                        } else {
                            Visibility::Hidden
                        },
                        outline_component,
                    ))
                    .id()
            });
        write_mesh_entity!(
            render_query,
            outline_entity,
            outline_transform,
            outline_visible,
            outline_material
        );
    }

    let connectivity_status = scene.connectivity_status();
    diagnostics.connectivity_status = Some(connectivity_status);
    let current_generation = CalculationGeneration(session.state().calculation_generation());
    let use_connectivity = settings.connectivity_policy.allows(
        connectivity_status,
        session.state().bond_analysis_mode(),
        current_generation,
    );
    diagnostics.stale_connectivity_in_use = use_connectivity
        && connectivity_cache_requires_stale_label(connectivity_status, current_generation);

    let hovered_hidden_bond = hover.as_deref().and_then(|hover| {
        hover.hit.and_then(|hit| {
            if hit.visibility == HitVisibility::HiddenBond {
                match hit.target {
                    HitTarget::Bond(bond) => Some(bond),
                    _ => None,
                }
            } else {
                None
            }
        })
    });
    let mut hidden_hover_visual = None;

    if use_connectivity {
        for bond in scene.derived_connectivity().bonds() {
            let interaction_bond = interaction_bond_id(bond.id());
            let first_interaction = interaction_atom_id(bond.endpoints().first());
            let second_interaction = interaction_atom_id(bond.endpoints().second());
            live_bonds.insert(interaction_bond);

            let positions = scene
                .atom(bond.endpoints().first())
                .zip(scene.atom(bond.endpoints().second()))
                .and_then(|(first, second)| {
                    atom_world_position(first.position())
                        .ok()
                        .zip(atom_world_position(second.position()).ok())
                });

            let Some((first, second)) = positions else {
                diagnostics.geometry_errors.push(tr_args(
                    "scene-render-bond-endpoint-geometry-unavailable",
                    &crate::i18n_args!("bond" => interaction_bond.raw().to_string()),
                ));
                if let Some(entity) = entities.bond_entities.get(&interaction_bond).copied() {
                    write_mesh_entity!(
                        render_query,
                        entity,
                        Transform::default(),
                        false,
                        assets.neutral_bond_material.clone()
                    );
                }
                if let Some(entity) = entities
                    .bond_outline_entities
                    .get(&interaction_bond)
                    .copied()
                {
                    write_mesh_entity!(
                        render_query,
                        entity,
                        Transform::default(),
                        false,
                        assets.bond_outline_material.clone()
                    );
                }
                continue;
            };

            if !settings.show_bonds && hovered_hidden_bond == Some(interaction_bond) {
                match bond_cylinder_transform(first, second, settings.hidden_bond_hit_radius_world)
                {
                    Ok(cue) => {
                        hidden_hover_visual = Some((
                            interaction_bond,
                            Transform {
                                translation: cue.midpoint,
                                rotation: cue.rotation,
                                scale: cue.scale,
                            },
                        ));
                    }
                    Err(error) => {
                        diagnostics.geometry_errors.push(tr_args(
                            "scene-render-hidden-bond-hover-geometry-invalid",
                            &crate::i18n_args!(
                                "bond" => interaction_bond.raw().to_string(),
                                "error" => error.to_string(),
                            ),
                        ));
                    }
                }
            }

            let base_visual =
                bond_cylinder_transform(first, second, settings.visible_bond_radius_world);
            let base = match base_visual {
                Ok(base) => base,
                Err(error) => {
                    diagnostics.geometry_errors.push(tr_args(
                        "scene-render-bond-cylinder-geometry-invalid",
                        &crate::i18n_args!(
                            "bond" => interaction_bond.raw().to_string(),
                            "error" => error.to_string(),
                        ),
                    ));
                    if let Some(entity) = entities.bond_entities.get(&interaction_bond).copied() {
                        write_mesh_entity!(
                            render_query,
                            entity,
                            Transform::default(),
                            false,
                            assets.neutral_bond_material.clone()
                        );
                    }
                    if let Some(entity) = entities
                        .bond_outline_entities
                        .get(&interaction_bond)
                        .copied()
                    {
                        write_mesh_entity!(
                            render_query,
                            entity,
                            Transform::default(),
                            false,
                            assets.bond_outline_material.clone()
                        );
                    }
                    continue;
                }
            };

            let material = assets.bond_material(&mut materials, bond.order(), settings.color_bonds);
            let transform = Transform {
                translation: base.midpoint,
                rotation: base.rotation,
                scale: base.scale,
            };
            let bond_mesh = assets.bond_mesh.clone();
            let bond_component = BondRender {
                bond: interaction_bond,
                first: first_interaction,
                second: second_interaction,
                mode: bond.mode(),
                order: bond.order(),
                confidence: bond.confidence(),
                provenance: bond.provenance().clone(),
            };
            let entity = *entities
                .bond_entities
                .entry(interaction_bond)
                .or_insert_with(|| {
                    commands
                        .spawn((
                            Mesh3d(bond_mesh.clone()),
                            MeshMaterial3d(material.clone()),
                            transform,
                            if settings.show_bonds {
                                Visibility::Visible
                            } else {
                                Visibility::Hidden
                            },
                            bond_component.clone(),
                        ))
                        .id()
                });
            write_mesh_entity!(
                render_query,
                entity,
                transform,
                settings.show_bonds,
                material
            );
            if let Ok(mut component) = bond_components.get_mut(entity) {
                *component = bond_component;
            }
            if settings.show_bonds {
                diagnostics.rendered_bond_count += 1;
            } else {
                diagnostics.hidden_bond_target_count += 1;
            }

            let selected = selected_bond == Some(interaction_bond);
            let outline_visual = selected_bond_outline_radius(settings.visible_bond_radius_world)
                .and_then(|outline_radius| bond_cylinder_transform(first, second, outline_radius));
            let (outline_transform, outline_visible) = match outline_visual {
                Ok(outline) => (
                    Transform {
                        translation: outline.midpoint,
                        rotation: outline.rotation,
                        scale: outline.scale,
                    },
                    selected,
                ),
                Err(error) => {
                    diagnostics.geometry_errors.push(tr_args(
                        "scene-render-bond-outline-geometry-invalid",
                        &crate::i18n_args!(
                            "bond" => interaction_bond.raw().to_string(),
                            "error" => error.to_string(),
                        ),
                    ));
                    (Transform::default(), false)
                }
            };
            let outline_material = assets.bond_outline_material.clone();
            let outline_mesh = assets.bond_mesh.clone();
            let outline_component = SelectionOutlineRender {
                target: RenderedSelectionTarget::Bond(interaction_bond),
            };
            let outline_entity = *entities
                .bond_outline_entities
                .entry(interaction_bond)
                .or_insert_with(|| {
                    commands
                        .spawn((
                            Mesh3d(outline_mesh.clone()),
                            MeshMaterial3d(outline_material.clone()),
                            outline_transform,
                            if outline_visible {
                                Visibility::Visible
                            } else {
                                Visibility::Hidden
                            },
                            outline_component,
                        ))
                        .id()
                });
            write_mesh_entity!(
                render_query,
                outline_entity,
                outline_transform,
                outline_visible,
                outline_material
            );
        }
    }

    if let Some((bond, transform)) = hidden_hover_visual {
        let mesh = assets.bond_mesh.clone();
        let material = assets.hidden_bond_hover_material.clone();
        let component = HiddenBondHoverRender { bond };
        let entity = *entities.hidden_bond_hover_entity.get_or_insert_with(|| {
            commands
                .spawn((
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(material.clone()),
                    transform,
                    Visibility::Visible,
                    component,
                ))
                .id()
        });
        write_mesh_entity!(render_query, entity, transform, true, material);
        if let Ok(mut component) = hidden_hover_components.get_mut(entity) {
            component.bond = bond;
        }
    } else {
        hide_if_present(
            &mut render_query,
            entities.hidden_bond_hover_entity,
            assets.hidden_bond_hover_material.clone(),
        );
    }

    despawn_stale(&mut commands, &mut entities.atom_entities, &live_atoms);
    despawn_stale(
        &mut commands,
        &mut entities.atom_outline_entities,
        &live_atoms,
    );
    despawn_stale(&mut commands, &mut entities.bond_entities, &live_bonds);
    despawn_stale(
        &mut commands,
        &mut entities.bond_outline_entities,
        &live_bonds,
    );

    sync_placement_visuals(
        &mut commands,
        &settings,
        &viewport,
        &mut assets,
        &mut entities,
        &mut diagnostics,
        &mut render_query,
        pending_placement.as_deref(),
    );
}

#[allow(clippy::too_many_arguments)]
fn sync_placement_visuals(
    commands: &mut Commands<'_, '_>,
    settings: &ViewportVisualSettings,
    viewport: &ViewportState,
    assets: &mut SceneRenderAssets,
    entities: &mut SceneRenderEntities,
    diagnostics: &mut SceneRenderDiagnostics,
    render_query: &mut Query<
        '_,
        '_,
        (
            &mut Transform,
            &mut Visibility,
            &mut MeshMaterial3d<StandardMaterial>,
        ),
    >,
    pending_placement: Option<&PendingAtomPlacement>,
) {
    let active_intersection = if viewport.placement().is_active() {
        viewport.placement().last_intersection()
    } else {
        None
    };

    let ghost_visual = pending_placement
        .filter(|pending| pending.viewport_placement_armed())
        .zip(active_intersection)
        .and_then(|(pending, intersection)| {
            match settings
                .atom_radius_policy
                .radius_for_atomic_number(u16::from(pending.form().atomic_number()))
            {
                Ok(radius) => Some((intersection.point, radius.radius_world)),
                Err(error) => {
                    diagnostics.geometry_errors.push(tr_args(
                        "scene-render-placement-ghost-radius-invalid",
                        &crate::i18n_args!("error" => error.to_string()),
                    ));
                    None
                }
            }
        });

    if let Some((point, radius)) = ghost_visual {
        let transform = Transform::from_translation(point).with_scale(Vec3::splat(radius));
        let mesh = assets.atom_mesh.clone();
        let material = assets.placement_ghost_material.clone();
        let entity = *entities.placement_ghost_entity.get_or_insert_with(|| {
            commands
                .spawn((
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(material.clone()),
                    transform,
                    Visibility::Visible,
                    PlacementGhost,
                ))
                .id()
        });
        write_mesh_entity!(render_query, entity, transform, true, material);
    } else {
        hide_if_present(
            render_query,
            entities.placement_ghost_entity,
            assets.placement_ghost_material.clone(),
        );
    }

    let marker_visual = pending_placement
        .filter(|pending| pending.viewport_placement_armed())
        .and(active_intersection)
        .and_then(|intersection| {
            viewport.placement().active_plane().map(|plane| {
                let rotation = Quat::from_rotation_arc(Vec3::Y, plane.normal);
                let translation =
                    intersection.point + plane.normal * PLACEMENT_MARKER_FORWARD_OFFSET_WORLD;
                Transform {
                    translation,
                    rotation,
                    scale: Vec3::new(
                        PLACEMENT_MARKER_RADIUS_WORLD,
                        PLACEMENT_MARKER_THICKNESS_WORLD,
                        PLACEMENT_MARKER_RADIUS_WORLD,
                    ),
                }
            })
        });

    if let Some(transform) = marker_visual {
        let mesh = assets.bond_mesh.clone();
        let material = assets.placement_marker_material.clone();
        let entity = *entities.placement_marker_entity.get_or_insert_with(|| {
            commands
                .spawn((
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(material.clone()),
                    transform,
                    Visibility::Visible,
                    PlacementPlaneMarker,
                ))
                .id()
        });
        write_mesh_entity!(render_query, entity, transform, true, material);
    } else {
        hide_if_present(
            render_query,
            entities.placement_marker_entity,
            assets.placement_marker_material.clone(),
        );
    }
}

/// Converts a placement-plane world point to the authoritative domain position.
///
/// The presentation conversion is fixed at one angstrom per world unit.  This
/// helper validates finiteness by constructing the domain unit type rather than
/// casting unchecked.
pub fn world_point_to_domain_position(point: Vec3) -> Result<Position, PlacementApplicationError> {
    let scale = f64::from(WORLD_UNITS_PER_ANGSTROM);
    Position::new(
        f64::from(point.x) / scale,
        f64::from(point.y) / scale,
        f64::from(point.z) / scale,
    )
    .map_err(PlacementApplicationError::InvalidPosition)
}

/// Errors while converting an accepted placement into an authoritative atom addition.
#[derive(Debug)]
pub enum PlacementApplicationError {
    /// Projected point could not be represented in domain angstroms.
    InvalidPosition(DomainError),
    /// Display-sphere placement validation rejected or could not evaluate the placement.
    DisplaySphereOverlap(PlacementOverlapCheckError),
    /// Atom form validation failed; all input remains in the form for correction.
    FormValidation(AddAtomValidationErrors),
    /// Tabulated mass data could not be used for Maxwell-Boltzmann sampling.
    InvalidIsotopeMass(QuantityError),
    /// Maxwell-Boltzmann sampling failed numerically.
    VelocitySampling(MaxwellSamplingError),
    /// Sampled velocity could not be represented in domain units.
    InvalidVelocity(DomainError),
    /// The authoritative scene rejected the fully validated command.
    DomainCommandRejected(DomainError),
}

impl core::fmt::Display for PlacementApplicationError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let text = match self {
            Self::InvalidPosition(error) => tr_args(
                "placement-application-invalid-position",
                &crate::i18n_args!("error" => error.to_string()),
            ),
            Self::DisplaySphereOverlap(error) => tr_args(
                "placement-application-overlap-check-failed",
                &crate::i18n_args!("error" => error.to_string()),
            ),
            Self::FormValidation(error) => tr_args(
                "placement-application-form-validation-failed",
                &crate::i18n_args!("error" => error.to_string()),
            ),
            Self::InvalidIsotopeMass(error) => tr_args(
                "placement-application-invalid-isotope-mass",
                &crate::i18n_args!("error" => error.to_string()),
            ),
            Self::VelocitySampling(error) => tr_args(
                "placement-application-velocity-sampling-failed",
                &crate::i18n_args!("error" => error.to_string()),
            ),
            Self::InvalidVelocity(error) => tr_args(
                "placement-application-invalid-velocity",
                &crate::i18n_args!("error" => error.to_string()),
            ),
            Self::DomainCommandRejected(error) => tr_args(
                "placement-application-command-rejected",
                &crate::i18n_args!("error" => error.to_string()),
            ),
        };
        formatter.write_str(&text)
    }
}

impl std::error::Error for PlacementApplicationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            // Conversion variants carry the inner error as their source, matching
            // the former #[from] source-chain semantics exactly.
            Self::DisplaySphereOverlap(error) => Some(error),
            Self::FormValidation(error) => Some(error),
            Self::VelocitySampling(error) => Some(error),
            Self::DomainCommandRejected(error) => Some(error),
            // Variants constructed through explicit map_err conversions never
            // exposed a source under the former thiserror derivation.
            Self::InvalidPosition(_) | Self::InvalidIsotopeMass(_) | Self::InvalidVelocity(_) => {
                None
            }
        }
    }
}

impl From<PlacementOverlapCheckError> for PlacementApplicationError {
    fn from(error: PlacementOverlapCheckError) -> Self {
        Self::DisplaySphereOverlap(error)
    }
}

impl From<AddAtomValidationErrors> for PlacementApplicationError {
    fn from(error: AddAtomValidationErrors) -> Self {
        Self::FormValidation(error)
    }
}

impl From<MaxwellSamplingError> for PlacementApplicationError {
    fn from(error: MaxwellSamplingError) -> Self {
        Self::VelocitySampling(error)
    }
}

impl From<DomainError> for PlacementApplicationError {
    fn from(error: DomainError) -> Self {
        Self::DomainCommandRejected(error)
    }
}

/// A validated placed atom command that has not yet been applied.
#[derive(Debug, Clone)]
pub struct PreparedPlacedAtom {
    addition: ValidatedAtomAddition,
    command: DomainCommand,
}

impl PreparedPlacedAtom {
    /// Fully validated atom addition data.
    pub const fn addition(&self) -> ValidatedAtomAddition {
        self.addition
    }

    /// Domain command that will be submitted through the authoritative scene.
    pub fn command(&self) -> &DomainCommand {
        &self.command
    }

    /// Backend-support status recorded in reference data.  This is currently
    /// `NotEvaluated` for every element and must be surfaced rather than hidden.
    pub const fn backend_support(&self) -> crate::data::BackendSupport {
        self.addition.backend_support()
    }
}

/// Validates a form at a dropped world position and samples the initial velocity.
///
/// Validation is performed twice against identical non-position input: first
/// with zero velocity to identify the validated isotope without consuming random
/// numbers for invalid input, then with the Maxwell-Boltzmann velocity sampled
/// from that isotope's tabulated neutral atomic mass at the binding initial
/// temperature.  Backend support is not inferred; it remains whatever the data
/// layer records (currently always `NotEvaluated`).
///
/// Successful preparation advances the session RNG because it really samples a
/// velocity.  Use [`finish_and_apply_placed_atom`] when the whole placement
/// should be transactional: that function restores the pre-sampling RNG state
/// if preparation or authoritative application fails.
pub fn prepare_placed_atom(
    form: &AddAtomForm,
    world_point: Vec3,
    session: &mut SessionState,
) -> Result<PreparedPlacedAtom, PlacementApplicationError> {
    let position = world_point_to_domain_position(world_point)?;
    // The shared transactional placement path enforces the same display-sphere
    // placement-only rule before any velocity sampling consumes RNG. The rule is
    // presentation geometry, not a scientific collision model.
    if let Some(overlap) = first_display_sphere_overlap(
        session.scene(),
        u16::from(form.atomic_number()),
        world_point,
        AtomDisplayRadiusPolicy::default(),
    )? {
        return Err(PlacementOverlapCheckError::Overlap(overlap).into());
    }
    let existing_total_electron_count = session.scene().electronic_state().total_electron_count();

    let provisional = form.finish(FinishContext::new(
        position,
        Velocity::zero(),
        existing_total_electron_count,
    ))?;
    let isotope_mass = AtomicMass::new(provisional.isotope().atomic_mass.mass_u)
        .map_err(PlacementApplicationError::InvalidIsotopeMass)?;
    let sampled = sample_initial_velocity_components(isotope_mass, session.rng_mut())?;
    let velocity = Velocity::new(sampled.x(), sampled.y(), sampled.z())
        .map_err(PlacementApplicationError::InvalidVelocity)?;

    let addition = form.finish(FinishContext::new(
        position,
        velocity,
        existing_total_electron_count,
    ))?;
    Ok(PreparedPlacedAtom {
        addition,
        command: addition.to_domain_command(),
    })
}

/// Successful application of a prepared atom placement.
#[derive(Debug)]
pub struct PlacedAtomApplication {
    addition: ValidatedAtomAddition,
    outcome: SessionEditOutcome<CommandOutcome>,
}

impl PlacedAtomApplication {
    /// Fully validated addition data.
    pub const fn addition(&self) -> ValidatedAtomAddition {
        self.addition
    }

    /// Session edit outcome, including calculation-invalidation bookkeeping.
    pub const fn outcome(&self) -> &SessionEditOutcome<CommandOutcome> {
        &self.outcome
    }

    /// Consumes the wrapper and returns the session edit outcome.
    pub fn into_outcome(self) -> SessionEditOutcome<CommandOutcome> {
        self.outcome
    }
}

/// Applies a prepared command only through the authoritative session edit path.
pub fn apply_prepared_placed_atom(
    prepared: &PreparedPlacedAtom,
    session: &mut SessionState,
) -> Result<PlacedAtomApplication, PlacementApplicationError> {
    let outcome = session.apply_command(prepared.command.clone())?;
    Ok(PlacedAtomApplication {
        addition: prepared.addition,
        outcome,
    })
}

/// Validates, prepares and applies one accepted world-space placement.
///
/// The placement is transactional with respect to the deterministic session RNG:
/// validation, sampling or authoritative-command failure restores the exact RNG
/// state observed before this call.  A successful placement intentionally keeps
/// the sampled velocity's RNG advancement as part of the session state.
pub fn finish_and_apply_placed_atom(
    form: &AddAtomForm,
    world_point: Vec3,
    session: &mut SessionState,
) -> Result<PlacedAtomApplication, PlacementApplicationError> {
    let rng_before_placement = session.rng_mut().clone();
    let result = prepare_placed_atom(form, world_point, session)
        .and_then(|prepared| apply_prepared_placed_atom(&prepared, session));
    if result.is_err() {
        *session.rng_mut() = rng_before_placement;
    }
    result
}

/// Applies a placement effect when it represents an accepted drop.
///
/// `GhostMoved`, `GhostHidden`, cancellation and ignored effects produce
/// `Ok(None)` and do not touch authoritative state.  Only
/// [`PlacementEffect::Placed`] is converted into a form finish and authoritative
/// `SessionState::apply_command` call.
pub fn apply_placement_effect(
    effect: PlacementEffect,
    form: &AddAtomForm,
    session: &mut SessionState,
) -> Result<Option<PlacedAtomApplication>, PlacementApplicationError> {
    match effect {
        PlacementEffect::Placed { point, .. } => {
            finish_and_apply_placed_atom(form, point, session).map(Some)
        }
        PlacementEffect::Ignored
        | PlacementEffect::GhostHidden
        | PlacementEffect::GhostMoved { .. }
        | PlacementEffect::Cancelled { .. } => Ok(None),
    }
}

fn cancel_armed_pending_placement(
    commands: &mut Commands<'_, '_>,
    viewport: &mut ViewportState,
    diagnostics: &mut PlacementBridgeDiagnostics,
    notice: impl Into<String>,
) {
    if viewport.placement().is_active() {
        let effect = viewport.cancel_placement();
        diagnostics.last_effect = Some(format!("{effect:?}"));
    }
    diagnostics.last_notice = Some(notice.into());
    commands.remove_resource::<PendingAtomPlacement>();
}

/// Drives an armed [`PendingAtomPlacement`] drag through the shared placement machine.
///
/// This system is the missing Bevy adapter between UI-produced placement payloads
/// and backend-independent placement mathematics.  It converts the current pointer
/// sample to a camera ray, begins placement only inside the viewport, moves or drops
/// the active placement, and applies an accepted drop through
/// [`apply_placement_effect`].  It deliberately uses egui pointer-over-area rather
/// than pointer capture for placement gating: a drag that begins in an egui panel
/// remains captured by that panel, but must become placeable once the pointer leaves
/// the panel and enters the viewport.
///
/// Validation or authoritative-command failure disarms viewport placement while
/// retaining [`PendingAtomPlacement`] so detailed-add UI can preserve user input for
/// correction.  Successful placement, cancellation, release before entering the
/// viewport, and pointer/camera/window loss remove the armed payload.  No fallback
/// atom, zero velocity, or fabricated backend capability is ever created here.
#[allow(clippy::too_many_arguments)]
pub fn drive_atom_placement_system(
    mut commands: Commands,
    mut cancellations: MessageReader<ViewportPlacementCancelled>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    pointer: Res<ViewportPointer>,
    viewport_rect: Res<ViewportRect>,
    egui_wants_input: Option<Res<EguiWantsInput>>,
    cameras: Query<(&Camera, &GlobalTransform), With<ViewportCamera>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut session: ResMut<PresentationSession>,
    settings: Res<ViewportVisualSettings>,
    mut viewport: ResMut<ViewportState>,
    pending_placement: Option<ResMut<PendingAtomPlacement>>,
    mut diagnostics: ResMut<PlacementBridgeDiagnostics>,
) {
    let cancellation_reasons: Vec<_> = cancellations
        .read()
        .map(|cancellation| cancellation.reason)
        .collect();
    if !cancellation_reasons.is_empty() {
        if viewport.placement().is_active() {
            let effect = viewport.cancel_placement();
            diagnostics.last_effect = Some(format!("{effect:?}"));
        }
        if pending_placement.is_some() {
            diagnostics.last_notice = Some(tr_args(
                "scene-render-placement-payload-removed",
                &crate::i18n_args!("reasons" => format!("{cancellation_reasons:?}")),
            ));
            commands.remove_resource::<PendingAtomPlacement>();
        }
        return;
    }

    let Some(mut pending) = pending_placement else {
        if viewport.placement().is_active() {
            let effect = viewport.cancel_placement();
            diagnostics.last_effect = Some(format!("{effect:?}"));
            diagnostics.last_notice = Some(tr(
                "presentation-orphaned-viewport-placement-cancelled-because-no-atom-payload-exists",
            ));
        }
        return;
    };
    if !pending.viewport_placement_armed() {
        return;
    }

    if keys.just_pressed(KeyCode::Escape) {
        cancel_armed_pending_placement(
            &mut commands,
            &mut viewport,
            &mut diagnostics,
            tr("presentation-atom-placement-cancelled-by-escape"),
        );
        return;
    }

    let pressed = mouse_buttons.pressed(MouseButton::Left);
    let released = mouse_buttons.just_released(MouseButton::Left);
    let placement_active = viewport.placement().is_active();

    if !pressed && !released {
        cancel_armed_pending_placement(
            &mut commands,
            &mut viewport,
            &mut diagnostics,
            if placement_active {
                tr("presentation-atom-placement-cancelled-because-the-drag-button-was-lost")
            } else {
                tr("presentation-atom-drag-ended-before-entering-the-viewport")
            },
        );
        return;
    }
    if released && !placement_active {
        commands.remove_resource::<PendingAtomPlacement>();
        diagnostics.last_notice = Some(tr(
            "presentation-atom-drag-was-released-before-viewport-placement-began",
        ));
        return;
    }

    let Some(position) = pointer.physical_position() else {
        cancel_armed_pending_placement(
            &mut commands,
            &mut viewport,
            &mut diagnostics,
            tr("presentation-atom-placement-cancelled-after-pointer-loss"),
        );
        return;
    };
    let Ok((camera, camera_transform)) = cameras.single() else {
        diagnostics.last_error = Some(tr(
            "presentation-expected-exactly-one-viewport-camera-for-atom-placement",
        ));
        cancel_armed_pending_placement(
            &mut commands,
            &mut viewport,
            &mut diagnostics,
            tr(
                "presentation-atom-placement-cancelled-because-no-unique-viewport-camera-is-available",
            ),
        );
        return;
    };
    let Ok(window) = windows.single() else {
        diagnostics.last_error = Some(tr(
            "presentation-expected-exactly-one-primary-window-for-atom-placement",
        ));
        cancel_armed_pending_placement(
            &mut commands,
            &mut viewport,
            &mut diagnostics,
            tr(
                "presentation-atom-placement-cancelled-because-no-unique-primary-window-is-available",
            ),
        );
        return;
    };
    let ray = match interaction_ray_from_physical_window_position(
        camera,
        camera_transform,
        position,
        window.scale_factor(),
    ) {
        Ok(ray) => ray,
        Err(error) => {
            diagnostics.last_error = Some(error.to_string());
            cancel_armed_pending_placement(
                &mut commands,
                &mut viewport,
                &mut diagnostics,
                tr("presentation-atom-placement-cancelled-because-the-pointer-ray-is-invalid"),
            );
            return;
        }
    };

    let ui_over_area = egui_pointer_over_area(egui_wants_input.as_deref());
    let gate = input_gate_for_pointer(ui_over_area, Some(position), *viewport_rect);

    let mut begin_context = None;
    if pressed && !placement_active {
        let scene = session.scene();
        let active_mode = session.state().bond_analysis_mode();
        let current_generation = CalculationGeneration(session.state().calculation_generation());
        begin_context = Some(
            scene_interaction_graph(
                scene,
                settings.connectivity_policy,
                active_mode,
                current_generation,
            )
            .map_err(|error| error.to_string())
            .and_then(|graph| {
                interaction_atom_positions(scene)
                    .map(|positions| (graph, positions))
                    .map_err(|error| error.to_string())
            }),
        );
    }

    let effect = if released {
        viewport.drop_placement(position, ray, gate)
    } else if placement_active {
        viewport.move_placement(position, ray, gate)
    } else {
        match begin_context.expect("begin context is computed for inactive pressed placement") {
            Ok((graph, atom_positions)) => {
                viewport.begin_placement_at_focus(position, ray, &graph, &atom_positions, gate)
            }
            Err(error) => {
                diagnostics.last_error = Some(error);
                cancel_armed_pending_placement(
                    &mut commands,
                    &mut viewport,
                    &mut diagnostics,
                    tr(
                        "presentation-atom-placement-cancelled-because-scene-interaction-geometry-is-invalid",
                    ),
                );
                return;
            }
        }
    };
    diagnostics.last_effect = Some(format!("{effect:?}"));

    match effect {
        PlacementEffect::Placed { .. } => {
            match apply_placement_effect(effect, pending.form(), session.state_mut()) {
                Ok(Some(_application)) => {
                    diagnostics.last_error = None;
                    diagnostics.last_notice = Some(tr(
                        "presentation-atom-placement-applied-through-the-authoritative-session",
                    ));
                    commands.remove_resource::<PendingAtomPlacement>();
                }
                Ok(None) => {
                    diagnostics.last_error = Some(tr(
                        "presentation-placement-effect-was-accepted-but-produced-no-atom-application",
                    ));
                    pending.disarm_viewport_placement();
                }
                Err(error) => {
                    diagnostics.last_error = Some(error.to_string());
                    diagnostics.last_notice = Some(
                        tr("presentation-atom-placement-input-retained-for-correction-after-failed-application")
                            .to_owned(),
                    );
                    pending.disarm_viewport_placement();
                }
            }
        }
        PlacementEffect::Cancelled { reason } => {
            diagnostics.last_notice = Some(tr_args(
                "scene-render-atom-placement-cancelled",
                &crate::i18n_args!("reason" => format!("{reason:?}")),
            ));
            commands.remove_resource::<PendingAtomPlacement>();
        }
        PlacementEffect::Ignored
        | PlacementEffect::GhostHidden
        | PlacementEffect::GhostMoved { .. } => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::ReferenceDataLookup;
    use crate::domain::{
        AnalysisProvenance, AtomSpec, BondAnalysisMode, BondEndpoints, CalculationGeneration,
        DomainCommand, MultiplicitySelection, NuclearSpecies, Position,
        QuantumBondOrderObservation, Velocity,
    };
    use crate::interaction::{PlacementCancelReason, PointerModifiers, ResolvedHit};

    fn add_hydrogen(session: &mut SessionState, x: f64) {
        let species = NuclearSpecies::new(1, 0).expect("valid hydrogen species");
        let position = Position::new(x, 0.0, 0.0).expect("finite test position");
        let spec = AtomSpec::neutral(species, position, Velocity::zero());
        session
            .apply_command(DomainCommand::add_atom(
                spec,
                MultiplicitySelection::AutomaticLowestValid,
            ))
            .expect("hydrogen addition is valid");
    }

    fn session_with_distance_bond() -> (SessionState, InteractionBondId) {
        let mut session = SessionState::new(7);
        let _ = session.set_bond_analysis_mode(BondAnalysisMode::DistanceFallback);
        add_hydrogen(&mut session, 0.0);
        add_hydrogen(&mut session, 0.5);
        let generation = CalculationGeneration(session.calculation_generation());
        session
            .update_distance_connectivity(
                &ReferenceDataLookup,
                generation,
                AnalysisProvenance::distance_thresholds("scene-render unit-test sourced data use")
                    .expect("valid provenance"),
            )
            .expect("close hydrogens form a distance fallback cache bond");
        let domain_bond = session
            .scene()
            .derived_connectivity()
            .bonds()
            .next()
            .expect("one derived bond")
            .id();
        (session, interaction_bond_id(domain_bond))
    }

    fn session_with_quantum_bond(order_value: f64) -> (SessionState, InteractionBondId) {
        let mut session = SessionState::new(9);
        let _ = session.set_bond_analysis_mode(BondAnalysisMode::Quantum);
        add_hydrogen(&mut session, 0.0);
        add_hydrogen(&mut session, 0.5);
        let (first, second) = {
            let mut atoms = session.scene().atoms().map(|atom| atom.id());
            (
                atoms.next().expect("first test atom"),
                atoms.next().expect("second test atom"),
            )
        };
        let endpoints = BondEndpoints::new(first, second).expect("distinct endpoints");
        let provenance = AnalysisProvenance::quantum_backend(
            "scene-render-test-backend",
            "test-version",
            "test-method",
        )
        .expect("valid quantum test provenance");
        let generation = CalculationGeneration(session.calculation_generation());
        session
            .update_quantum_connectivity(
                vec![QuantumBondOrderObservation {
                    endpoints,
                    order: BondOrder::new(order_value).expect("valid test bond order"),
                    confidence: AnalysisConfidence::Unknown,
                }],
                generation,
                provenance,
            )
            .expect("quantum test observation updates connectivity");
        let domain_bond = session
            .scene()
            .derived_connectivity()
            .bonds()
            .next()
            .expect("one quantum derived bond")
            .id();
        (session, interaction_bond_id(domain_bond))
    }

    fn render_test_world(session: SessionState) -> World {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        world.insert_resource(Assets::<StandardMaterial>::default());
        world.insert_resource(PresentationSession::new(session));
        world.init_resource::<ViewportVisualSettings>();
        world.init_resource::<ViewportState>();
        world.init_resource::<SceneRenderEntities>();
        world.init_resource::<SceneRenderDiagnostics>();
        world
    }

    fn run_render_systems(world: &mut World) {
        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                setup_scene_render_assets_system,
                sync_scene_rendering_system,
            )
                .chain(),
        );
        schedule.run(world);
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

    fn placement_test_world(session: SessionState) -> World {
        let mut world = render_test_world(session);
        world.init_resource::<ButtonInput<MouseButton>>();
        world.init_resource::<ButtonInput<KeyCode>>();
        world.init_resource::<ViewportPointer>();
        world.init_resource::<ViewportRect>();
        world.init_resource::<Messages<ViewportPlacementCancelled>>();
        world.init_resource::<PlacementBridgeDiagnostics>();

        let rig = world.resource::<ViewportState>().camera_rig();
        let basis = rig.basis();
        let transform =
            Transform::from_translation(basis.position).looking_at(rig.target(), basis.up);
        let global_transform = GlobalTransform::from(transform);
        world.spawn((
            headless_camera(800, 600),
            transform,
            global_transform,
            ViewportCamera,
        ));
        world.spawn((Window::default(), PrimaryWindow));
        world
            .resource_mut::<ViewportRect>()
            .set_physical_rect(Vec2::ZERO, Vec2::new(800.0, 600.0));
        world
            .resource_mut::<ViewportPointer>()
            .set_physical_position(Some(Vec2::new(400.0, 300.0)));
        world.insert_resource(PendingAtomPlacement::new(AddAtomForm::quick_add(
            element_by_number(1).expect("hydrogen is tabulated"),
        )));
        world
    }

    fn run_placement_driver(world: &mut World) {
        let mut schedule = Schedule::default();
        schedule.add_systems(drive_atom_placement_system);
        schedule.run(world);
    }

    #[test]
    fn world_point_conversion_is_one_angstrom_per_world_unit() {
        let position = world_point_to_domain_position(Vec3::new(1.5, -2.0, 0.25))
            .expect("finite point converts");
        assert_eq!(position.x().value(), 1.5);
        assert_eq!(position.y().value(), -2.0);
        assert_eq!(position.z().value(), 0.25);
    }

    #[test]
    fn world_point_conversion_rejects_non_finite() {
        assert!(
            world_point_to_domain_position(Vec3::new(f32::NAN, 0.0, 0.0)).is_err(),
            "non-finite render geometry must not enter authoritative positions"
        );
    }

    #[test]
    fn bond_order_material_selection_is_bounded_neutral_without_order_and_band_reused() {
        let mut materials = Assets::<StandardMaterial>::default();
        let neutral = materials.add(StandardMaterial {
            base_color: Color::srgb_u8(150, 150, 150),
            ..Default::default()
        });
        let mut cache = BTreeMap::new();
        let low = BondOrder::new(0.30).expect("valid low test order");
        let same_band = BondOrder::new(0.31).expect("valid same-band test order");
        let high = BondOrder::new(3.0).expect("valid high test order");

        let disabled = bond_order_material(&mut materials, &mut cache, &neutral, Some(low), false);
        assert_eq!(disabled, neutral);
        let orderless = bond_order_material(&mut materials, &mut cache, &neutral, None, true);
        assert_eq!(orderless, neutral);
        assert!(cache.is_empty());

        let low_material =
            bond_order_material(&mut materials, &mut cache, &neutral, Some(low), true);
        assert_ne!(low_material, neutral);
        let reused =
            bond_order_material(&mut materials, &mut cache, &neutral, Some(same_band), true);
        assert_eq!(
            reused, low_material,
            "orders in the same fixed display band must reuse one material"
        );
        let high_material =
            bond_order_material(&mut materials, &mut cache, &neutral, Some(high), true);
        assert_ne!(high_material, low_material);
        assert_eq!(cache.len(), 2);

        let expected_low = bond_order_color_rgb(low);
        let expected_high = bond_order_color_rgb(high);
        assert_eq!(
            materials
                .get(&low_material)
                .expect("low material")
                .base_color,
            Color::srgb_u8(expected_low[0], expected_low[1], expected_low[2])
        );
        assert_eq!(
            materials
                .get(&high_material)
                .expect("high material")
                .base_color,
            Color::srgb_u8(expected_high[0], expected_high[1], expected_high[2])
        );
    }

    #[test]
    fn rendered_quantum_bond_uses_order_material_and_carries_exact_order_metadata() {
        let (session, bond) = session_with_quantum_bond(2.0);
        let mut world = render_test_world(session);
        world.resource_mut::<ViewportVisualSettings>().color_bonds = true;

        run_render_systems(&mut world);
        run_render_systems(&mut world);

        let entity = world
            .resource::<SceneRenderEntities>()
            .bond_entity(bond)
            .expect("current quantum connectivity creates a stable bond entity");
        let component = world
            .get::<BondRender>(entity)
            .expect("bond entity carries render metadata");
        assert_eq!(
            component.order,
            Some(BondOrder::new(2.0).expect("valid test order"))
        );
        let material_handle = world
            .get::<MeshMaterial3d<StandardMaterial>>(entity)
            .expect("bond entity has a material")
            .0
            .clone();
        let expected = bond_order_color_rgb(BondOrder::new(2.0).expect("valid test order"));
        assert_eq!(
            world
                .resource::<Assets<StandardMaterial>>()
                .get(&material_handle)
                .expect("render material asset")
                .base_color,
            Color::srgb_u8(expected[0], expected[1], expected[2])
        );
        assert_ne!(
            material_handle,
            world.resource::<SceneRenderAssets>().neutral_bond_material,
            "enabled order coloring must not use the neutral material for a quantum order"
        );

        world.resource_mut::<ViewportVisualSettings>().color_bonds = false;
        run_render_systems(&mut world);
        run_render_systems(&mut world);
        let neutral_handle = world
            .get::<MeshMaterial3d<StandardMaterial>>(entity)
            .expect("bond entity still has a material")
            .0
            .clone();
        assert_eq!(
            neutral_handle,
            world.resource::<SceneRenderAssets>().neutral_bond_material,
            "disabling the preference returns the existing stable entity to the neutral material"
        );
    }

    #[test]
    fn distance_fallback_remains_neutral_even_when_order_coloring_is_enabled() {
        let (session, bond) = session_with_distance_bond();
        let mut world = render_test_world(session);
        world.resource_mut::<ViewportVisualSettings>().color_bonds = true;

        run_render_systems(&mut world);
        run_render_systems(&mut world);

        let entity = world
            .resource::<SceneRenderEntities>()
            .bond_entity(bond)
            .expect("current distance connectivity creates a stable bond entity");
        assert_eq!(
            world
                .get::<BondRender>(entity)
                .expect("bond entity carries render metadata")
                .order,
            None,
            "distance fallback must not invent a quantum bond order"
        );
        let material_handle = world
            .get::<MeshMaterial3d<StandardMaterial>>(entity)
            .expect("bond entity has a material")
            .0
            .clone();
        assert_eq!(
            material_handle,
            world.resource::<SceneRenderAssets>().neutral_bond_material,
            "distance fallback has no order and therefore remains neutral"
        );
    }

    #[test]
    fn sync_spawns_one_stable_entity_per_atom() {
        let mut session = SessionState::new(5);
        add_hydrogen(&mut session, 0.0);
        add_hydrogen(&mut session, 3.0);
        let mut world = render_test_world(session);

        run_render_systems(&mut world);
        run_render_systems(&mut world);

        let entities = world.resource::<SceneRenderEntities>();
        assert_eq!(entities.atom_entity_count(), 2);
        let diagnostics = world.resource::<SceneRenderDiagnostics>();
        assert_eq!(diagnostics.rendered_atom_count, 2);
        assert!(
            diagnostics.geometry_errors.is_empty(),
            "small finite hydrogen geometry is representable: {:?}",
            diagnostics.geometry_errors
        );
    }

    #[test]
    fn sync_despawns_entities_when_atoms_disappear() {
        let mut session = SessionState::new(5);
        add_hydrogen(&mut session, 0.0);
        let mut world = render_test_world(session);
        run_render_systems(&mut world);
        run_render_systems(&mut world);
        assert_eq!(
            world.resource::<SceneRenderEntities>().atom_entity_count(),
            1
        );

        world
            .resource_mut::<PresentationSession>()
            .state_mut()
            .undo()
            .expect("undo of the only edit is valid");
        run_render_systems(&mut world);
        run_render_systems(&mut world);

        assert_eq!(
            world.resource::<SceneRenderEntities>().atom_entity_count(),
            0,
            "stable-ID synchronization despawns removed atoms"
        );
        assert_eq!(
            world
                .resource::<SceneRenderDiagnostics>()
                .rendered_atom_count,
            0
        );
    }

    #[test]
    fn placement_effects_other_than_placed_do_not_edit_authoritative_state() {
        let mut session = SessionState::new(5);
        let form = AddAtomForm::quick_add(element_by_number(1).expect("hydrogen is tabulated"));
        for effect in [PlacementEffect::Ignored, PlacementEffect::GhostHidden] {
            let result = apply_placement_effect(effect, &form, &mut session)
                .expect("non-placement effects are not errors");
            assert!(result.is_none());
        }
        assert_eq!(session.scene().atom_count(), 0);
    }

    #[test]
    fn accepted_drop_applies_one_authoritative_atom() {
        let mut session = SessionState::new(5);
        let form = AddAtomForm::quick_add(element_by_number(1).expect("hydrogen is tabulated"));
        let application = finish_and_apply_placed_atom(&form, Vec3::ZERO, &mut session)
            .expect("valid quick-add hydrogen placement applies");
        assert_eq!(session.scene().atom_count(), 1);
        assert!(
            matches!(
                application.addition().backend_support(),
                crate::data::BackendSupport::NotEvaluated { .. }
            ),
            "backend support remains unevaluated rather than inferred"
        );
        let atom = session.scene().atoms().next().expect("one atom");
        let position = atom.position();
        assert_eq!(position.x().value(), 0.0);
        assert_eq!(position.y().value(), 0.0);
        assert_eq!(position.z().value(), 0.0);
    }

    #[test]
    fn overlapping_transactional_placement_restores_rng_and_leaves_scene_unchanged() {
        let mut session = SessionState::new(5);
        add_hydrogen(&mut session, 0.0);
        let scene_before = session.scene().clone();
        let rng_before = session.rng_mut().clone();
        let form = AddAtomForm::quick_add(element_by_number(1).expect("hydrogen is tabulated"));

        let error = finish_and_apply_placed_atom(&form, Vec3::ZERO, &mut session)
            .expect_err("the coincident display spheres must reject placement");

        assert!(matches!(
            error,
            PlacementApplicationError::DisplaySphereOverlap(PlacementOverlapCheckError::Overlap(_))
        ));
        assert_eq!(session.scene(), &scene_before);
        assert_eq!(*session.rng_mut(), rng_before);
    }

    #[test]
    fn localized_placement_application_errors_preserve_exact_default_english_wording() {
        assert_eq!(
            PlacementApplicationError::InvalidPosition(DomainError::NonFinite {
                field: "x coordinate",
            })
            .to_string(),
            "placed point cannot be represented in angstroms: x coordinate must be finite"
        );
        assert_eq!(
            PlacementApplicationError::DisplaySphereOverlap(
                PlacementOverlapCheckError::NonFiniteCandidateCenter,
            )
            .to_string(),
            "display-sphere placement validation failed: candidate placement center is not finite"
        );
        assert_eq!(
            PlacementApplicationError::InvalidIsotopeMass(QuantityError::NonPositive).to_string(),
            "tabulated isotope mass cannot be used for initial-velocity sampling: value must be positive"
        );
        assert_eq!(
            PlacementApplicationError::VelocitySampling(
                MaxwellSamplingError::NonFiniteVelocityComponent,
            )
            .to_string(),
            "initial-velocity sampling failed: sampled Maxwell-Boltzmann velocity component is not finite"
        );
        assert_eq!(
            PlacementApplicationError::InvalidVelocity(DomainError::NonFinite {
                field: "velocity x",
            })
            .to_string(),
            "sampled initial velocity cannot be represented in Å/fs: velocity x must be finite"
        );
        assert_eq!(
            PlacementApplicationError::DomainCommandRejected(DomainError::NonFinite {
                field: "position",
            })
            .to_string(),
            "authoritative scene rejected the atom addition: position must be finite"
        );
    }

    #[test]
    fn localized_form_validation_wrapper_preserves_exact_default_english_composition() {
        let mut form =
            AddAtomForm::detailed_add(element_by_number(1).expect("hydrogen is tabulated"));
        form.set_electron_count_text("not-a-number");
        let inner = form.validation_errors(0);
        assert!(
            inner.has_errors(),
            "the test input must actually produce validation errors"
        );
        let error = PlacementApplicationError::FormValidation(inner.clone());
        assert_eq!(
            error.to_string(),
            format!("atom form validation failed: {inner}"),
            "the wrapper composes its fixed prefix with the inner validation report"
        );
    }

    #[test]
    fn placement_application_error_source_chains_match_former_thiserror_semantics() {
        use std::error::Error as _;
        // Former #[from] variants expose the inner error as their source.
        assert!(
            PlacementApplicationError::DisplaySphereOverlap(
                PlacementOverlapCheckError::NonFiniteCandidateCenter,
            )
            .source()
            .is_some()
        );
        assert!(
            PlacementApplicationError::VelocitySampling(
                MaxwellSamplingError::NonFiniteVelocityComponent,
            )
            .source()
            .is_some()
        );
        assert!(
            PlacementApplicationError::DomainCommandRejected(DomainError::NonFinite {
                field: "position",
            })
            .source()
            .is_some()
        );
        // Explicitly converted variants never exposed a source.
        assert!(
            PlacementApplicationError::InvalidPosition(DomainError::NonFinite { field: "x" })
                .source()
                .is_none()
        );
        assert!(
            PlacementApplicationError::InvalidIsotopeMass(QuantityError::NonPositive)
                .source()
                .is_none()
        );
        assert!(
            PlacementApplicationError::InvalidVelocity(DomainError::NonFinite { field: "x" })
                .source()
                .is_none()
        );
    }

    #[test]
    fn hidden_bond_hover_cue_tracks_hidden_fallback_hover() {
        let (session, bond) = session_with_distance_bond();
        let mut world = render_test_world(session);
        world.resource_mut::<ViewportVisualSettings>().show_bonds = false;
        world.insert_resource(ViewportHoverState {
            position_physical: Some(Vec2::new(400.0, 300.0)),
            hit: Some(ResolvedHit {
                target: HitTarget::Bond(bond),
                distance: 1.0,
                visibility: HitVisibility::HiddenBond,
            }),
            ordered_hits: Vec::new(),
        });

        run_render_systems(&mut world);
        run_render_systems(&mut world);

        let entity = world
            .resource::<SceneRenderEntities>()
            .hidden_bond_hover_entity()
            .expect("hidden-bond hover cue entity exists");
        assert_eq!(
            world.get::<Visibility>(entity).cloned(),
            Some(Visibility::Visible),
            "the hovered hidden bond receives a translucent geometric cue"
        );
        assert_eq!(
            world
                .get::<HiddenBondHoverRender>(entity)
                .map(|cue| cue.bond),
            Some(bond)
        );

        world.resource_mut::<ViewportHoverState>().hit = None;
        run_render_systems(&mut world);
        assert_eq!(
            world.get::<Visibility>(entity).cloned(),
            Some(Visibility::Hidden),
            "the cue disappears when hover no longer resolves to a hidden bond"
        );
    }

    #[test]
    fn invalid_bond_endpoint_hides_base_and_selection_outline() {
        let (session, bond) = session_with_distance_bond();
        let mut world = render_test_world(session);
        world
            .resource_mut::<ViewportVisualSettings>()
            .connectivity_policy =
            crate::presentation::viewport_state::ConnectivityUsePolicy::IncludeStale;
        let graph = {
            let session = world.resource::<PresentationSession>();
            scene_interaction_graph(
                session.scene(),
                crate::presentation::viewport_state::ConnectivityUsePolicy::IncludeStale,
                session.state().bond_analysis_mode(),
                CalculationGeneration(session.state().calculation_generation()),
            )
            .expect("initial close-hydrogen graph should be valid")
        };
        let focus_transition = world.resource_mut::<ViewportState>().apply_click_focus(
            Some(HitTarget::Bond(bond)),
            PointerModifiers::CTRL,
            &graph,
        );
        assert_eq!(
            focus_transition.current,
            Focus::Bond(bond),
            "Ctrl-click on a current graph bond must establish the test's selected-bond focus"
        );

        run_render_systems(&mut world);
        run_render_systems(&mut world);
        let entities = world.resource::<SceneRenderEntities>();
        let base_entity = entities
            .bond_entity(bond)
            .expect("current connectivity creates a stable bond entity");
        let outline_entity = entities
            .bond_outline_entities
            .get(&bond)
            .copied()
            .expect("selected bond has an outline entity");
        assert_eq!(
            world.get::<Visibility>(base_entity).cloned(),
            Some(Visibility::Visible),
            "valid current connectivity starts with a visible base bond mesh"
        );
        assert_eq!(
            world.get::<Visibility>(outline_entity).cloned(),
            Some(Visibility::Visible),
            "valid selected-bond geometry starts with a visible outline"
        );
        assert!(
            !world
                .resource::<SceneRenderDiagnostics>()
                .stale_connectivity_in_use,
            "the freshly generated cache begins as current rather than stale"
        );

        let atom = world
            .resource::<PresentationSession>()
            .scene()
            .atoms()
            .next()
            .expect("test scene has atoms")
            .id();
        let unrepresentable = Position::new(1.0e300, 0.0, 0.0)
            .expect("finite f64 position is valid authoritative input");
        world
            .resource_mut::<PresentationSession>()
            .state_mut()
            .apply_command(DomainCommand::move_atom(atom, unrepresentable))
            .expect("moving to a finite but f32-unrepresentable position is authoritative");
        run_render_systems(&mut world);
        run_render_systems(&mut world);

        let entities = world.resource::<SceneRenderEntities>();
        assert_eq!(
            entities.bond_entity(bond),
            Some(base_entity),
            "IncludeStale retains the stable render entity for diagnostic continuity"
        );
        assert_eq!(
            world.get::<Visibility>(base_entity).cloned(),
            Some(Visibility::Hidden),
            "invalid endpoint geometry hides the base bond mesh"
        );
        assert_eq!(
            world.get::<Visibility>(outline_entity).cloned(),
            Some(Visibility::Hidden),
            "invalid endpoint geometry must also hide a previously visible outline"
        );
        let diagnostics = world.resource::<SceneRenderDiagnostics>();
        assert!(
            diagnostics.stale_connectivity_in_use,
            "the deliberately reused post-edit cache is labeled stale rather than current"
        );
        assert!(
            !diagnostics.geometry_errors.is_empty(),
            "the endpoint conversion failure is surfaced in diagnostics"
        );
    }

    #[test]
    fn current_only_policy_does_not_present_stale_connectivity_as_current() {
        let (session, bond) = session_with_distance_bond();
        let mut world = render_test_world(session);

        run_render_systems(&mut world);
        run_render_systems(&mut world);
        let base_entity = world
            .resource::<SceneRenderEntities>()
            .bond_entity(bond)
            .expect("current connectivity creates a stable bond entity");
        assert_eq!(
            world.get::<Visibility>(base_entity).cloned(),
            Some(Visibility::Visible),
            "the freshly generated current cache starts visible"
        );
        assert!(
            !world
                .resource::<SceneRenderDiagnostics>()
                .stale_connectivity_in_use,
            "the freshly generated cache is not stale before the edit"
        );

        let atom = world
            .resource::<PresentationSession>()
            .scene()
            .atoms()
            .next()
            .expect("test scene has atoms")
            .id();
        let moved = Position::new(2.0, 0.0, 0.0).expect("finite test position");
        world
            .resource_mut::<PresentationSession>()
            .state_mut()
            .apply_command(DomainCommand::move_atom(atom, moved))
            .expect("moving an atom is a valid authoritative edit");
        run_render_systems(&mut world);
        run_render_systems(&mut world);

        assert!(
            world
                .resource::<SceneRenderEntities>()
                .bond_entity(bond)
                .is_none(),
            "CurrentOnly drops connectivity entities after the cache becomes structurally stale"
        );
        assert!(
            world.get::<Visibility>(base_entity).is_none(),
            "the despawned stale-cache entity cannot remain visible as current connectivity"
        );
        let diagnostics = world.resource::<SceneRenderDiagnostics>();
        assert_eq!(
            diagnostics.rendered_bond_count, 0,
            "stale connectivity is omitted rather than counted as rendered current geometry"
        );
        assert!(
            !diagnostics.stale_connectivity_in_use,
            "CurrentOnly does not use stale connectivity at all"
        );
    }

    #[test]
    fn placement_visuals_require_an_armed_pending_payload() {
        let mut world = placement_test_world(SessionState::new(41));
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        run_placement_driver(&mut world);
        assert!(
            world.resource::<ViewportState>().placement().is_active(),
            "test setup must activate shared viewport placement"
        );

        run_render_systems(&mut world);
        run_render_systems(&mut world);
        let entities = world.resource::<SceneRenderEntities>();
        let ghost_entity = entities
            .placement_ghost_entity
            .expect("armed placement creates a ghost entity");
        let marker_entity = entities
            .placement_marker_entity
            .expect("armed placement creates a plane-marker entity");
        assert_eq!(
            world.get::<Visibility>(ghost_entity).cloned(),
            Some(Visibility::Visible)
        );
        assert_eq!(
            world.get::<Visibility>(marker_entity).cloned(),
            Some(Visibility::Visible)
        );

        world
            .resource_mut::<PendingAtomPlacement>()
            .disarm_viewport_placement();
        run_render_systems(&mut world);
        run_render_systems(&mut world);

        assert_eq!(
            world.get::<Visibility>(ghost_entity).cloned(),
            Some(Visibility::Hidden),
            "disarmed payload must hide the placement ghost"
        );
        assert_eq!(
            world.get::<Visibility>(marker_entity).cloned(),
            Some(Visibility::Hidden),
            "disarmed payload must also hide the placement-plane marker"
        );
    }

    #[test]
    fn placement_driver_applies_drop_through_authoritative_session() {
        let mut world = placement_test_world(SessionState::new(31));
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        run_placement_driver(&mut world);
        assert!(
            world.resource::<ViewportState>().placement().is_active(),
            "pressed in-viewport pointer begins the shared placement state machine"
        );
        assert_eq!(
            world.resource::<PresentationSession>().scene().atom_count(),
            0,
            "beginning placement must not create an atom before drop"
        );

        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left);
        run_placement_driver(&mut world);

        assert_eq!(
            world.resource::<PresentationSession>().scene().atom_count(),
            1,
            "accepted drop applies exactly one atom through SessionState::apply_command; error: {:?}",
            world.resource::<PlacementBridgeDiagnostics>().last_error
        );
        assert!(
            !world.contains_resource::<PendingAtomPlacement>(),
            "successful placement consumes the drag payload"
        );
        assert!(
            world
                .resource::<PlacementBridgeDiagnostics>()
                .last_error
                .is_none(),
            "valid quick-add hydrogen placement should not produce an error"
        );
    }

    #[test]
    fn placement_driver_removes_payload_after_viewport_cancellation_message() {
        let mut world = placement_test_world(SessionState::new(37));
        world
            .resource_mut::<Messages<ViewportPlacementCancelled>>()
            .write(ViewportPlacementCancelled {
                reason: PlacementCancelReason::NavigationInterrupted,
            });

        run_placement_driver(&mut world);

        assert!(
            !world.contains_resource::<PendingAtomPlacement>(),
            "navigation cancellation consumes the armed placement payload"
        );
        assert!(!world.resource::<ViewportState>().placement().is_active());
    }
}
