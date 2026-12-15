//! Backend-independent camera, input, picking, selection and placement logic.
//!
//! This module contains pure state machines and mathematics for viewport
//! interaction.  It deliberately does not create Bevy entities, meshes, egui
//! panels, windows, or picking backends.  Presentation/integration code is
//! responsible for:
//!
//! - converting backend pointer positions to physical pixels;
//! - computing whether UI captured input and whether the pointer is inside the
//!   viewport, then supplying [`input::InputGate`];
//! - generating world-space [`placement::Ray`] values and [`picking::PickHit`]
//!   snapshots with stable IDs;
//! - applying emitted camera/menu/placement commands to authoritative state.
//!
//! Coordinate conventions are documented in each submodule.  Pointer positions
//! and deltas are physical pixels with positive Y downward; world vectors use
//! Bevy math types with `+Y` up.

pub mod aim;
pub mod camera;
pub mod cycling;
pub mod ids;
pub mod input;
pub mod picking;
pub mod placement;
pub mod selection;

pub use aim::{
    AimBounds, AimBoundsError, AimDirection, AimEvent, AimMoveSource, AimRejection,
    BoundaryContact, BoundaryOutcome, BoundaryPolicy, KeyboardAim, PhysicalPosition,
};
pub use camera::{
    BoundingSphere, CameraBasis, CameraRig, FRAME_PADDING, MAX_CAMERA_DISTANCE, MAX_PITCH_RADIANS,
    MIN_CAMERA_DISTANCE, MIN_FRAME_RADIUS, MIN_PITCH_RADIANS, ORBIT_RADIANS_PER_PIXEL,
    PAN_WORLD_UNITS_PER_PIXEL_AT_UNIT_DISTANCE, RECOMMENDED_NEAR_PLANE, ZOOM_FACTOR_PER_WHEEL_STEP,
};
pub use cycling::{
    CycleCatalog, CycleDirection, CycleFilter, CycleTarget, CycleTargetKey, CycleTargetKind,
    CycleTransition, CycleTransitionKind, CyclingMode, MoleculeComponent, cycle_focus,
    molecule_components,
};
pub use ids::{AtomId, BondId};
pub use input::{
    CONTEXT_MENU_MAX_DISPLACEMENT_PX, InputGate, InputGateDecision, InputPhase, InputSuppression,
    InteractionCommand, PIXELS_PER_WHEEL_STEP, PointerModifiers, RightClickActivationTracker,
    RightClickRelease, ScrollUnit, ViewportButton, ViewportInputEvent, ViewportInteraction,
    apply_camera_command, apply_camera_commands, normalized_wheel_steps,
};
pub use picking::{
    HitTarget, HitVisibility, PickHit, ResolvedHit, contains_ui_hit, nearest_hidden_bond_hit,
    nearest_visible_hit, ordered_pickable_hits, resolve_pick,
};
pub use placement::{
    PlacementCancelReason, PlacementEffect, PlacementEvent, PlacementPlane, PlacementStateMachine,
    PlaneError, PlaneIntersection, Ray, RayError, focus_point,
};
pub use selection::{
    BondEndpoints, ClickIntent, Focus, FocusModel, FocusReconciliation, FocusTransition,
    FocusTransitionKind, GraphError, GraphSnapshot, ReconciliationAction,
};
