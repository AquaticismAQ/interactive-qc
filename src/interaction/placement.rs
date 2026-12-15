//! Camera-facing placement-plane mathematics and drag cancellation logic.
//!
//! Placement uses a plane whose normal is the camera forward direction and
//! which passes through the current focus point, or the world origin when
//! nothing is focused.  The plane is captured when an in-viewport placement
//! begins.  This module does not generate pointer rays from a projection;
//! integration supplies a [`Ray`] for each pointer sample, keeping the logic
//! independent of Bevy cameras and window coordinates.
//!
//! Conservative navigation policy: any camera navigation reported while a
//! placement drag or explicit continuation session is active cancels that
//! placement immediately.  This prevents an accidental atom drop while the view
//! is being orbited, panned, or zoomed.  The user can restart placement after
//! navigation.

use std::collections::BTreeMap;
use std::fmt;

use bevy::math::{Vec2, Vec3};

use super::camera::CameraRig;
use super::ids::AtomId;
use super::input::{InputGate, InputPhase, InputSuppression};
use super::selection::{Focus, GraphSnapshot};

const PARALLEL_RAY_EPSILON: f32 = 1.0e-6;

/// Error produced when constructing an invalid world-space ray.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RayError {
    /// Ray origin contained NaN or infinity.
    NonFiniteOrigin,
    /// Ray direction was zero, NaN, or infinite.
    InvalidDirection,
}

impl fmt::Display for RayError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteOrigin => write!(formatter, "ray origin is not finite"),
            Self::InvalidDirection => write!(formatter, "ray direction is zero or non-finite"),
        }
    }
}

impl std::error::Error for RayError {}

/// Finite world-space ray with a normalized direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    /// Ray origin in world units.
    pub origin: Vec3,
    /// Unit direction in world coordinates.
    pub direction: Vec3,
}

impl Ray {
    /// Creates a ray and normalizes its direction.
    pub fn new(origin: Vec3, direction: Vec3) -> Result<Self, RayError> {
        if !origin.is_finite() {
            return Err(RayError::NonFiniteOrigin);
        }
        if !direction.is_finite() || direction.length_squared() <= 1.0e-12 {
            return Err(RayError::InvalidDirection);
        }
        Ok(Self {
            origin,
            direction: direction.normalize(),
        })
    }
}

/// Error produced when constructing an invalid placement plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlaneError {
    /// Plane point contained NaN or infinity.
    NonFinitePoint,
    /// Plane normal was zero, NaN, or infinite.
    InvalidNormal,
}

impl fmt::Display for PlaneError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinitePoint => write!(formatter, "plane point is not finite"),
            Self::InvalidNormal => write!(formatter, "plane normal is zero or non-finite"),
        }
    }
}

impl std::error::Error for PlaneError {}

/// Intersection between a ray and the placement plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaneIntersection {
    /// World-space point on the plane.
    pub point: Vec3,
    /// Distance from the ray origin in world units.  Because [`Ray`] normalizes
    /// direction, this is also the positive ray parameter.
    pub distance: f32,
}

/// Camera-facing plane used for atom placement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacementPlane {
    /// A point on the plane in world coordinates.
    pub point: Vec3,
    /// Unit plane normal.  For camera-facing placement this points along the
    /// camera forward direction.
    pub normal: Vec3,
}

impl PlacementPlane {
    /// Creates a plane with a normalized normal.
    pub fn new(point: Vec3, normal: Vec3) -> Result<Self, PlaneError> {
        if !point.is_finite() {
            return Err(PlaneError::NonFinitePoint);
        }
        if !normal.is_finite() || normal.length_squared() <= 1.0e-12 {
            return Err(PlaneError::InvalidNormal);
        }
        Ok(Self {
            point,
            normal: normal.normalize(),
        })
    }

    /// Creates a plane perpendicular to the camera view direction.
    ///
    /// The plane passes through `focus_point` when it is supplied and finite;
    /// otherwise it passes through the world origin.  Its normal is the
    /// camera's forward direction.
    pub fn camera_facing(camera: &CameraRig, focus_point: Option<Vec3>) -> Self {
        let point = match focus_point {
            Some(point) if point.is_finite() => point,
            _ => Vec3::ZERO,
        };
        Self {
            point,
            normal: camera.basis().forward,
        }
    }

    /// Signed distance from a world point to the plane along the plane normal.
    pub fn signed_distance(&self, point: Vec3) -> f32 {
        (point - self.point).dot(self.normal)
    }

    /// Intersects a ray with the plane.
    ///
    /// Returns `None` when the ray is parallel within numerical tolerance or
    /// when the mathematical intersection lies behind the ray origin.
    pub fn intersect_ray(&self, ray: Ray) -> Option<PlaneIntersection> {
        let denominator = ray.direction.dot(self.normal);
        if denominator.abs() <= PARALLEL_RAY_EPSILON {
            return None;
        }

        let distance = (self.point - ray.origin).dot(self.normal) / denominator;
        if !distance.is_finite() || distance < 0.0 {
            return None;
        }

        let point = ray.origin + ray.direction * distance;
        if !point.is_finite() {
            return None;
        }
        Some(PlaneIntersection { point, distance })
    }
}

/// Computes a conventional world-space focus point for placement depth.
///
/// Rules:
///
/// - empty focus → `None`, so callers use the scene origin;
/// - atom focus → that atom's position;
/// - molecule focus → its anchor atom's position (the anchor is the stable
///   interaction reference followed across graph changes);
/// - bond focus → midpoint of its endpoints when the bond and both endpoint
///   positions are available.
///
/// This helper is deliberately optional.  Integration may choose a different
/// documented focus point and pass it to [`PlacementPlane::camera_facing`].
pub fn focus_point(
    focus: &Focus,
    graph: &GraphSnapshot,
    atom_positions: &BTreeMap<AtomId, Vec3>,
) -> Option<Vec3> {
    fn finite_position(atom_positions: &BTreeMap<AtomId, Vec3>, atom: AtomId) -> Option<Vec3> {
        atom_positions
            .get(&atom)
            .copied()
            .filter(|position| position.is_finite())
    }

    match focus {
        Focus::Empty => None,
        Focus::Atom(atom) => finite_position(atom_positions, *atom),
        Focus::Molecule { anchor, .. } => finite_position(atom_positions, *anchor),
        Focus::Bond(bond) => {
            let endpoints = graph.bond_endpoints(*bond)?;
            let first = finite_position(atom_positions, endpoints.first)?;
            let second = finite_position(atom_positions, endpoints.second)?;
            Some((first + second) * 0.5)
        }
    }
}

/// Reason a placement interaction was canceled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlacementCancelReason {
    /// Escape, pointer loss, or another explicit user/backend cancellation.
    UserCancelled,
    /// Drop occurred while UI had captured input.
    UiCaptured,
    /// Drop occurred outside the viewport.
    OutsideViewport,
    /// Camera orbit, pan, or zoom started during placement.
    NavigationInterrupted,
    /// The drop ray was parallel to the plane or intersected it behind the
    /// ray origin.
    NoPlaneIntersection,
}

/// Event supplied by drag-and-drop integration.
///
/// `Begin` represents the first sample after the dragged payload becomes
/// eligible for viewport placement.  If a drag originates in UI, integration
/// should send `Begin` when the pointer enters the viewport rather than at the
/// original UI press.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlacementEvent {
    /// Begin or restart placement at an in-viewport pointer sample.
    Begin {
        /// Physical-pixel pointer position used only for external gate context.
        position: Vec2,
        /// World-space pointer ray for the sample.
        ray: Ray,
        /// Camera-facing plane captured for this placement drag.
        plane: PlacementPlane,
    },
    /// Pointer moved while placement is active.
    Move {
        /// Physical-pixel pointer position used only for external gate context.
        position: Vec2,
        /// World-space pointer ray for the sample.
        ray: Ray,
    },
    /// Pointer drop/release while placement is active.
    ///
    /// This is the single-shot drag-completion gesture. It is ignored after
    /// continuous activation has begun so releasing the original drag button
    /// cannot accidentally place a second atom or cancel continuation.
    Drop {
        /// Physical-pixel pointer position used only for external gate context.
        position: Vec2,
        /// World-space pointer ray for the sample.
        ray: Ray,
    },
    /// Explicit activation that places once and keeps the placement session
    /// active for further activations.
    ///
    /// The gate and plane-intersection rules are exactly those of [`Self::Drop`]:
    /// UI capture, outside-viewport activation, or a missing intersection ends
    /// placement without an atom. Unlike `Drop`, an accepted activation leaves
    /// the same captured plane active so integration can repeat the gesture.
    /// Cancellation remains explicit through [`Self::Cancel`] or camera
    /// navigation.
    PlaceAndContinue {
        /// Physical-pixel pointer position used only for external gate context.
        position: Vec2,
        /// World-space pointer ray for the sample.
        ray: Ray,
    },
    /// Explicit cancellation such as Escape or loss of pointer capture.
    Cancel,
    /// Camera orbit, pan, or zoom started while placement was active.
    CameraNavigationStarted,
}

/// Effect produced by the placement state machine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlacementEffect {
    /// Event had no active placement to affect, or a begin was suppressed
    /// before placement became active.
    Ignored,
    /// Ghost/marker should be hidden because the pointer is outside the
    /// viewport, captured by UI, or the ray cannot currently intersect.
    GhostHidden,
    /// Ghost/marker should move to the projected world point.
    GhostMoved {
        /// Projected point on the placement plane.
        point: Vec3,
        /// Distance along the supplied ray.
        distance: f32,
    },
    /// Drop accepted at the projected world point.
    Placed {
        /// Projected point on the placement plane.
        point: Vec3,
        /// Distance along the supplied ray.
        distance: f32,
    },
    /// Placement ended without creating an atom.
    Cancelled {
        /// Machine-determined cancellation reason.
        reason: PlacementCancelReason,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ActivePlacement {
    plane: PlacementPlane,
    last_intersection: Option<PlaneIntersection>,
    /// Whether an explicit `PlaceAndContinue` activation has already been
    /// accepted. Once set, ordinary drag drops are ignored and only further
    /// explicit activations or cancellation affect the session.
    continuation: bool,
}

/// Stateful placement drag interpreter.
///
/// Moving over UI or outside the viewport hides the ghost but does not cancel
/// the drag; the preview can reappear if the pointer returns.  A drop over UI,
/// outside the viewport, with no plane intersection, or after navigation
/// cancellation never places an atom.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct PlacementStateMachine {
    active: Option<ActivePlacement>,
}

impl PlacementStateMachine {
    /// Creates an idle placement interpreter.
    pub const fn new() -> Self {
        Self { active: None }
    }

    /// Whether placement is active.
    pub const fn is_active(&self) -> bool {
        self.active.is_some()
    }

    /// Whether an accepted explicit activation has converted this active
    /// placement into continuation mode.
    pub const fn is_continuation_active(&self) -> bool {
        match self.active {
            Some(active) => active.continuation,
            None => false,
        }
    }

    /// Plane captured for the active placement, if any.
    pub fn active_plane(&self) -> Option<PlacementPlane> {
        self.active.map(|active| active.plane)
    }

    /// Most recent valid ghost intersection, if any.
    pub fn last_intersection(&self) -> Option<PlaneIntersection> {
        self.active.and_then(|active| active.last_intersection)
    }

    /// Aborts active placement without producing an effect, intended for
    /// integration-level teardown such as window destruction.
    pub fn reset(&mut self) {
        self.active = None;
    }

    /// Handles one placement event with a freshly computed input gate.
    pub fn handle_event(&mut self, event: PlacementEvent, gate: InputGate) -> PlacementEffect {
        match event {
            PlacementEvent::Begin {
                position,
                ray,
                plane,
            } => self.begin(position, ray, plane, gate),
            PlacementEvent::Move { position, ray } => self.move_pointer(position, ray, gate),
            PlacementEvent::Drop { position, ray } => self.drop(position, ray, gate),
            PlacementEvent::PlaceAndContinue { position, ray } => {
                self.place_and_continue(position, ray, gate)
            }
            PlacementEvent::Cancel => {
                if self.active.take().is_some() {
                    PlacementEffect::Cancelled {
                        reason: PlacementCancelReason::UserCancelled,
                    }
                } else {
                    PlacementEffect::Ignored
                }
            }
            PlacementEvent::CameraNavigationStarted => {
                if self.active.take().is_some() {
                    PlacementEffect::Cancelled {
                        reason: PlacementCancelReason::NavigationInterrupted,
                    }
                } else {
                    PlacementEffect::Ignored
                }
            }
        }
    }

    fn begin(
        &mut self,
        position: Vec2,
        ray: Ray,
        plane: PlacementPlane,
        gate: InputGate,
    ) -> PlacementEffect {
        if !position.is_finite() || self.active.is_some() {
            return PlacementEffect::Ignored;
        }
        if !gate.decide(InputPhase::BeginGesture).allows_viewport() {
            return PlacementEffect::Ignored;
        }

        let intersection = plane.intersect_ray(ray);
        self.active = Some(ActivePlacement {
            plane,
            last_intersection: intersection,
            continuation: false,
        });
        effect_for_intersection(intersection)
    }

    fn move_pointer(&mut self, position: Vec2, ray: Ray, gate: InputGate) -> PlacementEffect {
        if !position.is_finite() {
            return PlacementEffect::Ignored;
        }
        let Some(active) = &mut self.active else {
            return PlacementEffect::Ignored;
        };

        // Unlike camera drag continuation, a placement preview is meaningful
        // only inside the viewport and not while UI captures the pointer.  The
        // activation phase encodes both requirements.  The drag itself remains
        // active so the ghost can reappear if the pointer returns.
        let intersection = if gate.decide(InputPhase::Activate).allows_viewport() {
            active.plane.intersect_ray(ray)
        } else {
            None
        };
        active.last_intersection = intersection;
        effect_for_intersection(intersection)
    }

    fn drop(&mut self, position: Vec2, ray: Ray, gate: InputGate) -> PlacementEffect {
        if !position.is_finite() {
            return PlacementEffect::Ignored;
        }
        let Some(active) = self.active else {
            return PlacementEffect::Ignored;
        };
        if active.continuation {
            // The original drag button is commonly released only after the
            // first explicit continuation click. That release must neither
            // place a second atom nor tear down continuation.
            return PlacementEffect::Ignored;
        }
        self.active = None;

        let decision = gate.decide(InputPhase::Activate);
        if let Some(reason) = decision.suppression() {
            return PlacementEffect::Cancelled {
                reason: cancellation_reason(reason),
            };
        }

        match active.plane.intersect_ray(ray) {
            Some(intersection) => PlacementEffect::Placed {
                point: intersection.point,
                distance: intersection.distance,
            },
            None => PlacementEffect::Cancelled {
                reason: PlacementCancelReason::NoPlaneIntersection,
            },
        }
    }

    fn place_and_continue(&mut self, position: Vec2, ray: Ray, gate: InputGate) -> PlacementEffect {
        if !position.is_finite() {
            return PlacementEffect::Ignored;
        }
        let Some(mut active) = self.active else {
            return PlacementEffect::Ignored;
        };

        let decision = gate.decide(InputPhase::Activate);
        if let Some(reason) = decision.suppression() {
            self.active = None;
            return PlacementEffect::Cancelled {
                reason: cancellation_reason(reason),
            };
        }

        match active.plane.intersect_ray(ray) {
            Some(intersection) => {
                active.continuation = true;
                active.last_intersection = Some(intersection);
                self.active = Some(active);
                PlacementEffect::Placed {
                    point: intersection.point,
                    distance: intersection.distance,
                }
            }
            None => {
                self.active = None;
                PlacementEffect::Cancelled {
                    reason: PlacementCancelReason::NoPlaneIntersection,
                }
            }
        }
    }
}

fn cancellation_reason(reason: InputSuppression) -> PlacementCancelReason {
    match reason {
        InputSuppression::UiCaptured => PlacementCancelReason::UiCaptured,
        InputSuppression::OutsideViewport => PlacementCancelReason::OutsideViewport,
    }
}

fn effect_for_intersection(intersection: Option<PlaneIntersection>) -> PlacementEffect {
    match intersection {
        Some(intersection) => PlacementEffect::GhostMoved {
            point: intersection.point,
            distance: intersection.distance,
        },
        None => PlacementEffect::GhostHidden,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::super::ids::BondId;
    use super::super::selection::BondEndpoints;
    use super::*;

    const INSIDE: InputGate = InputGate::INSIDE_VIEWPORT;

    fn outside_gate() -> InputGate {
        InputGate {
            ui_captured: false,
            pointer_in_viewport: false,
        }
    }

    fn ui_gate() -> InputGate {
        InputGate {
            ui_captured: true,
            pointer_in_viewport: true,
        }
    }

    fn ray_z() -> Ray {
        Ray::new(Vec3::ZERO, Vec3::Z).unwrap()
    }

    fn assert_vec3_close(actual: Vec3, expected: Vec3) {
        assert!(
            (actual - expected).length() < 1.0e-5,
            "expected {expected:?}, got {actual:?}"
        );
    }

    #[test]
    fn ray_new_normalizes_direction_and_rejects_invalid_input() {
        let ray = Ray::new(Vec3::ZERO, Vec3::new(0.0, 0.0, 10.0)).unwrap();
        assert_vec3_close(ray.direction, Vec3::Z);

        assert_eq!(
            Ray::new(Vec3::splat(f32::NAN), Vec3::Z).unwrap_err(),
            RayError::NonFiniteOrigin
        );
        assert_eq!(
            Ray::new(Vec3::ZERO, Vec3::ZERO).unwrap_err(),
            RayError::InvalidDirection
        );
    }

    #[test]
    fn camera_facing_plane_uses_origin_without_focus_and_camera_forward_normal() {
        let camera = CameraRig::new(Vec3::ZERO, 0.0, 0.0, 4.0);
        let plane = PlacementPlane::camera_facing(&camera, None);

        assert_vec3_close(plane.point, Vec3::ZERO);
        assert_vec3_close(plane.normal, Vec3::NEG_Z);
    }

    #[test]
    fn camera_facing_plane_passes_through_supplied_focus_point() {
        let camera = CameraRig::new(Vec3::ZERO, 0.0, 0.0, 4.0);
        let focus = Vec3::new(1.0, 2.0, 3.0);
        let plane = PlacementPlane::camera_facing(&camera, Some(focus));

        assert_vec3_close(plane.point, focus);
        assert!(plane.signed_distance(focus).abs() < f32::EPSILON);
    }

    #[test]
    fn ray_plane_projection_intersects_front_plane_at_correct_distance() {
        let plane = PlacementPlane::new(Vec3::new(0.0, 0.0, 5.0), Vec3::Z).unwrap();
        let intersection = plane.intersect_ray(ray_z()).expect("ray should hit plane");

        assert_vec3_close(intersection.point, Vec3::new(0.0, 0.0, 5.0));
        assert!((intersection.distance - 5.0).abs() < 1.0e-5);
    }

    #[test]
    fn ray_plane_projection_handles_oblique_rays() {
        let plane = PlacementPlane::new(Vec3::new(0.0, 0.0, 5.0), Vec3::Z).unwrap();
        let ray = Ray::new(Vec3::ZERO, Vec3::new(1.0, 0.0, 1.0)).unwrap();
        let intersection = plane.intersect_ray(ray).unwrap();

        assert!((intersection.distance - 5.0_f32 * 2.0_f32.sqrt()).abs() < 1.0e-4);
        assert!((intersection.point.z - 5.0).abs() < 1.0e-5);
        assert!((intersection.point.x - 5.0).abs() < 1.0e-5);
    }

    #[test]
    fn ray_plane_projection_rejects_parallel_and_behind_ray_intersections() {
        let plane = PlacementPlane::new(Vec3::new(0.0, 0.0, 5.0), Vec3::Z).unwrap();
        let parallel = Ray::new(Vec3::ZERO, Vec3::X).unwrap();
        assert!(plane.intersect_ray(parallel).is_none());

        let behind_plane = PlacementPlane::new(Vec3::new(0.0, 0.0, -5.0), Vec3::Z).unwrap();
        assert!(behind_plane.intersect_ray(ray_z()).is_none());
    }

    #[test]
    fn focus_point_uses_atom_anchor_bond_midpoint_or_none_for_empty() {
        let atoms = [AtomId::new(1), AtomId::new(2)];
        let bonds = [(BondId::new(10), AtomId::new(1), AtomId::new(2))];
        let graph = GraphSnapshot::new(&atoms, &bonds).unwrap();
        let mut positions = BTreeMap::new();
        positions.insert(AtomId::new(1), Vec3::new(0.0, 0.0, 0.0));
        positions.insert(AtomId::new(2), Vec3::new(2.0, 0.0, 0.0));

        assert_eq!(focus_point(&Focus::Empty, &graph, &positions), None);
        assert_eq!(
            focus_point(&Focus::Atom(AtomId::new(1)), &graph, &positions),
            Some(Vec3::ZERO)
        );
        assert_eq!(
            focus_point(
                &Focus::Molecule {
                    anchor: AtomId::new(2),
                    members: atoms.iter().copied().collect(),
                },
                &graph,
                &positions,
            ),
            Some(Vec3::new(2.0, 0.0, 0.0))
        );
        assert_eq!(
            focus_point(&Focus::Bond(BondId::new(10)), &graph, &positions),
            Some(Vec3::new(1.0, 0.0, 0.0))
        );
        assert_eq!(
            graph.bond_endpoints(BondId::new(10)),
            Some(BondEndpoints::new(AtomId::new(1), AtomId::new(2)))
        );
    }

    fn placement_plane() -> PlacementPlane {
        PlacementPlane::new(Vec3::new(0.0, 0.0, 5.0), Vec3::Z).unwrap()
    }

    fn begin_event(ray: Ray) -> PlacementEvent {
        PlacementEvent::Begin {
            position: Vec2::ZERO,
            ray,
            plane: placement_plane(),
        }
    }

    fn move_event(ray: Ray) -> PlacementEvent {
        PlacementEvent::Move {
            position: Vec2::ZERO,
            ray,
        }
    }

    fn drop_event(ray: Ray) -> PlacementEvent {
        PlacementEvent::Drop {
            position: Vec2::ZERO,
            ray,
        }
    }

    fn continue_event(ray: Ray) -> PlacementEvent {
        PlacementEvent::PlaceAndContinue {
            position: Vec2::ZERO,
            ray,
        }
    }

    fn assert_ghost_moved(effect: PlacementEffect, expected_point: Vec3) {
        let PlacementEffect::GhostMoved { point, .. } = effect else {
            panic!("expected ghost movement, got {effect:?}");
        };
        assert_vec3_close(point, expected_point);
    }

    #[test]
    fn placement_begin_move_and_drop_project_onto_captured_plane() {
        let mut placement = PlacementStateMachine::new();

        let begin = placement.handle_event(begin_event(ray_z()), INSIDE);
        assert_ghost_moved(begin, Vec3::new(0.0, 0.0, 5.0));
        assert!(placement.is_active());
        assert_eq!(placement.active_plane(), Some(placement_plane()));

        let moved_ray = Ray::new(Vec3::new(1.0, 2.0, 0.0), Vec3::Z).unwrap();
        let moved = placement.handle_event(move_event(moved_ray), INSIDE);
        assert_ghost_moved(moved, Vec3::new(1.0, 2.0, 5.0));

        let dropped = placement.handle_event(drop_event(moved_ray), INSIDE);
        let PlacementEffect::Placed { point, distance } = dropped else {
            panic!("expected placement, got {dropped:?}");
        };
        assert_vec3_close(point, Vec3::new(1.0, 2.0, 5.0));
        assert!((distance - 5.0).abs() < 1.0e-5);
        assert!(!placement.is_active());
    }

    #[test]
    fn suppressed_begin_is_ignored_without_starting_or_canceling_placement() {
        let mut placement = PlacementStateMachine::new();

        assert_eq!(
            placement.handle_event(begin_event(ray_z()), ui_gate()),
            PlacementEffect::Ignored
        );
        assert_eq!(
            placement.handle_event(begin_event(ray_z()), outside_gate()),
            PlacementEffect::Ignored
        );
        assert!(!placement.is_active());
    }

    #[test]
    fn moving_over_ui_or_outside_hides_ghost_but_reentry_restores_it() {
        let mut placement = PlacementStateMachine::new();
        placement.handle_event(begin_event(ray_z()), INSIDE);

        assert_eq!(
            placement.handle_event(move_event(ray_z()), ui_gate()),
            PlacementEffect::GhostHidden
        );
        assert!(placement.is_active());
        assert_eq!(placement.last_intersection(), None);

        assert_eq!(
            placement.handle_event(move_event(ray_z()), outside_gate()),
            PlacementEffect::GhostHidden
        );
        assert!(placement.is_active());

        let reentry = placement.handle_event(move_event(ray_z()), INSIDE);
        assert_ghost_moved(reentry, Vec3::new(0.0, 0.0, 5.0));
    }

    #[test]
    fn place_and_continue_places_without_ending_and_supports_repeated_activation() {
        let mut placement = PlacementStateMachine::new();
        placement.handle_event(begin_event(ray_z()), INSIDE);

        let first_ray = Ray::new(Vec3::new(1.0, 2.0, 0.0), Vec3::Z).unwrap();
        let first = placement.handle_event(continue_event(first_ray), INSIDE);
        let PlacementEffect::Placed { point, .. } = first else {
            panic!("expected first continuation placement, got {first:?}");
        };
        assert_vec3_close(point, Vec3::new(1.0, 2.0, 5.0));
        assert!(placement.is_active());
        assert!(placement.is_continuation_active());
        assert_eq!(placement.active_plane(), Some(placement_plane()));

        let second_ray = Ray::new(Vec3::new(-2.0, 1.0, 0.0), Vec3::Z).unwrap();
        let moved = placement.handle_event(move_event(second_ray), INSIDE);
        assert_ghost_moved(moved, Vec3::new(-2.0, 1.0, 5.0));
        let second = placement.handle_event(continue_event(second_ray), INSIDE);
        let PlacementEffect::Placed { point, .. } = second else {
            panic!("expected second continuation placement, got {second:?}");
        };
        assert_vec3_close(point, Vec3::new(-2.0, 1.0, 5.0));
        assert!(placement.is_active());
        assert!(placement.is_continuation_active());
    }

    #[test]
    fn ordinary_drop_is_ignored_after_continuation_activation() {
        let mut placement = PlacementStateMachine::new();
        placement.handle_event(begin_event(ray_z()), INSIDE);
        placement.handle_event(continue_event(ray_z()), INSIDE);

        assert_eq!(
            placement.handle_event(drop_event(ray_z()), INSIDE),
            PlacementEffect::Ignored
        );
        assert!(placement.is_active());
        assert!(placement.is_continuation_active());
    }

    #[test]
    fn suppressed_place_and_continue_cancels_without_placing() {
        let mut placement = PlacementStateMachine::new();
        placement.handle_event(begin_event(ray_z()), INSIDE);

        let effect = placement.handle_event(continue_event(ray_z()), ui_gate());

        assert_eq!(
            effect,
            PlacementEffect::Cancelled {
                reason: PlacementCancelReason::UiCaptured
            }
        );
        assert!(!placement.is_active());
        assert!(!placement.is_continuation_active());
    }

    #[test]
    fn missing_place_and_continue_intersection_cancels_instead_of_placing() {
        let mut placement = PlacementStateMachine::new();
        placement.handle_event(begin_event(ray_z()), INSIDE);
        let parallel = Ray::new(Vec3::ZERO, Vec3::X).unwrap();

        let effect = placement.handle_event(continue_event(parallel), INSIDE);

        assert_eq!(
            effect,
            PlacementEffect::Cancelled {
                reason: PlacementCancelReason::NoPlaneIntersection
            }
        );
        assert!(!placement.is_active());
    }

    #[test]
    fn camera_navigation_still_cancels_continuation() {
        let mut placement = PlacementStateMachine::new();
        placement.handle_event(begin_event(ray_z()), INSIDE);
        placement.handle_event(continue_event(ray_z()), INSIDE);

        let effect = placement.handle_event(PlacementEvent::CameraNavigationStarted, INSIDE);

        assert_eq!(
            effect,
            PlacementEffect::Cancelled {
                reason: PlacementCancelReason::NavigationInterrupted
            }
        );
        assert!(!placement.is_active());
        assert!(!placement.is_continuation_active());
    }

    #[test]
    fn dropping_over_ui_cancels_with_ui_reason() {
        let mut placement = PlacementStateMachine::new();
        placement.handle_event(begin_event(ray_z()), INSIDE);

        let effect = placement.handle_event(drop_event(ray_z()), ui_gate());

        assert_eq!(
            effect,
            PlacementEffect::Cancelled {
                reason: PlacementCancelReason::UiCaptured
            }
        );
        assert!(!placement.is_active());
    }

    #[test]
    fn dropping_outside_viewport_cancels_with_outside_reason() {
        let mut placement = PlacementStateMachine::new();
        placement.handle_event(begin_event(ray_z()), INSIDE);

        let effect = placement.handle_event(drop_event(ray_z()), outside_gate());

        assert_eq!(
            effect,
            PlacementEffect::Cancelled {
                reason: PlacementCancelReason::OutsideViewport
            }
        );
        assert!(!placement.is_active());
    }

    #[test]
    fn ui_capture_takes_precedence_when_drop_is_both_ui_and_outside() {
        let mut placement = PlacementStateMachine::new();
        placement.handle_event(begin_event(ray_z()), INSIDE);
        let gate = InputGate {
            ui_captured: true,
            pointer_in_viewport: false,
        };

        let effect = placement.handle_event(drop_event(ray_z()), gate);

        assert_eq!(
            effect,
            PlacementEffect::Cancelled {
                reason: PlacementCancelReason::UiCaptured
            }
        );
    }

    #[test]
    fn explicit_cancel_ends_active_placement() {
        let mut placement = PlacementStateMachine::new();
        placement.handle_event(begin_event(ray_z()), INSIDE);

        let effect = placement.handle_event(PlacementEvent::Cancel, INSIDE);

        assert_eq!(
            effect,
            PlacementEffect::Cancelled {
                reason: PlacementCancelReason::UserCancelled
            }
        );
        assert!(!placement.is_active());
    }

    #[test]
    fn camera_navigation_cancels_placement_and_prevents_late_drop() {
        let mut placement = PlacementStateMachine::new();
        placement.handle_event(begin_event(ray_z()), INSIDE);

        let navigation = placement.handle_event(PlacementEvent::CameraNavigationStarted, INSIDE);
        assert_eq!(
            navigation,
            PlacementEffect::Cancelled {
                reason: PlacementCancelReason::NavigationInterrupted
            }
        );
        assert!(!placement.is_active());

        assert_eq!(
            placement.handle_event(drop_event(ray_z()), INSIDE),
            PlacementEffect::Ignored
        );
    }

    #[test]
    fn parallel_or_missing_drop_intersection_cancels_instead_of_placing() {
        let mut placement = PlacementStateMachine::new();
        placement.handle_event(begin_event(ray_z()), INSIDE);
        let parallel = Ray::new(Vec3::ZERO, Vec3::X).unwrap();

        let effect = placement.handle_event(drop_event(parallel), INSIDE);

        assert_eq!(
            effect,
            PlacementEffect::Cancelled {
                reason: PlacementCancelReason::NoPlaneIntersection
            }
        );
    }

    #[test]
    fn parallel_move_hides_ghost_without_canceling() {
        let mut placement = PlacementStateMachine::new();
        placement.handle_event(begin_event(ray_z()), INSIDE);
        let parallel = Ray::new(Vec3::ZERO, Vec3::X).unwrap();

        assert_eq!(
            placement.handle_event(move_event(parallel), INSIDE),
            PlacementEffect::GhostHidden
        );
        assert!(placement.is_active());
    }

    #[test]
    fn repeated_begin_while_active_is_ignored() {
        let mut placement = PlacementStateMachine::new();
        placement.handle_event(begin_event(ray_z()), INSIDE);
        let original_plane = placement.active_plane();

        assert_eq!(
            placement.handle_event(begin_event(ray_z()), INSIDE),
            PlacementEffect::Ignored
        );
        assert_eq!(placement.active_plane(), original_plane);
    }

    #[test]
    fn inactive_events_and_non_finite_positions_are_ignored() {
        let mut placement = PlacementStateMachine::new();
        assert_eq!(
            placement.handle_event(move_event(ray_z()), INSIDE),
            PlacementEffect::Ignored
        );
        assert_eq!(
            placement.handle_event(drop_event(ray_z()), INSIDE),
            PlacementEffect::Ignored
        );
        assert_eq!(
            placement.handle_event(PlacementEvent::Cancel, INSIDE),
            PlacementEffect::Ignored
        );

        let bad_begin = PlacementEvent::Begin {
            position: Vec2::new(f32::NAN, 0.0),
            ray: ray_z(),
            plane: placement_plane(),
        };
        assert_eq!(
            placement.handle_event(bad_begin, INSIDE),
            PlacementEffect::Ignored
        );
        assert!(!placement.is_active());
    }
}
