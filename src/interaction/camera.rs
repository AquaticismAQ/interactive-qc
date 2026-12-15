//! Backend-independent orbital camera mathematics.
//!
//! The rig uses a right-handed world with `+Y` as up.  At zero yaw and zero
//! pitch the camera is on the positive Z axis looking toward the target along
//! `-Z`.  Positive pitch places the camera above the target.  Pointer deltas
//! are physical pixels with positive Y pointing downward, matching viewport
//! coordinates.  Vertical orbiting intentionally uses the inverted-drag
//! convention: positive/downward pointer motion increases pitch.
//!
//! Fixed interaction constants required by the implementation plan:
//!
//! - [`ORBIT_RADIANS_PER_PIXEL`]: `0.006` radians per physical pixel.
//! - [`PAN_WORLD_UNITS_PER_PIXEL_AT_UNIT_DISTANCE`]: `0.0015` world units per
//!   physical pixel at unit camera distance, scaled linearly by distance.
//! - [`ZOOM_FACTOR_PER_WHEEL_STEP`]: `1.2`; one positive wheel step divides
//!   camera distance by this factor.
//!
//! Distance is clamped to [`MIN_CAMERA_DISTANCE`]..=[`MAX_CAMERA_DISTANCE`]
//! and pitch is clamped at exactly ±90°.

use bevy::math::{Quat, Vec2, Vec3};

/// Fixed orbit sensitivity: radians of orbit per physical pointer pixel.
pub const ORBIT_RADIANS_PER_PIXEL: f32 = 0.006;

/// Fixed pan sensitivity in world units per physical pixel at unit distance.
///
/// The effective scale is multiplied by the current camera distance.  Because
/// the minimum distance is one, this is equivalent to `0.0015 * distance` for
/// every valid rig state.  The value is deliberately lower than the original
/// `0.01` prototype constant: at ordinary viewport sizes the prototype moved
/// the scene across the visible target plane after only a short drag.
pub const PAN_WORLD_UNITS_PER_PIXEL_AT_UNIT_DISTANCE: f32 = 0.0015;

/// Fixed multiplicative zoom factor for one normalized vertical wheel step.
///
/// Positive wheel steps zoom in, so distance is divided by
/// `ZOOM_FACTOR_PER_WHEEL_STEP.powf(steps)`.
pub const ZOOM_FACTOR_PER_WHEEL_STEP: f32 = 1.2;

/// Minimum distance from the camera orbit target in world units.
pub const MIN_CAMERA_DISTANCE: f32 = 1.0;

/// Maximum distance from the camera orbit target in world units.
pub const MAX_CAMERA_DISTANCE: f32 = 200.0;

/// Lowest permitted camera pitch in radians: exactly straight down.
pub const MIN_PITCH_RADIANS: f32 = -core::f32::consts::FRAC_PI_2;

/// Highest permitted camera pitch in radians: exactly straight up.
pub const MAX_PITCH_RADIANS: f32 = core::f32::consts::FRAC_PI_2;

/// Padding multiplier used when framing a selection.
pub const FRAME_PADDING: f32 = 1.2;

/// Radius substituted for a point-like selection when framing.
pub const MIN_FRAME_RADIUS: f32 = 0.5;

/// Fixed near plane recommended by this interaction layer.
///
/// The minimum orbit distance is one world unit, so this near plane always
/// leaves substantial depth between the camera and the orbit target.
pub const RECOMMENDED_NEAR_PLANE: f32 = 0.01;

/// Position and orientation basis derived from a [`CameraRig`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraBasis {
    /// Camera world position.
    pub position: Vec3,
    /// Unit vector from the camera toward the target.
    pub forward: Vec3,
    /// Unit vector toward camera-right.
    pub right: Vec3,
    /// Unit vector toward camera-up.
    pub up: Vec3,
}

/// Axis-aligned-enclosing sphere used by frame-selection math.
///
/// The sphere is conservative rather than minimal: its center is the center of
/// the input positions' axis-aligned bounds and its radius reaches the farthest
/// input position.  This is stable, simple, and sufficient for low atom counts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundingSphere {
    /// Sphere center in world units.
    pub center: Vec3,
    /// Sphere radius in world units.
    pub radius: f32,
}

impl BoundingSphere {
    /// Builds a conservative sphere enclosing all supplied finite positions.
    ///
    /// Returns `None` for an empty input or if any position is non-finite.
    pub fn enclosing_positions(positions: &[Vec3]) -> Option<Self> {
        if positions.is_empty() {
            return None;
        }
        if positions.iter().any(|position| !position.is_finite()) {
            return None;
        }

        let mut minimum = positions[0];
        let mut maximum = positions[0];
        for position in &positions[1..] {
            minimum = minimum.min(*position);
            maximum = maximum.max(*position);
        }

        let center = (minimum + maximum) * 0.5;
        let radius = positions
            .iter()
            .map(|position| (*position - center).length())
            .fold(0.0_f32, f32::max);

        Some(Self { center, radius })
    }
}

/// Backend-independent state for an orbiting viewport camera.
///
/// All mutating methods reject non-finite input rather than poisoning camera
/// state.  Distance and pitch are clamped on construction and mutation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraRig {
    target: Vec3,
    yaw_radians: f32,
    pitch_radians: f32,
    distance: f32,
}

impl Default for CameraRig {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw_radians: -0.7,
            pitch_radians: 0.45,
            distance: 12.0,
        }
    }
}

impl CameraRig {
    /// Creates a rig, sanitizing non-finite values and applying fixed clamps.
    pub fn new(target: Vec3, yaw_radians: f32, pitch_radians: f32, distance: f32) -> Self {
        Self {
            target: if target.is_finite() {
                target
            } else {
                Vec3::ZERO
            },
            yaw_radians: if yaw_radians.is_finite() {
                yaw_radians
            } else {
                0.0
            },
            pitch_radians: clamp_pitch(pitch_radians),
            distance: clamp_distance(distance),
        }
    }

    /// Center of orbit in world coordinates.
    pub const fn target(&self) -> Vec3 {
        self.target
    }

    /// Yaw around the world Y axis in radians.
    pub const fn yaw_radians(&self) -> f32 {
        self.yaw_radians
    }

    /// Pitch above or below the horizon in radians.
    pub const fn pitch_radians(&self) -> f32 {
        self.pitch_radians
    }

    /// Distance from the target in world units.
    pub const fn distance(&self) -> f32 {
        self.distance
    }

    /// Replaces the orbit target if it is finite.
    pub fn set_target(&mut self, target: Vec3) {
        if target.is_finite() {
            self.target = target;
        }
    }

    /// Replaces the distance after applying the fixed zoom clamp.
    pub fn set_distance(&mut self, distance: f32) {
        if distance.is_finite() {
            self.distance = clamp_distance(distance);
        }
    }

    /// Rotation whose local `-Z` axis is the camera forward direction.
    ///
    /// Positive pitch places the camera above the target and tilts the view
    /// downward.  This is also the orientation a renderer can use for a camera
    /// looking along its local negative Z axis.
    pub fn rotation(&self) -> Quat {
        Quat::from_rotation_y(self.yaw_radians) * Quat::from_rotation_x(-self.pitch_radians)
    }

    /// Camera position in world coordinates.
    pub fn position(&self) -> Vec3 {
        self.target + self.rotation() * Vec3::new(0.0, 0.0, self.distance)
    }

    /// Computes camera position and orthonormal view basis vectors.
    ///
    /// The basis comes directly from the rig rotation rather than from a cross
    /// product with world up. Cross-product construction is singular exactly at
    /// straight-up/down pitch, but the yaw/pitch rotation itself is not: yaw
    /// still determines the camera roll around the vertical viewing direction.
    pub fn basis(&self) -> CameraBasis {
        let position = self.position();
        let rotation = self.rotation();
        CameraBasis {
            position,
            forward: rotation * Vec3::NEG_Z,
            right: rotation * Vec3::X,
            up: rotation * Vec3::Y,
        }
    }

    /// Orbits immediately by a physical-pixel pointer delta.
    ///
    /// Positive X decreases yaw; positive Y increases pitch.  Because viewport
    /// Y points downward, dragging downward raises the camera while dragging
    /// upward lowers it.  This inverted vertical response is deliberate.
    /// Horizontal motion is not inverted: dragging right still orbits the
    /// camera toward its left, matching the existing viewport shell convention.
    pub fn orbit(&mut self, delta_pixels: Vec2) {
        if !delta_pixels.is_finite() {
            return;
        }
        self.yaw_radians -= delta_pixels.x * ORBIT_RADIANS_PER_PIXEL;
        self.pitch_radians =
            clamp_pitch(self.pitch_radians + delta_pixels.y * ORBIT_RADIANS_PER_PIXEL);
    }

    /// Computes the world-space pan offset for a physical-pixel pointer delta.
    ///
    /// The pan moves the orbit target in the camera plane.  With the chosen
    /// signs, scene contents follow the pointer: positive X moves the target
    /// camera-left, making existing content shift right; positive Y (downward)
    /// moves the target camera-up, making content shift downward.
    pub fn pan_offset(&self, delta_pixels: Vec2) -> Vec3 {
        if !delta_pixels.is_finite() {
            return Vec3::ZERO;
        }
        let rotation = self.rotation();
        let right = rotation * Vec3::X;
        let up = rotation * Vec3::Y;
        let scale = PAN_WORLD_UNITS_PER_PIXEL_AT_UNIT_DISTANCE * self.distance.max(1.0);
        (-right * delta_pixels.x + up * delta_pixels.y) * scale
    }

    /// Pans the orbit target by a physical-pixel pointer delta.
    pub fn pan(&mut self, delta_pixels: Vec2) {
        self.target += self.pan_offset(delta_pixels);
    }

    /// Zooms by normalized vertical wheel steps.
    ///
    /// Positive steps zoom in and negative steps zoom out.  The result is
    /// always clamped to the documented distance range.
    pub fn zoom_lines(&mut self, wheel_steps: f32) {
        if !wheel_steps.is_finite() || wheel_steps == 0.0 {
            return;
        }

        // Saturate the exponent before evaluating it.  Very large scroll
        // accumulation can otherwise overflow or underflow the zoom factor to
        // infinity/zero, producing a non-finite distance even though the final
        // clamped result is well defined.
        let ln_zoom_factor = ZOOM_FACTOR_PER_WHEEL_STEP.ln();
        let positive_steps_to_minimum = (self.distance / MIN_CAMERA_DISTANCE).ln() / ln_zoom_factor;
        let negative_steps_to_maximum =
            -(MAX_CAMERA_DISTANCE / self.distance).ln() / ln_zoom_factor;
        let effective_steps =
            wheel_steps.clamp(negative_steps_to_maximum, positive_steps_to_minimum);

        self.distance =
            clamp_distance(self.distance / ZOOM_FACTOR_PER_WHEEL_STEP.powf(effective_steps));
    }

    /// Recommended positive near-plane distance for render integration.
    ///
    /// This is a conservative fixed value capped well below the orbit distance.
    /// Renderers may use a smaller positive near plane, but should not use one
    /// large enough to clip the focused object at minimum zoom.
    pub fn recommended_near_plane(&self) -> f32 {
        RECOMMENDED_NEAR_PLANE.min(self.distance * 0.5)
    }

    /// Computes the unclamped camera distance needed to fit a sphere.
    ///
    /// `vertical_fov_y_radians` is the camera's vertical field of view and
    /// `aspect_ratio` is viewport width divided by height.  Both width and
    /// height constraints are considered.  Returns `None` for non-finite or
    /// geometrically invalid input.
    pub fn framing_distance(
        radius: f32,
        vertical_fov_y_radians: f32,
        aspect_ratio: f32,
    ) -> Option<f32> {
        if !radius.is_finite()
            || radius < 0.0
            || !vertical_fov_y_radians.is_finite()
            || vertical_fov_y_radians <= 0.0
            || vertical_fov_y_radians >= core::f32::consts::PI
            || !aspect_ratio.is_finite()
            || aspect_ratio <= 0.0
        {
            return None;
        }

        let effective_radius = radius.max(MIN_FRAME_RADIUS) * FRAME_PADDING;
        let half_vertical = vertical_fov_y_radians * 0.5;
        let half_horizontal = (half_vertical.tan() * aspect_ratio).atan();
        let limiting_half_angle = half_vertical.min(half_horizontal);
        if limiting_half_angle <= f32::EPSILON {
            return None;
        }

        Some(effective_radius / limiting_half_angle.sin())
    }

    /// Frames a sphere while preserving the current yaw and pitch.
    ///
    /// Returns `false` without mutating the rig when the sphere or projection
    /// parameters are invalid.  Very large selections can still be clamped to
    /// [`MAX_CAMERA_DISTANCE`], so this is a best-effort frame at extreme scale.
    pub fn frame_sphere(
        &mut self,
        sphere: BoundingSphere,
        vertical_fov_y_radians: f32,
        aspect_ratio: f32,
    ) -> bool {
        if !sphere.center.is_finite() || !sphere.radius.is_finite() || sphere.radius < 0.0 {
            return false;
        }
        let Some(distance) =
            Self::framing_distance(sphere.radius, vertical_fov_y_radians, aspect_ratio)
        else {
            return false;
        };

        self.target = sphere.center;
        self.distance = clamp_distance(distance);
        true
    }

    /// Frames a set of world-space positions using a conservative bounding
    /// sphere while preserving the current yaw and pitch.
    pub fn frame_points(
        &mut self,
        positions: &[Vec3],
        vertical_fov_y_radians: f32,
        aspect_ratio: f32,
    ) -> bool {
        let Some(sphere) = BoundingSphere::enclosing_positions(positions) else {
            return false;
        };
        self.frame_sphere(sphere, vertical_fov_y_radians, aspect_ratio)
    }
}

fn clamp_pitch(pitch_radians: f32) -> f32 {
    if pitch_radians.is_nan() {
        0.0
    } else {
        pitch_radians.clamp(MIN_PITCH_RADIANS, MAX_PITCH_RADIANS)
    }
}

fn clamp_distance(distance: f32) -> f32 {
    if distance.is_nan() {
        12.0
    } else {
        // Signed infinities saturate at the corresponding endpoint.  This
        // matters for extreme frame-selection math even though direct user
        // mutation rejects non-finite input.
        distance.clamp(MIN_CAMERA_DISTANCE, MAX_CAMERA_DISTANCE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1.0e-5,
            "expected {expected}, got {actual}"
        );
    }

    fn assert_vec3_close(actual: Vec3, expected: Vec3) {
        assert!(
            (actual - expected).length() < 1.0e-5,
            "expected {expected:?}, got {actual:?}"
        );
    }

    #[test]
    fn zero_yaw_zero_pitch_camera_basis_matches_documented_axes() {
        let rig = CameraRig::new(Vec3::ZERO, 0.0, 0.0, 2.0);
        let basis = rig.basis();

        assert_vec3_close(basis.position, Vec3::new(0.0, 0.0, 2.0));
        assert_vec3_close(basis.forward, Vec3::NEG_Z);
        assert_vec3_close(basis.right, Vec3::X);
        assert_vec3_close(basis.up, Vec3::Y);
    }

    #[test]
    fn positive_pitch_places_camera_above_target_and_looks_downward() {
        let rig = CameraRig::new(Vec3::ZERO, 0.0, 0.5, 4.0);
        let basis = rig.basis();

        assert!(basis.position.y > 0.0);
        assert!(basis.forward.y < 0.0);
        assert_close((basis.position - rig.target()).length(), 4.0);
    }

    #[test]
    fn orbit_inverts_vertical_response_and_preserves_yaw_sign() {
        let mut rig = CameraRig::new(Vec3::ZERO, 0.0, 0.0, 10.0);
        rig.orbit(Vec2::new(10.0, 20.0));

        assert_close(rig.yaw_radians(), -10.0 * ORBIT_RADIANS_PER_PIXEL);
        assert_close(rig.pitch_radians(), 20.0 * ORBIT_RADIANS_PER_PIXEL);

        let yaw_after_horizontal_motion = rig.yaw_radians();
        rig.orbit(Vec2::new(0.0, -40.0));
        assert_close(rig.yaw_radians(), yaw_after_horizontal_motion);
        assert_close(rig.pitch_radians(), -20.0 * ORBIT_RADIANS_PER_PIXEL);
    }

    #[test]
    fn orbit_pitch_is_clamped_only_at_exact_straight_up_or_down() {
        let mut rig = CameraRig::new(Vec3::ZERO, 0.0, 0.0, 10.0);
        rig.orbit(Vec2::new(0.0, 1_000_000.0));
        assert_close(rig.pitch_radians(), core::f32::consts::FRAC_PI_2);

        rig.orbit(Vec2::new(0.0, -2_000_000.0));
        assert_close(rig.pitch_radians(), -core::f32::consts::FRAC_PI_2);
        const {
            assert!(MIN_PITCH_RADIANS == -core::f32::consts::FRAC_PI_2);
            assert!(MAX_PITCH_RADIANS == core::f32::consts::FRAC_PI_2);
        }
    }

    #[test]
    fn near_vertical_pitch_is_not_clamped_away_from_the_poles() {
        let near_straight_up = core::f32::consts::FRAC_PI_2 - 1.0e-5;
        let rig = CameraRig::new(Vec3::ZERO, 0.0, near_straight_up, 10.0);
        assert_close(rig.pitch_radians(), near_straight_up);
    }

    #[test]
    fn exact_vertical_pitch_has_finite_rotation_aligned_basis() {
        for pitch in [MIN_PITCH_RADIANS, MAX_PITCH_RADIANS] {
            let rig = CameraRig::new(Vec3::ZERO, 0.3, pitch, 4.0);
            let basis = rig.basis();
            let rotation = rig.rotation();

            assert!(basis.position.is_finite());
            assert_vec3_close(basis.forward, rotation * Vec3::NEG_Z);
            assert_vec3_close(basis.right, rotation * Vec3::X);
            assert_vec3_close(basis.up, rotation * Vec3::Y);
            assert_close(basis.forward.length(), 1.0);
            assert_close(basis.right.length(), 1.0);
            assert_close(basis.up.length(), 1.0);
        }
    }

    #[test]
    fn pan_scales_with_distance_and_uses_camera_plane_at_identity() {
        let mut rig = CameraRig::new(Vec3::ZERO, 0.0, 0.0, 2.0);
        rig.pan(Vec2::new(10.0, 20.0));

        let scale = PAN_WORLD_UNITS_PER_PIXEL_AT_UNIT_DISTANCE * 2.0;
        assert_vec3_close(rig.target(), Vec3::new(-10.0 * scale, 20.0 * scale, 0.0));
    }

    #[test]
    fn zoom_positive_step_zooms_in_and_negative_step_zooms_out() {
        let mut rig = CameraRig::new(Vec3::ZERO, 0.0, 0.0, 12.0);
        rig.zoom_lines(1.0);
        assert_close(rig.distance(), 10.0);

        rig.zoom_lines(-1.0);
        assert_close(rig.distance(), 12.0);
    }

    #[test]
    fn zoom_is_clamped_at_fixed_minimum_and_maximum() {
        let mut rig = CameraRig::new(Vec3::ZERO, 0.0, 0.0, 12.0);
        rig.zoom_lines(1_000.0);
        assert_close(rig.distance(), MIN_CAMERA_DISTANCE);

        rig.zoom_lines(-1_000.0);
        assert_close(rig.distance(), MAX_CAMERA_DISTANCE);
    }

    #[test]
    fn constructor_and_mutations_apply_distance_clamp() {
        let mut rig = CameraRig::new(Vec3::ZERO, 0.0, 0.0, 0.001);
        assert_close(rig.distance(), MIN_CAMERA_DISTANCE);

        rig.set_distance(1_000.0);
        assert_close(rig.distance(), MAX_CAMERA_DISTANCE);
    }

    #[test]
    fn non_finite_mutations_are_ignored() {
        let mut rig = CameraRig::new(Vec3::ONE, 0.25, -0.25, 10.0);
        let original = rig;

        rig.orbit(Vec2::new(f32::NAN, 0.0));
        rig.pan(Vec2::new(0.0, f32::INFINITY));
        rig.zoom_lines(f32::NAN);
        rig.set_target(Vec3::splat(f32::NAN));
        rig.set_distance(f32::INFINITY);

        assert_eq!(rig, original);
    }

    #[test]
    fn recommended_near_plane_is_positive_and_below_orbit_distance() {
        for distance in [MIN_CAMERA_DISTANCE, 10.0, MAX_CAMERA_DISTANCE] {
            let rig = CameraRig::new(Vec3::ZERO, 0.0, 0.0, distance);
            let near = rig.recommended_near_plane();
            assert!(near.is_finite() && near > 0.0);
            assert!(near < rig.distance());
        }
    }

    #[test]
    fn bounding_sphere_encloses_positions_at_bounds_center() {
        let sphere = BoundingSphere::enclosing_positions(&[
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ])
        .expect("valid positions should produce a sphere");

        assert_vec3_close(sphere.center, Vec3::new(0.0, 1.0, 0.0));
        assert_close(sphere.radius, 2.0_f32.sqrt());
    }

    #[test]
    fn bounding_sphere_rejects_empty_and_non_finite_input() {
        assert!(BoundingSphere::enclosing_positions(&[]).is_none());
        assert!(
            BoundingSphere::enclosing_positions(&[Vec3::ZERO, Vec3::splat(f32::NAN)]).is_none()
        );
    }

    #[test]
    fn framing_distance_uses_vertical_fov_for_square_viewport() {
        let distance = CameraRig::framing_distance(1.0, 60.0_f32.to_radians(), 1.0)
            .expect("valid projection parameters");

        assert_close(distance, FRAME_PADDING / 0.5);
    }

    #[test]
    fn narrow_aspect_ratio_requires_a_larger_framing_distance() {
        let vertical_fov = 60.0_f32.to_radians();
        let square = CameraRig::framing_distance(1.0, vertical_fov, 1.0).unwrap();
        let narrow = CameraRig::framing_distance(1.0, vertical_fov, 0.5).unwrap();

        assert!(
            narrow > square,
            "narrow {narrow} should exceed square {square}"
        );
    }

    #[test]
    fn frame_points_moves_target_to_bounds_center_and_preserves_orientation() {
        let mut rig = CameraRig::new(Vec3::ZERO, 0.3, -0.2, 10.0);
        let original_yaw = rig.yaw_radians();
        let original_pitch = rig.pitch_radians();

        let framed = rig.frame_points(
            &[Vec3::new(-1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)],
            60.0_f32.to_radians(),
            1.0,
        );

        assert!(framed);
        assert_vec3_close(rig.target(), Vec3::ZERO);
        assert_close(rig.yaw_radians(), original_yaw);
        assert_close(rig.pitch_radians(), original_pitch);
        assert!(rig.distance() >= MIN_CAMERA_DISTANCE);
    }

    #[test]
    fn frame_points_rejects_empty_input_without_mutating() {
        let mut rig = CameraRig::new(Vec3::ONE, 0.3, -0.2, 10.0);
        let original = rig;

        assert!(!rig.frame_points(&[], 60.0_f32.to_radians(), 1.0));
        assert_eq!(rig, original);
    }

    #[test]
    fn frame_sphere_saturates_extreme_finite_radius_at_maximum_zoom() {
        let mut rig = CameraRig::new(Vec3::ZERO, 0.0, 0.0, 10.0);
        let framed = rig.frame_sphere(
            BoundingSphere {
                center: Vec3::new(1.0, 2.0, 3.0),
                radius: f32::MAX,
            },
            60.0_f32.to_radians(),
            1.0,
        );

        assert!(framed);
        assert_close(rig.distance(), MAX_CAMERA_DISTANCE);
        assert_vec3_close(rig.target(), Vec3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn framing_distance_rejects_invalid_projection_parameters() {
        assert!(CameraRig::framing_distance(-1.0, 1.0, 1.0).is_none());
        assert!(CameraRig::framing_distance(1.0, 0.0, 1.0).is_none());
        assert!(CameraRig::framing_distance(1.0, core::f32::consts::PI, 1.0).is_none());
        assert!(CameraRig::framing_distance(1.0, 1.0, 0.0).is_none());
        assert!(CameraRig::framing_distance(1.0, f32::NAN, 1.0).is_none());
    }
}
