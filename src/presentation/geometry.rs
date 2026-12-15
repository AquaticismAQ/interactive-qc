//! Bevy-math viewport geometry helpers for atoms, bonds, picking and selection cues.
//!
//! # World-unit contract
//!
//! The viewport uses the fixed conversion **1 angstrom (Å) = 1 world unit**.
//! Domain [`Position`] values therefore map to world coordinates without a
//! physical rescaling.  The conversion still validates that the `f64` domain
//! coordinates can be represented as finite Bevy `f32` vectors.
//!
//! # Rendering interpretation
//!
//! Atom and bond dimensions in this module are illustrative viewport styling,
//! not measurements or scientific model parameters.  In particular, a displayed
//! atom radius derived from a sourced covalent radius is only a scaled rendering
//! convenience; it is not a physical atomic radius, not a bond-length
//! prediction, and not a value that should be shown in a scientific inspector.
//! When reference data are unavailable the explicit presentation fallback is
//! marked as such and must not be described as covalent-radius data.
//!
//! # Picking interpretation
//!
//! Hit tests are analytic tests in world space.  They do not sample meshes, do
//! not account for tessellation, and do not perform occlusion queries.  They
//! return the nearest non-negative intersection with the mathematical surface;
//! when a ray starts inside a shape, that is the forward exit intersection.
//! Because [`Ray`] directions are normalized, distances are world units (and
//! therefore angstrom-equivalents under the fixed world-unit contract).  The
//! generated [`PickHit`] values are intended to be passed to
//! [`crate::interaction::picking::resolve_pick`] or
//! [`crate::interaction::picking::ordered_pickable_hits`], which own the
//! deterministic visible/hidden ordering policy.

use crate::i18n::tr;
use std::error::Error;
use std::fmt;

use bevy::math::{Quat, Vec3};

use crate::data::element_by_number;
use crate::domain::Position;
use crate::interaction::ids::{AtomId, BondId};
use crate::interaction::picking::{HitTarget, HitVisibility, PickHit};
use crate::interaction::placement::Ray;

/// Exact viewport conversion: one angstrom is one world unit.
///
/// This is a rendering coordinate convention, not a change to the authoritative
/// domain unit.  Domain positions remain stored in angstroms.
pub const WORLD_UNITS_PER_ANGSTROM: f32 = 1.0;

/// Fixed visual multiplier applied to sourced covalent radii for atom spheres.
///
/// The value `0.4` leaves room for bond cylinders between overlapping atom
/// spheres.  It is a presentation choice only.  It must never be interpreted as
/// a physical scale, uncertainty adjustment, or chemical model parameter.
pub const DEFAULT_COVALENT_RADIUS_DISPLAY_SCALE: f32 = 0.4;

/// Fixed fallback atom display radius in world units.
///
/// This value is used only when no usable sourced covalent radius is available
/// for the element.  It is deliberately a presentation constant, not fabricated
/// reference data and not an estimate of any element's covalent radius.
pub const DEFAULT_FALLBACK_ATOM_DISPLAY_RADIUS_WORLD: f32 = 0.35;

/// Default visible bond-cylinder radius in world units.
///
/// This is an illustrative rendering thickness.  It carries no bond-order or
/// physical meaning.
pub const DEFAULT_BOND_DISPLAY_RADIUS_WORLD: f32 = 0.12;

/// Default radius of the invisible hit capsule for a hidden bond, in world units.
///
/// The target is intentionally thicker than the default drawn bond so a hidden
/// bond remains operable.  It is still a fixed world-space target rather than a
/// screen-space target; integration may choose a different radius when adapting
/// to zoom or accessibility needs.
pub const HIDDEN_BOND_HIT_RADIUS_WORLD: f32 = 0.25;

/// Scale applied to an atom sphere for a selected-atom outline.
///
/// This geometric expansion is a non-color selection cue.  It does not encode
/// element identity, availability, charge, bond order, or scientific state.
pub const SELECTED_ATOM_OUTLINE_SCALE: f32 = 1.12;

/// Scale applied to a bond radius for a selected-bond outline.
///
/// This geometric thickening is a non-color selection cue.  It does not encode
/// bond order, confidence, availability, or scientific state.
pub const SELECTED_BOND_OUTLINE_RADIUS_SCALE: f32 = 1.25;

/// Small fixed numerical tolerance used by cylinder and capsule hit tests.
///
/// At the viewport conversion of 1 Å per world unit this is `1e-5 Å`.  It is
/// used only to avoid dropping intersections that land within floating-point
/// roundoff of a segment endpoint or cap edge; it is not a scientific tolerance.
pub const RAY_HIT_TEST_TOLERANCE_WORLD: f32 = 1.0e-5;

const MIN_VECTOR_LENGTH_SQUARED: f32 = 1.0e-12;
const PARALLEL_RAY_EPSILON: f32 = 1.0e-6;

/// Errors produced by validated viewport geometry construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeometryError {
    /// A domain position could not be represented as a finite `f32` world position.
    PositionNotRepresentable,
    /// A ray origin contained NaN or infinity.
    NonFiniteRayOrigin,
    /// A ray direction was zero, non-finite, or too small to normalize.
    InvalidRayDirection,
    /// A sphere center or segment endpoint contained NaN or infinity.
    NonFinitePoint,
    /// A radius contained NaN or infinity.
    NonFiniteRadius,
    /// A radius was zero or negative.
    NonPositiveRadius,
    /// Segment endpoints were coincident or too close to define a stable orientation.
    CoincidentEndpoints,
    /// A display-radius policy scale or fallback was not finite and positive.
    InvalidRadiusPolicy,
    /// Sourced covalent-radius data were present but not finite and positive.
    InvalidCovalentRadius,
    /// Intermediate or output arithmetic overflowed or otherwise became non-finite.
    NonFiniteCalculation,
}

impl fmt::Display for GeometryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PositionNotRepresentable => write!(
                formatter,
                "{}",
                tr("presentation-domain-position-cannot-be-represented-as-a-finite-world-position")
            ),
            Self::NonFiniteRayOrigin => write!(
                formatter,
                "{}",
                tr("presentation-geometry-error-ray-origin-not-finite")
            ),
            Self::InvalidRayDirection => write!(
                formatter,
                "{}",
                tr("presentation-ray-direction-is-zero-non-finite-or-too-small-to")
            ),
            Self::NonFinitePoint => write!(
                formatter,
                "{}",
                tr("presentation-geometry-error-point-or-endpoint-not-finite")
            ),
            Self::NonFiniteRadius => write!(
                formatter,
                "{}",
                tr("presentation-geometry-error-radius-not-finite")
            ),
            Self::NonPositiveRadius => write!(
                formatter,
                "{}",
                tr("presentation-geometry-error-radius-not-positive")
            ),
            Self::CoincidentEndpoints => write!(
                formatter,
                "{}",
                tr("presentation-segment-endpoints-are-coincident-or-too-close-to-orient")
            ),
            Self::InvalidRadiusPolicy => write!(
                formatter,
                "{}",
                tr("presentation-display-radius-policy-values-must-be-finite-and-positive")
            ),
            Self::InvalidCovalentRadius => write!(
                formatter,
                "{}",
                tr("presentation-sourced-covalent-radius-must-be-finite-and-positive")
            ),
            Self::NonFiniteCalculation => {
                write!(
                    formatter,
                    "{}",
                    tr("presentation-geometry-error-calculation-not-finite")
                )
            }
        }
    }
}

impl Error for GeometryError {}

/// Converts one authoritative domain position to a viewport world position.
///
/// The fixed conversion is **1 Å = 1 world unit**.  The conversion is performed
/// from the domain's finite `f64` coordinates to Bevy's finite `f32` vector.
/// Very small values may lose precision or round to zero as an inherent `f32`
/// representation limitation, but values that round to NaN or infinity are
/// rejected.
pub fn atom_world_position(position: Position) -> Result<Vec3, GeometryError> {
    let scale = f64::from(WORLD_UNITS_PER_ANGSTROM);
    let world = Vec3::new(
        (position.x().value() * scale) as f32,
        (position.y().value() * scale) as f32,
        (position.z().value() * scale) as f32,
    );
    if world.is_finite() {
        Ok(world)
    } else {
        Err(GeometryError::PositionNotRepresentable)
    }
}

/// Converts positions in input order, returning an error for the first
/// unrepresentable position.
///
/// This helper performs no reordering, deduplication, or ID assignment.  Callers
/// that need stable IDs should zip the output with the same ordered input
/// records used to generate it.
pub fn atom_world_positions(positions: &[Position]) -> Result<Vec<Vec3>, GeometryError> {
    positions.iter().copied().map(atom_world_position).collect()
}

/// Converts two domain positions into bond endpoint world positions.
///
/// The endpoints are returned in input order.  This conversion permits equal
/// endpoints; use [`bond_cylinder_transform`] or the cylinder/capsule hit tests
/// when a non-zero oriented segment is required.
pub fn bond_world_endpoints(
    first: Position,
    second: Position,
) -> Result<(Vec3, Vec3), GeometryError> {
    Ok((atom_world_position(first)?, atom_world_position(second)?))
}

/// Whether a display radius came from sourced reference data or fallback styling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomDisplayRadiusSource {
    /// The radius is the presentation-scaled central covalent-radius value from
    /// the packaged Cordero et al.-derived reference table.
    ///
    /// Even in this case the displayed value remains illustrative; it is not a
    /// measurement of the rendered atom's physical size.
    SourcedCovalentRadius,
    /// Reference data were unavailable, so the explicit presentation fallback
    /// radius was used.  This fallback must not be displayed as scientific data.
    PresentationFallback,
}

/// A validated atom display radius and its presentation provenance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtomDisplayRadius {
    /// Radius in viewport world units.
    pub radius_world: f32,
    /// Whether the radius came from a scaled sourced covalent radius or the
    /// explicit presentation-only fallback.
    pub source: AtomDisplayRadiusSource,
}

impl AtomDisplayRadius {
    /// Whether this radius is presentation fallback rather than reference-data-derived.
    pub const fn is_presentation_fallback(self) -> bool {
        matches!(self.source, AtomDisplayRadiusSource::PresentationFallback)
    }
}

/// Policy controlling illustrative atom display radii.
///
/// A valid policy has a finite positive covalent-radius scale and a finite
/// positive fallback radius.  The default policy uses
/// [`DEFAULT_COVALENT_RADIUS_DISPLAY_SCALE`] and
/// [`DEFAULT_FALLBACK_ATOM_DISPLAY_RADIUS_WORLD`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtomDisplayRadiusPolicy {
    covalent_radius_scale: f32,
    fallback_radius_world: f32,
}

impl AtomDisplayRadiusPolicy {
    /// Creates a validated radius policy.
    pub fn new(
        covalent_radius_scale: f32,
        fallback_radius_world: f32,
    ) -> Result<Self, GeometryError> {
        if !covalent_radius_scale.is_finite()
            || covalent_radius_scale <= 0.0
            || !fallback_radius_world.is_finite()
            || fallback_radius_world <= 0.0
        {
            return Err(GeometryError::InvalidRadiusPolicy);
        }
        Ok(Self {
            covalent_radius_scale,
            fallback_radius_world,
        })
    }

    /// Visual scale applied to sourced covalent radii.
    pub const fn covalent_radius_scale(self) -> f32 {
        self.covalent_radius_scale
    }

    /// Presentation-only fallback radius in world units.
    pub const fn fallback_radius_world(self) -> f32 {
        self.fallback_radius_world
    }

    /// Computes a display radius from an optional sourced covalent radius in angstroms.
    ///
    /// `None` means the reference data are unavailable and produces the explicit
    /// presentation-only fallback.  `Some` must be finite and positive; invalid
    /// data are rejected rather than silently replaced with an invented value.
    /// The result may be zero only through `f32` underflow, in which case it is
    /// rejected because it cannot define usable viewport geometry.
    pub fn radius_from_covalent_radius(
        self,
        covalent_radius_angstrom: Option<f64>,
    ) -> Result<AtomDisplayRadius, GeometryError> {
        let Some(radius_angstrom) = covalent_radius_angstrom else {
            return Ok(AtomDisplayRadius {
                radius_world: self.fallback_radius_world,
                source: AtomDisplayRadiusSource::PresentationFallback,
            });
        };
        if !radius_angstrom.is_finite() || radius_angstrom <= 0.0 {
            return Err(GeometryError::InvalidCovalentRadius);
        }

        let scaled = radius_angstrom * f64::from(self.covalent_radius_scale);
        let radius_world = scaled as f32;
        if !radius_world.is_finite() || radius_world <= 0.0 {
            return Err(GeometryError::NonFiniteCalculation);
        }
        Ok(AtomDisplayRadius {
            radius_world,
            source: AtomDisplayRadiusSource::SourcedCovalentRadius,
        })
    }

    /// Computes an atom display radius for an atomic number using the packaged
    /// periodic-table data.
    ///
    /// Elements outside the packaged table, and represented elements for which
    /// Cordero et al. provide no covalent radius, use the explicit presentation
    /// fallback.  This fallback is not a claim about the element.  Backend
    /// support is deliberately irrelevant here: this is viewport sizing only.
    pub fn radius_for_atomic_number(
        self,
        atomic_number: u16,
    ) -> Result<AtomDisplayRadius, GeometryError> {
        let covalent_radius = u8::try_from(atomic_number)
            .ok()
            .and_then(element_by_number)
            .and_then(|element| element.covalent_radius)
            .map(|radius| radius.radius_angstrom);
        self.radius_from_covalent_radius(covalent_radius)
    }
}

impl Default for AtomDisplayRadiusPolicy {
    fn default() -> Self {
        Self {
            covalent_radius_scale: DEFAULT_COVALENT_RADIUS_DISPLAY_SCALE,
            fallback_radius_world: DEFAULT_FALLBACK_ATOM_DISPLAY_RADIUS_WORLD,
        }
    }
}

/// One validated ray/surface intersection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayIntersection {
    /// Non-negative distance along the normalized ray in world units.
    pub distance: f32,
    /// World-space surface point at [`Self::distance`].
    pub point: Vec3,
}

/// Intersects a ray with a sphere.
///
/// The nearest forward surface intersection is returned.  If the ray starts
/// inside the sphere, the forward exit intersection is returned rather than a
/// zero-distance hit.  Invalid radii and non-finite centers are errors, not
/// misses.
pub fn ray_sphere_intersection(
    ray: Ray,
    center: Vec3,
    radius: f32,
) -> Result<Option<RayIntersection>, GeometryError> {
    let ray = validate_ray(ray)?;
    validate_point(center)?;
    validate_radius(radius)?;
    ray_sphere_distance_validated(ray, center, radius)?
        .map(|distance| intersection_at(ray, distance))
        .transpose()
}

/// Intersects a ray with a closed finite cylinder.
///
/// The cylinder has flat circular end caps at `first` and `second`.  Both the
/// curved side and caps are hit surfaces.  Endpoints must be finite and far
/// enough apart to define a stable axis; the radius must be finite and positive.
/// If the ray starts inside the cylinder, the forward exit surface is returned.
pub fn ray_cylinder_intersection(
    ray: Ray,
    first: Vec3,
    second: Vec3,
    radius: f32,
) -> Result<Option<RayIntersection>, GeometryError> {
    let ray = validate_ray(ray)?;
    validate_radius(radius)?;
    ray_cylinder_distance_validated(ray, first, second, radius)?
        .map(|distance| intersection_at(ray, distance))
        .transpose()
}

/// Intersects a ray with a capsule.
///
/// The capsule consists of the cylindrical shaft between `first` and `second`
/// plus spherical caps of the same radius centered at both endpoints.  Unlike
/// [`ray_cylinder_intersection`], the flat end planes are not independent hit
/// surfaces; rounded cap surfaces are used instead.  If the ray starts inside
/// the capsule, the forward exit surface is returned.
pub fn ray_capsule_intersection(
    ray: Ray,
    first: Vec3,
    second: Vec3,
    radius: f32,
) -> Result<Option<RayIntersection>, GeometryError> {
    let ray = validate_ray(ray)?;
    validate_radius(radius)?;
    ray_capsule_distance_validated(ray, first, second, radius)?
        .map(|distance| intersection_at(ray, distance))
        .transpose()
}

/// Generates a visible atom [`PickHit`] for a ray/sphere intersection.
///
/// The generated hit has [`HitVisibility::Visible`].  This function does not
/// decide whether the atom is occluded by other geometry; nearest-visible
/// ordering is intentionally owned by the interaction picking resolver.
pub fn ray_atom_sphere_hit(
    ray: Ray,
    atom: AtomId,
    center: Vec3,
    radius: f32,
) -> Result<Option<PickHit>, GeometryError> {
    Ok(ray_sphere_intersection(ray, center, radius)?
        .map(|hit| PickHit::visible(HitTarget::Atom(atom), hit.distance)))
}

/// Whether a bond hit target represents drawn or hidden bond geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BondHitVisibility {
    /// The bond geometry is visible and participates in the ordinary visible tier.
    Visible,
    /// The bond geometry is hidden and may be selected only as the interaction
    /// layer's hidden-bond fallback tier.
    HiddenBond,
}

impl BondHitVisibility {
    /// Interaction-layer visibility representation for this bond target.
    pub const fn hit_visibility(self) -> HitVisibility {
        match self {
            Self::Visible => HitVisibility::Visible,
            Self::HiddenBond => HitVisibility::HiddenBond,
        }
    }

    const fn pick_hit(self, bond: BondId, distance: f32) -> PickHit {
        match self {
            Self::Visible => PickHit::visible(HitTarget::Bond(bond), distance),
            Self::HiddenBond => PickHit::hidden_bond(bond, distance),
        }
    }
}

/// Generates a visible or hidden-bond [`PickHit`] from a ray/cylinder test.
///
/// Use this for a bond rendered as a flat-ended cylinder, with
/// [`BondHitVisibility::Visible`] when that geometry is drawn and
/// [`BondHitVisibility::HiddenBond`] when the same logical bond needs a hidden
/// fallback target.  The function itself does not choose visibility; callers
/// must reflect the actual display state so hidden hits cannot masquerade as
/// visible geometry.
pub fn ray_cylinder_bond_hit(
    ray: Ray,
    bond: BondId,
    first: Vec3,
    second: Vec3,
    radius: f32,
    visibility: BondHitVisibility,
) -> Result<Option<PickHit>, GeometryError> {
    Ok(ray_cylinder_intersection(ray, first, second, radius)?
        .map(|hit| visibility.pick_hit(bond, hit.distance)))
}

/// Generates a visible or hidden-bond [`PickHit`] from a ray/capsule test.
///
/// A capsule is usually preferable for hidden targets because its rounded ends
/// remain usable near atom centers.  As with the cylinder helper, callers must
/// supply the representation matching the bond's actual display state.
pub fn ray_capsule_bond_hit(
    ray: Ray,
    bond: BondId,
    first: Vec3,
    second: Vec3,
    radius: f32,
    visibility: BondHitVisibility,
) -> Result<Option<PickHit>, GeometryError> {
    Ok(ray_capsule_intersection(ray, first, second, radius)?
        .map(|hit| visibility.pick_hit(bond, hit.distance)))
}

/// Transform data for rendering a bond as a cylinder between two points.
///
/// `scale` assumes a canonical cylinder mesh that is centered at the origin,
/// extends for one unit along local `+Y`, and has radius one in local X/Z.
/// Under that convention `scale` is `(radius, length, radius)`.  If a mesh has
/// different authored dimensions, use `midpoint`, `direction`, `length` and
/// `radius` directly instead of applying `scale` blindly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondCylinderTransform {
    /// Center point of the segment in world coordinates.
    pub midpoint: Vec3,
    /// Unit direction from the first endpoint toward the second endpoint.
    pub direction: Vec3,
    /// Segment length in world units.
    pub length: f32,
    /// Desired rendered cylinder radius in world units.
    pub radius: f32,
    /// Rotation taking local `+Y` to [`Self::direction`].
    pub rotation: Quat,
    /// Scale for a canonical unit-radius, unit-height, Y-aligned cylinder mesh.
    pub scale: Vec3,
}

/// Computes midpoint, orientation, length and canonical scale for a bond cylinder.
///
/// Endpoint order determines the sign of `direction`; reversed endpoints produce
/// a different orientation quaternion but the same geometric cylinder.  For
/// deterministic animation and mesh state, callers should pass endpoints in a
/// stable order such as the interaction snapshot's ordered bond endpoints.
pub fn bond_cylinder_transform(
    first: Vec3,
    second: Vec3,
    radius: f32,
) -> Result<BondCylinderTransform, GeometryError> {
    validate_radius(radius)?;
    let (direction, length) = segment_axis(first, second)?;
    let midpoint = first * 0.5 + second * 0.5;
    if !midpoint.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }

    let rotation = Quat::from_rotation_arc(Vec3::Y, direction);
    if !rotation.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    let scale = Vec3::new(radius, length, radius);
    if !scale.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }

    Ok(BondCylinderTransform {
        midpoint,
        direction,
        length,
        radius,
        rotation,
        scale,
    })
}

/// Scales an atom radius for the non-color selected-atom outline cue.
///
/// Input and output are world units.  Non-finite multiplication is rejected.
pub fn selected_atom_outline_radius(radius_world: f32) -> Result<f32, GeometryError> {
    scaled_outline_radius(radius_world, SELECTED_ATOM_OUTLINE_SCALE)
}

/// Scales a bond radius for the non-color selected-bond outline cue.
///
/// Input and output are world units.  Non-finite multiplication is rejected.
pub fn selected_bond_outline_radius(radius_world: f32) -> Result<f32, GeometryError> {
    scaled_outline_radius(radius_world, SELECTED_BOND_OUTLINE_RADIUS_SCALE)
}

fn scaled_outline_radius(radius_world: f32, scale: f32) -> Result<f32, GeometryError> {
    validate_radius(radius_world)?;
    let scaled = radius_world * scale;
    if scaled.is_finite() && scaled > 0.0 {
        Ok(scaled)
    } else {
        Err(GeometryError::NonFiniteCalculation)
    }
}

fn validate_ray(ray: Ray) -> Result<Ray, GeometryError> {
    if !ray.origin.is_finite() {
        return Err(GeometryError::NonFiniteRayOrigin);
    }
    let direction_length_squared = ray.direction.length_squared();
    if !ray.direction.is_finite()
        || !direction_length_squared.is_finite()
        || direction_length_squared <= MIN_VECTOR_LENGTH_SQUARED
    {
        return Err(GeometryError::InvalidRayDirection);
    }
    let direction = ray.direction.normalize();
    if !direction.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    Ok(Ray {
        origin: ray.origin,
        direction,
    })
}

fn validate_point(point: Vec3) -> Result<(), GeometryError> {
    if point.is_finite() {
        Ok(())
    } else {
        Err(GeometryError::NonFinitePoint)
    }
}

fn validate_radius(radius: f32) -> Result<(), GeometryError> {
    if !radius.is_finite() {
        Err(GeometryError::NonFiniteRadius)
    } else if radius <= 0.0 {
        Err(GeometryError::NonPositiveRadius)
    } else {
        Ok(())
    }
}

fn intersection_at(ray: Ray, distance: f32) -> Result<RayIntersection, GeometryError> {
    if !distance.is_finite() || distance < 0.0 {
        return Err(GeometryError::NonFiniteCalculation);
    }
    let distance = if distance == 0.0 { 0.0 } else { distance };
    let point = ray.origin + ray.direction * distance;
    if !point.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    Ok(RayIntersection { distance, point })
}

fn update_nearest(best: &mut Option<f32>, candidate: f32) {
    if candidate < 0.0 {
        return;
    }
    let replace = match *best {
        Some(current) => candidate < current,
        None => true,
    };
    if replace {
        *best = Some(candidate);
    }
}

fn ray_sphere_distance_validated(
    ray: Ray,
    center: Vec3,
    radius: f32,
) -> Result<Option<f32>, GeometryError> {
    let Some((enter, exit)) = ray_sphere_intersection_distances(ray, center, radius)? else {
        return Ok(None);
    };

    if enter >= 0.0 {
        Ok(Some(enter))
    } else if exit >= 0.0 {
        Ok(Some(exit))
    } else {
        Ok(None)
    }
}

fn ray_sphere_intersection_distances(
    ray: Ray,
    center: Vec3,
    radius: f32,
) -> Result<Option<(f32, f32)>, GeometryError> {
    let center_offset = center - ray.origin;
    if !center_offset.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    let projected_center = center_offset.dot(ray.direction);
    if !projected_center.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    let closest_offset = center_offset - ray.direction * projected_center;
    if !closest_offset.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }

    let closest_distance_squared = closest_offset.length_squared();
    let radius_squared = radius * radius;
    if !closest_distance_squared.is_finite() || !radius_squared.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    if closest_distance_squared > radius_squared {
        return Ok(None);
    }

    let half_chord = (radius_squared - closest_distance_squared).max(0.0).sqrt();
    let enter = projected_center - half_chord;
    let exit = projected_center + half_chord;
    if !enter.is_finite() || !exit.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    Ok(Some((enter, exit)))
}

fn segment_axis(first: Vec3, second: Vec3) -> Result<(Vec3, f32), GeometryError> {
    validate_point(first)?;
    validate_point(second)?;
    let axis = second - first;
    if !axis.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    let length_squared = axis.length_squared();
    if !length_squared.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    if length_squared <= MIN_VECTOR_LENGTH_SQUARED {
        return Err(GeometryError::CoincidentEndpoints);
    }
    let length = length_squared.sqrt();
    let direction = axis / length;
    if !length.is_finite() || !direction.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    Ok((direction, length))
}

fn ray_cylinder_distance_validated(
    ray: Ray,
    first: Vec3,
    second: Vec3,
    radius: f32,
) -> Result<Option<f32>, GeometryError> {
    let (axis, length) = segment_axis(first, second)?;
    let mut best = ray_cylinder_side_distance(ray, first, axis, length, radius)?;

    for cap_center in [first, second] {
        if let Some(distance) = ray_cylinder_cap_distance(ray, cap_center, axis, radius)? {
            update_nearest(&mut best, distance);
        }
    }
    Ok(best)
}

fn ray_cylinder_side_distance(
    ray: Ray,
    first: Vec3,
    axis: Vec3,
    length: f32,
    radius: f32,
) -> Result<Option<f32>, GeometryError> {
    let origin_offset = ray.origin - first;
    if !origin_offset.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    let ray_axial = ray.direction.dot(axis);
    let origin_axial = origin_offset.dot(axis);
    if !ray_axial.is_finite() || !origin_axial.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }

    let radial_direction = ray.direction - axis * ray_axial;
    let radial_offset = origin_offset - axis * origin_axial;
    if !radial_direction.is_finite() || !radial_offset.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }

    let quadratic_a = radial_direction.length_squared();
    if !quadratic_a.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    if quadratic_a == 0.0 {
        // Parallel to the axis: the curved side has no finite entry/exit root.
        return Ok(None);
    }

    let quadratic_half_b = radial_direction.dot(radial_offset);
    let quadratic_c = radial_offset.length_squared() - radius * radius;
    if !quadratic_half_b.is_finite() || !quadratic_c.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }

    let mut discriminant = quadratic_half_b * quadratic_half_b - quadratic_a * quadratic_c;
    if !discriminant.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    let discriminant_tolerance = RAY_HIT_TEST_TOLERANCE_WORLD * RAY_HIT_TEST_TOLERANCE_WORLD;
    if discriminant < -discriminant_tolerance {
        return Ok(None);
    }
    if discriminant < 0.0 {
        discriminant = 0.0;
    }

    let discriminant_sqrt = discriminant.sqrt();
    let near = (-quadratic_half_b - discriminant_sqrt) / quadratic_a;
    let far = (-quadratic_half_b + discriminant_sqrt) / quadratic_a;
    if !near.is_finite() || !far.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }

    let mut best = None;
    for distance in [near, far] {
        if distance < 0.0 {
            continue;
        }
        let axial = origin_axial + ray_axial * distance;
        if !axial.is_finite() {
            return Err(GeometryError::NonFiniteCalculation);
        }
        if axial >= -RAY_HIT_TEST_TOLERANCE_WORLD && axial <= length + RAY_HIT_TEST_TOLERANCE_WORLD
        {
            update_nearest(&mut best, distance);
        }
    }
    Ok(best)
}

fn ray_cylinder_cap_distance(
    ray: Ray,
    cap_center: Vec3,
    axis: Vec3,
    radius: f32,
) -> Result<Option<f32>, GeometryError> {
    let denominator = ray.direction.dot(axis);
    if !denominator.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    if denominator.abs() <= PARALLEL_RAY_EPSILON {
        return Ok(None);
    }

    let center_offset = cap_center - ray.origin;
    if !center_offset.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    let numerator = center_offset.dot(axis);
    if !numerator.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    let distance = numerator / denominator;
    if !distance.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    if distance < 0.0 {
        return Ok(None);
    }

    let point = ray.origin + ray.direction * distance;
    let radial_offset = point - cap_center;
    if !point.is_finite() || !radial_offset.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    let radial_squared = radial_offset.length_squared();
    let radial_limit = radius + RAY_HIT_TEST_TOLERANCE_WORLD;
    let radial_limit_squared = radial_limit * radial_limit;
    if !radial_squared.is_finite() || !radial_limit_squared.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    if radial_squared <= radial_limit_squared {
        Ok(Some(distance))
    } else {
        Ok(None)
    }
}

fn ray_capsule_distance_validated(
    ray: Ray,
    first: Vec3,
    second: Vec3,
    radius: f32,
) -> Result<Option<f32>, GeometryError> {
    let (axis, length) = segment_axis(first, second)?;
    let mut best = ray_cylinder_side_distance(ray, first, axis, length, radius)?;

    // Endpoint spheres overlap the cylindrical shaft. Count only their outward
    // hemispheres; the inward hemisphere is interior to the capsule union and
    // is not a visible or hittable surface.
    for (center, outward_direction) in [(first, -axis), (second, axis)] {
        if let Some((enter, exit)) = ray_sphere_intersection_distances(ray, center, radius)? {
            for distance in [enter, exit] {
                if distance < 0.0 {
                    continue;
                }
                let point = ray.origin + ray.direction * distance;
                if !point.is_finite() {
                    return Err(GeometryError::NonFiniteCalculation);
                }
                let outward_coordinate = (point - center).dot(outward_direction);
                if !outward_coordinate.is_finite() {
                    return Err(GeometryError::NonFiniteCalculation);
                }
                if outward_coordinate >= -RAY_HIT_TEST_TOLERANCE_WORLD {
                    update_nearest(&mut best, distance);
                }
            }
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interaction::picking::{ordered_pickable_hits, resolve_pick};

    fn test_ray(origin: Vec3, direction: Vec3) -> Ray {
        Ray::new(origin, direction).expect("test ray should be valid")
    }

    fn assert_vec3_close(actual: Vec3, expected: Vec3, tolerance: f32) {
        assert!(
            (actual - expected).length() <= tolerance,
            "actual {actual:?} differed from expected {expected:?}"
        );
    }

    fn z_bond_endpoints() -> (Vec3, Vec3) {
        (Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 0.0, 1.0))
    }

    #[test]
    fn domain_position_maps_one_angstrom_to_one_world_unit() {
        let position = Position::new(1.25, -2.5, 3.75).unwrap();

        let world = atom_world_position(position).unwrap();

        assert_eq!(world, Vec3::new(1.25, -2.5, 3.75));
    }

    #[test]
    fn domain_positions_batch_preserves_input_order() {
        let positions = [
            Position::new(0.0, 1.0, 2.0).unwrap(),
            Position::new(-3.0, 4.0, -5.0).unwrap(),
        ];

        let world = atom_world_positions(&positions).unwrap();

        assert_eq!(
            world,
            vec![Vec3::new(0.0, 1.0, 2.0), Vec3::new(-3.0, 4.0, -5.0)]
        );
    }

    #[test]
    fn bond_world_endpoints_convert_in_input_order() {
        let first = Position::new(1.0, 0.0, 0.0).unwrap();
        let second = Position::new(0.0, 2.0, 0.0).unwrap();

        let endpoints = bond_world_endpoints(first, second).unwrap();

        assert_eq!(endpoints.0, Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(endpoints.1, Vec3::new(0.0, 2.0, 0.0));
    }

    #[test]
    fn unrepresentable_domain_position_is_rejected() {
        let position = Position::new(f64::MAX, 0.0, 0.0).unwrap();

        assert_eq!(
            atom_world_position(position),
            Err(GeometryError::PositionNotRepresentable)
        );
    }

    #[test]
    fn radius_policy_uses_sourced_hydrogen_covalent_radius() {
        let policy = AtomDisplayRadiusPolicy::default();

        let radius = policy.radius_for_atomic_number(1).unwrap();

        let expected = (0.31_f64 * f64::from(DEFAULT_COVALENT_RADIUS_DISPLAY_SCALE)) as f32;
        assert!((radius.radius_world - expected).abs() <= f32::EPSILON);
        assert_eq!(
            radius.source,
            AtomDisplayRadiusSource::SourcedCovalentRadius
        );
        assert!(!radius.is_presentation_fallback());
    }

    #[test]
    fn radius_policy_uses_explicit_fallback_when_reference_radius_is_absent() {
        let policy = AtomDisplayRadiusPolicy::default();

        for atomic_number in [97, 119, 999, u16::MAX] {
            let radius = policy.radius_for_atomic_number(atomic_number).unwrap();
            assert_eq!(
                radius.radius_world,
                DEFAULT_FALLBACK_ATOM_DISPLAY_RADIUS_WORLD
            );
            assert_eq!(radius.source, AtomDisplayRadiusSource::PresentationFallback);
            assert!(radius.is_presentation_fallback());
        }
    }

    #[test]
    fn radius_policy_none_means_fallback_not_scientific_data() {
        let radius = AtomDisplayRadiusPolicy::default()
            .radius_from_covalent_radius(None)
            .unwrap();

        assert_eq!(
            radius,
            AtomDisplayRadius {
                radius_world: DEFAULT_FALLBACK_ATOM_DISPLAY_RADIUS_WORLD,
                source: AtomDisplayRadiusSource::PresentationFallback,
            }
        );
    }

    #[test]
    fn radius_policy_rejects_invalid_policy_values() {
        for scale in [f32::NAN, f32::INFINITY, 0.0, -1.0] {
            assert_eq!(
                AtomDisplayRadiusPolicy::new(scale, 0.5),
                Err(GeometryError::InvalidRadiusPolicy)
            );
        }
        for fallback in [f32::NAN, f32::NEG_INFINITY, 0.0, -1.0] {
            assert_eq!(
                AtomDisplayRadiusPolicy::new(0.4, fallback),
                Err(GeometryError::InvalidRadiusPolicy)
            );
        }
    }

    #[test]
    fn radius_policy_rejects_invalid_sourced_radii() {
        let policy = AtomDisplayRadiusPolicy::default();

        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.1] {
            assert_eq!(
                policy.radius_from_covalent_radius(Some(invalid)),
                Err(GeometryError::InvalidCovalentRadius)
            );
        }
    }

    #[test]
    fn radius_policy_rejects_unrepresentable_scaled_radius() {
        let policy = AtomDisplayRadiusPolicy::new(f32::MAX, 0.5).unwrap();

        assert_eq!(
            policy.radius_from_covalent_radius(Some(f64::MAX)),
            Err(GeometryError::NonFiniteCalculation)
        );
    }

    #[test]
    fn sphere_hit_is_front_surface_distance_and_point() {
        let ray = test_ray(Vec3::new(0.0, 0.0, -5.0), Vec3::Z);

        let hit = ray_sphere_intersection(ray, Vec3::ZERO, 1.0)
            .unwrap()
            .unwrap();

        assert_eq!(hit.distance, 4.0);
        assert_vec3_close(hit.point, Vec3::new(0.0, 0.0, -1.0), 1.0e-6);
    }

    #[test]
    fn sphere_hit_from_inside_is_forward_exit_surface() {
        let ray = test_ray(Vec3::ZERO, Vec3::X);

        let hit = ray_sphere_intersection(ray, Vec3::ZERO, 2.0)
            .unwrap()
            .unwrap();

        assert_eq!(hit.distance, 2.0);
        assert_vec3_close(hit.point, Vec3::new(2.0, 0.0, 0.0), 1.0e-6);
    }

    #[test]
    fn sphere_tangent_hit_is_deterministic() {
        let ray = test_ray(Vec3::new(1.0, 0.0, -5.0), Vec3::Z);

        let hit = ray_sphere_intersection(ray, Vec3::ZERO, 1.0)
            .unwrap()
            .unwrap();

        assert_eq!(hit.distance, 5.0);
        assert_vec3_close(hit.point, Vec3::new(1.0, 0.0, 0.0), 1.0e-6);
    }

    #[test]
    fn sphere_behind_ray_is_a_miss() {
        let ray = test_ray(Vec3::new(0.0, 0.0, 5.0), Vec3::Z);

        assert_eq!(ray_sphere_intersection(ray, Vec3::ZERO, 1.0), Ok(None));
    }

    #[test]
    fn sphere_hit_validates_center_radius_and_ray() {
        let ray = test_ray(Vec3::new(0.0, 0.0, -5.0), Vec3::Z);

        assert_eq!(
            ray_sphere_intersection(ray, Vec3::new(f32::NAN, 0.0, 0.0), 1.0),
            Err(GeometryError::NonFinitePoint)
        );
        assert_eq!(
            ray_sphere_intersection(ray, Vec3::ZERO, f32::NAN),
            Err(GeometryError::NonFiniteRadius)
        );
        assert_eq!(
            ray_sphere_intersection(ray, Vec3::ZERO, 0.0),
            Err(GeometryError::NonPositiveRadius)
        );
        assert_eq!(
            ray_sphere_intersection(
                Ray {
                    origin: Vec3::new(f32::INFINITY, 0.0, 0.0),
                    direction: Vec3::Z,
                },
                Vec3::ZERO,
                1.0,
            ),
            Err(GeometryError::NonFiniteRayOrigin)
        );
        assert_eq!(
            ray_sphere_intersection(
                Ray {
                    origin: Vec3::ZERO,
                    direction: Vec3::ZERO,
                },
                Vec3::ZERO,
                1.0,
            ),
            Err(GeometryError::InvalidRayDirection)
        );
    }

    #[test]
    fn atom_hit_contains_stable_atom_target_and_visible_representation() {
        let atom = AtomId::new(42);
        let ray = test_ray(Vec3::new(0.0, 0.0, -5.0), Vec3::Z);

        let hit = ray_atom_sphere_hit(ray, atom, Vec3::ZERO, 1.0)
            .unwrap()
            .unwrap();

        assert_eq!(hit.target, HitTarget::Atom(atom));
        assert_eq!(hit.visibility, HitVisibility::Visible);
        assert_eq!(hit.distance, 4.0);
    }

    #[test]
    fn cylinder_hit_includes_curved_side() {
        let (first, second) = z_bond_endpoints();
        let ray = test_ray(Vec3::new(0.0, -5.0, 0.0), Vec3::Y);

        let hit = ray_cylinder_intersection(ray, first, second, 0.5)
            .unwrap()
            .unwrap();

        assert_eq!(hit.distance, 4.5);
        assert_vec3_close(hit.point, Vec3::new(0.0, -0.5, 0.0), 1.0e-6);
    }

    #[test]
    fn cylinder_hit_includes_flat_end_cap() {
        let (first, second) = z_bond_endpoints();
        let ray = test_ray(Vec3::new(0.0, 0.0, -5.0), Vec3::Z);

        let hit = ray_cylinder_intersection(ray, first, second, 0.5)
            .unwrap()
            .unwrap();

        assert_eq!(hit.distance, 4.0);
        assert_vec3_close(hit.point, Vec3::new(0.0, 0.0, -1.0), 1.0e-6);
    }

    #[test]
    fn cylinder_hit_from_inside_uses_forward_exit_cap() {
        let (first, second) = z_bond_endpoints();
        let ray = test_ray(Vec3::ZERO, Vec3::Z);

        let hit = ray_cylinder_intersection(ray, first, second, 0.5)
            .unwrap()
            .unwrap();

        assert_eq!(hit.distance, 1.0);
        assert_vec3_close(hit.point, Vec3::new(0.0, 0.0, 1.0), 1.0e-6);
    }

    #[test]
    fn cylinder_misses_beyond_segment_end() {
        let (first, second) = z_bond_endpoints();
        let ray = test_ray(Vec3::new(0.0, -5.0, 2.0), Vec3::Y);

        assert_eq!(ray_cylinder_intersection(ray, first, second, 0.5), Ok(None));
    }

    #[test]
    fn cylinder_parallel_outside_radius_is_a_miss() {
        let (first, second) = z_bond_endpoints();
        let ray = test_ray(Vec3::new(1.0, 0.0, -5.0), Vec3::Z);

        assert_eq!(ray_cylinder_intersection(ray, first, second, 0.5), Ok(None));
    }

    #[test]
    fn cylinder_validates_inputs() {
        let ray = test_ray(Vec3::new(0.0, 0.0, -5.0), Vec3::Z);

        assert_eq!(
            ray_cylinder_intersection(ray, Vec3::new(f32::NAN, 0.0, 0.0), Vec3::Z, 0.5,),
            Err(GeometryError::NonFinitePoint)
        );
        assert_eq!(
            ray_cylinder_intersection(ray, Vec3::ZERO, Vec3::ZERO, 0.5),
            Err(GeometryError::CoincidentEndpoints)
        );
        assert_eq!(
            ray_cylinder_intersection(ray, Vec3::ZERO, Vec3::Z, f32::INFINITY),
            Err(GeometryError::NonFiniteRadius)
        );
        assert_eq!(
            ray_cylinder_intersection(ray, Vec3::ZERO, Vec3::Z, -0.1),
            Err(GeometryError::NonPositiveRadius)
        );
    }

    #[test]
    fn capsule_end_hit_is_rounded_not_flat() {
        let (first, second) = z_bond_endpoints();
        let ray = test_ray(Vec3::new(0.0, 0.0, -5.0), Vec3::Z);

        let hit = ray_capsule_intersection(ray, first, second, 0.5)
            .unwrap()
            .unwrap();

        assert_eq!(hit.distance, 3.5);
        assert_vec3_close(hit.point, Vec3::new(0.0, 0.0, -1.5), 1.0e-6);
    }

    #[test]
    fn capsule_inside_axis_exit_uses_rounded_cap() {
        let (first, second) = z_bond_endpoints();
        let ray = test_ray(Vec3::ZERO, Vec3::Z);

        let hit = ray_capsule_intersection(ray, first, second, 0.5)
            .unwrap()
            .unwrap();

        assert_eq!(hit.distance, 1.5);
        assert_vec3_close(hit.point, Vec3::new(0.0, 0.0, 1.5), 1.0e-6);
    }

    #[test]
    fn capsule_side_hit_matches_cylinder_shaft() {
        let (first, second) = z_bond_endpoints();
        let ray = test_ray(Vec3::new(0.0, -5.0, 0.0), Vec3::Y);

        let hit = ray_capsule_intersection(ray, first, second, 0.5)
            .unwrap()
            .unwrap();

        assert_eq!(hit.distance, 4.5);
        assert_vec3_close(hit.point, Vec3::new(0.0, -0.5, 0.0), 1.0e-6);
    }

    #[test]
    fn bond_hit_visibility_is_reflected_in_pick_hit() {
        let (first, second) = z_bond_endpoints();
        let bond = BondId::new(9);
        let ray = test_ray(Vec3::new(0.0, -5.0, 0.0), Vec3::Y);

        let visible =
            ray_cylinder_bond_hit(ray, bond, first, second, 0.5, BondHitVisibility::Visible)
                .unwrap()
                .unwrap();
        let hidden =
            ray_cylinder_bond_hit(ray, bond, first, second, 0.5, BondHitVisibility::HiddenBond)
                .unwrap()
                .unwrap();

        assert_eq!(visible.target, HitTarget::Bond(bond));
        assert_eq!(visible.visibility, HitVisibility::Visible);
        assert_eq!(hidden.target, HitTarget::Bond(bond));
        assert_eq!(hidden.visibility, HitVisibility::HiddenBond);
        assert_eq!(visible.distance, hidden.distance);
        assert_eq!(
            BondHitVisibility::HiddenBond.hit_visibility(),
            HitVisibility::HiddenBond
        );
    }

    #[test]
    fn capsule_bond_hit_can_be_hidden_fallback() {
        let (first, second) = z_bond_endpoints();
        let bond = BondId::new(11);
        let ray = test_ray(Vec3::new(0.0, 0.0, -5.0), Vec3::Z);

        let hit = ray_capsule_bond_hit(
            ray,
            bond,
            first,
            second,
            HIDDEN_BOND_HIT_RADIUS_WORLD,
            BondHitVisibility::HiddenBond,
        )
        .unwrap()
        .unwrap();

        assert_eq!(hit.target, HitTarget::Bond(bond));
        assert_eq!(hit.visibility, HitVisibility::HiddenBond);
        assert_eq!(hit.distance, 5.0 - 1.0 - HIDDEN_BOND_HIT_RADIUS_WORLD);
    }

    #[test]
    fn exact_atom_and_bond_distance_tie_is_compatible_with_resolve_pick() {
        let atom = AtomId::new(2);
        let bond = BondId::new(1);
        let ray = test_ray(Vec3::new(0.0, 0.0, -5.0), Vec3::Z);
        let atom_hit = ray_atom_sphere_hit(ray, atom, Vec3::ZERO, 1.0)
            .unwrap()
            .unwrap();
        let bond_hit = ray_cylinder_bond_hit(
            ray,
            bond,
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            1.0,
            BondHitVisibility::Visible,
        )
        .unwrap()
        .unwrap();
        assert_eq!(atom_hit.distance, bond_hit.distance);

        let resolved = resolve_pick(&[bond_hit, atom_hit]).unwrap();
        let ordered = ordered_pickable_hits(&[bond_hit, atom_hit]);

        assert_eq!(resolved.target, HitTarget::Atom(atom));
        assert_eq!(ordered[0].target, HitTarget::Atom(atom));
        assert_eq!(ordered[1].target, HitTarget::Bond(bond));
    }

    #[test]
    fn identical_atom_hits_tie_break_by_stable_id() {
        let first_atom = AtomId::new(1);
        let second_atom = AtomId::new(2);
        let ray = test_ray(Vec3::new(0.0, 0.0, -5.0), Vec3::Z);
        let first_hit = ray_atom_sphere_hit(ray, first_atom, Vec3::ZERO, 1.0)
            .unwrap()
            .unwrap();
        let second_hit = ray_atom_sphere_hit(ray, second_atom, Vec3::ZERO, 1.0)
            .unwrap()
            .unwrap();

        let ordered = ordered_pickable_hits(&[second_hit, first_hit]);

        assert_eq!(ordered[0].target, HitTarget::Atom(first_atom));
        assert_eq!(ordered[1].target, HitTarget::Atom(second_atom));
    }

    #[test]
    fn visible_hit_wins_over_nearer_hidden_bond_fallback() {
        let atom = AtomId::new(1);
        let bond = BondId::new(1);
        let visible = PickHit::visible(HitTarget::Atom(atom), 10.0);
        let hidden = PickHit::hidden_bond(bond, 0.5);

        let resolved = resolve_pick(&[hidden, visible]).unwrap();

        assert_eq!(resolved.target, HitTarget::Atom(atom));
        assert_eq!(resolved.visibility, HitVisibility::Visible);
    }

    #[test]
    fn bond_cylinder_transform_handles_y_aligned_segment() {
        let transform = bond_cylinder_transform(Vec3::ZERO, Vec3::new(0.0, 2.0, 0.0), 0.2).unwrap();

        assert_eq!(transform.midpoint, Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(transform.direction, Vec3::Y);
        assert_eq!(transform.length, 2.0);
        assert_eq!(transform.radius, 0.2);
        assert_eq!(transform.scale, Vec3::new(0.2, 2.0, 0.2));
        assert_vec3_close(transform.rotation * Vec3::Y, Vec3::Y, 1.0e-6);
    }

    #[test]
    fn bond_cylinder_transform_orients_diagonal_segment() {
        let transform =
            bond_cylinder_transform(Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 6.0, 3.0), 0.25)
                .unwrap();

        assert_vec3_close(transform.midpoint, Vec3::new(2.5, 4.0, 3.0), 1.0e-6);
        assert_vec3_close(transform.direction, Vec3::new(0.6, 0.8, 0.0), 1.0e-6);
        assert_eq!(transform.length, 5.0);
        assert_vec3_close(transform.rotation * Vec3::Y, transform.direction, 1.0e-6);
    }

    #[test]
    fn bond_cylinder_transform_handles_opposite_y_direction() {
        let transform = bond_cylinder_transform(Vec3::new(0.0, 2.0, 0.0), Vec3::ZERO, 0.2).unwrap();

        assert_eq!(transform.direction, Vec3::NEG_Y);
        assert!(transform.rotation.is_finite());
        assert_vec3_close(transform.rotation * Vec3::Y, Vec3::NEG_Y, 1.0e-6);
    }

    #[test]
    fn bond_cylinder_transform_validates_inputs() {
        assert_eq!(
            bond_cylinder_transform(Vec3::ZERO, Vec3::ZERO, 0.2),
            Err(GeometryError::CoincidentEndpoints)
        );
        assert_eq!(
            bond_cylinder_transform(Vec3::ZERO, Vec3::Z, 0.0),
            Err(GeometryError::NonPositiveRadius)
        );
        assert_eq!(
            bond_cylinder_transform(Vec3::new(f32::NAN, 0.0, 0.0), Vec3::Z, 0.2),
            Err(GeometryError::NonFinitePoint)
        );
    }

    #[test]
    fn selection_outline_constants_are_finite_geometric_cues() {
        assert!(SELECTED_ATOM_OUTLINE_SCALE.is_finite());
        assert!(SELECTED_BOND_OUTLINE_RADIUS_SCALE.is_finite());
        const {
            assert!(SELECTED_ATOM_OUTLINE_SCALE > 1.0);
            assert!(SELECTED_BOND_OUTLINE_RADIUS_SCALE > 1.0);
        }
    }

    #[test]
    fn selection_outline_radius_helpers_apply_fixed_scales() {
        assert_eq!(selected_atom_outline_radius(0.5), Ok(0.5 * 1.12));
        assert_eq!(selected_bond_outline_radius(0.1), Ok(0.1 * 1.25));
    }

    #[test]
    fn selection_outline_radius_helpers_validate_inputs() {
        assert_eq!(
            selected_atom_outline_radius(f32::NAN),
            Err(GeometryError::NonFiniteRadius)
        );
        assert_eq!(
            selected_bond_outline_radius(0.0),
            Err(GeometryError::NonPositiveRadius)
        );
        assert_eq!(
            selected_atom_outline_radius(f32::MAX),
            Err(GeometryError::NonFiniteCalculation)
        );
    }

    #[test]
    fn fixed_bond_radius_constants_are_presentation_only_and_valid() {
        assert!(DEFAULT_BOND_DISPLAY_RADIUS_WORLD.is_finite());
        assert!(HIDDEN_BOND_HIT_RADIUS_WORLD.is_finite());
        const {
            assert!(DEFAULT_BOND_DISPLAY_RADIUS_WORLD > 0.0);
            assert!(HIDDEN_BOND_HIT_RADIUS_WORLD > DEFAULT_BOND_DISPLAY_RADIUS_WORLD);
        }
    }
}
