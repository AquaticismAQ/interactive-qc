//! Placement-only display-sphere overlap validation.
//!
//! Atom placement uses the same analytic display spheres as rendering and
//! picking.  A candidate placement is rejected when its sphere touches or
//! overlaps the sphere of any existing atom: tangency is included, so the
//! center separation must be strictly greater than the sum of the two display
//! radii.  Inputs are the finite `f32` world centers and `f32` display radii
//! used by presentation, widened exactly to `f64` for the comparison.  No
//! additional epsilon, slop, scientific collision radius, or physical atomic
//! radius is introduced.
//!
//! This is a viewport interaction rule only.  Display radii are illustrative
//! (`0.4` times a sourced covalent radius when available, otherwise the
//! explicit presentation fallback), not physical atomic radii, bond-length
//! rules, uncertainty measures, or backend constraints.  The rule is enforced
//! for atom creation placement only; it does not claim to prevent overlaps
//! produced by manual movement, dynamics, or loaded scenes.

use crate::i18n::{tr, tr_args};
use bevy::math::Vec3;

use crate::domain::{AtomId, ChemicalScene};
use crate::presentation::geometry::{AtomDisplayRadiusPolicy, GeometryError, atom_world_position};

/// Exact user/document-facing statement of the placement overlap rule.
pub fn display_sphere_placement_rule() -> String {
    tr("placement-overlap-display-sphere-rule")
}

/// Deterministic details for the first display-sphere overlap found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisplaySphereOverlap {
    /// Existing atom whose display sphere touches/overlaps the candidate.
    pub existing_atom: AtomId,
    /// Center separation in viewport world units.
    pub center_separation_world: f64,
    /// Sum of candidate and existing display radii in viewport world units.
    ///
    /// Placement requires a center separation strictly greater than this value.
    pub radius_sum_world: f64,
    /// Candidate display radius in viewport world units.
    pub candidate_radius_world: f32,
    /// Existing atom display radius in viewport world units.
    pub existing_radius_world: f32,
}

impl core::fmt::Display for DisplaySphereOverlap {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            formatter,
            "{}",
            tr_args(
                "placement-overlap-touching-sphere",
                &crate::i18n_args!(
                    "atom" => self.existing_atom.to_string(),
                    "separation" => format!("{:.6}", self.center_separation_world),
                    "radius-sum" => format!("{:.6}", self.radius_sum_world),
                    "candidate-radius" => format!("{:.6}", self.candidate_radius_world),
                    "existing-radius" => format!("{:.6}", self.existing_radius_world),
                ),
            )
        )
    }
}

/// Errors produced while checking placement display-sphere overlap.
#[derive(Debug, Clone, PartialEq)]
pub enum PlacementOverlapCheckError {
    /// The candidate center was NaN or infinite.
    NonFiniteCandidateCenter,
    /// The candidate element has no usable display radius under the active policy.
    CandidateRadiusUnavailable(GeometryError),
    /// An existing atom's center or radius could not be evaluated.  This fails
    /// closed because skipping it could falsely certify a placement as
    /// non-overlapping.
    ExistingGeometryUnavailable {
        /// Existing atom whose geometry failed evaluation.
        atom_id: AtomId,
        /// Exact geometry conversion/radius error.
        error: GeometryError,
    },
    /// The deterministic first touching/overlapping sphere in stable atom-ID order.
    Overlap(DisplaySphereOverlap),
}

impl core::fmt::Display for PlacementOverlapCheckError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let text = match self {
            Self::NonFiniteCandidateCenter => {
                tr("placement-overlap-error-nonfinite-candidate-center")
            }
            Self::CandidateRadiusUnavailable(error) => tr_args(
                "placement-overlap-error-candidate-radius-unavailable",
                &crate::i18n_args!("error" => error.to_string()),
            ),
            Self::ExistingGeometryUnavailable { atom_id, error } => tr_args(
                "placement-overlap-error-existing-geometry-unavailable",
                &crate::i18n_args!(
                    "atom-id" => atom_id.to_string(),
                    "error" => error.to_string(),
                ),
            ),
            Self::Overlap(overlap) => overlap.to_string(),
        };
        formatter.write_str(&text)
    }
}

impl std::error::Error for PlacementOverlapCheckError {}

/// Compares two closed display spheres using the documented placement rule.
///
/// Returns `true` when the spheres touch or overlap (`distance <= r1 + r2`).
/// Inputs are widened exactly to `f64`; no extra tolerance is applied.
pub fn display_spheres_touch_or_overlap(
    first_center: Vec3,
    first_radius: f32,
    second_center: Vec3,
    second_radius: f32,
) -> Result<bool, GeometryError> {
    if !first_center.is_finite() || !second_center.is_finite() {
        return Err(GeometryError::NonFinitePoint);
    }
    if !first_radius.is_finite() || !second_radius.is_finite() {
        return Err(GeometryError::NonFiniteRadius);
    }
    if first_radius <= 0.0 || second_radius <= 0.0 {
        return Err(GeometryError::NonPositiveRadius);
    }

    let dx = f64::from(first_center.x) - f64::from(second_center.x);
    let dy = f64::from(first_center.y) - f64::from(second_center.y);
    let dz = f64::from(first_center.z) - f64::from(second_center.z);
    let distance = (dx * dx + dy * dy + dz * dz).sqrt();
    let radius_sum = f64::from(first_radius) + f64::from(second_radius);
    if !distance.is_finite() || !radius_sum.is_finite() {
        return Err(GeometryError::NonFiniteCalculation);
    }
    Ok(distance <= radius_sum)
}

/// Evaluates a candidate placement against every existing atom in stable ID order.
///
/// `Ok(None)` means the candidate sphere neither touches nor overlaps any
/// existing sphere.  Geometry conversion/radius failures fail closed as errors
/// rather than being skipped.  The radius policy must be the same policy used
/// by the rendering/picking integration whose placement is being validated.
pub fn first_display_sphere_overlap(
    scene: &ChemicalScene,
    candidate_atomic_number: u16,
    candidate_center: Vec3,
    radius_policy: AtomDisplayRadiusPolicy,
) -> Result<Option<DisplaySphereOverlap>, PlacementOverlapCheckError> {
    if !candidate_center.is_finite() {
        return Err(PlacementOverlapCheckError::NonFiniteCandidateCenter);
    }
    let candidate_radius = radius_policy
        .radius_for_atomic_number(candidate_atomic_number)
        .map_err(PlacementOverlapCheckError::CandidateRadiusUnavailable)?;

    let mut atoms: Vec<_> = scene.atoms().collect();
    atoms.sort_by_key(|atom| atom.id());
    for atom in atoms {
        let center = atom_world_position(atom.position()).map_err(|error| {
            PlacementOverlapCheckError::ExistingGeometryUnavailable {
                atom_id: atom.id(),
                error,
            }
        })?;
        let radius = radius_policy
            .radius_for_atomic_number(atom.species().z())
            .map_err(
                |error| PlacementOverlapCheckError::ExistingGeometryUnavailable {
                    atom_id: atom.id(),
                    error,
                },
            )?;
        let overlaps = display_spheres_touch_or_overlap(
            candidate_center,
            candidate_radius.radius_world,
            center,
            radius.radius_world,
        )
        .map_err(
            |error| PlacementOverlapCheckError::ExistingGeometryUnavailable {
                atom_id: atom.id(),
                error,
            },
        )?;
        if overlaps {
            let dx = f64::from(candidate_center.x) - f64::from(center.x);
            let dy = f64::from(candidate_center.y) - f64::from(center.y);
            let dz = f64::from(candidate_center.z) - f64::from(center.z);
            return Ok(Some(DisplaySphereOverlap {
                existing_atom: atom.id(),
                center_separation_world: (dx * dx + dy * dy + dz * dz).sqrt(),
                radius_sum_world: f64::from(candidate_radius.radius_world)
                    + f64::from(radius.radius_world),
                candidate_radius_world: candidate_radius.radius_world,
                existing_radius_world: radius.radius_world,
            }));
        }
    }
    Ok(None)
}

/// Formats a validation failure with the concise rule explanation needed for
/// understandable placement feedback.
pub fn placement_overlap_failure_message(error: &PlacementOverlapCheckError) -> String {
    tr_args(
        "placement-overlap-failure-message",
        &crate::i18n_args!(
            "error" => error.to_string(),
            "rule" => display_sphere_placement_rule(),
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{
        AtomSpec, CommandEffect, DomainCommand, MultiplicitySelection, NuclearSpecies, Position,
        Velocity,
    };

    fn add_atom(
        scene: &mut ChemicalScene,
        protons: u16,
        neutrons: u16,
        position: Position,
    ) -> AtomId {
        let species = NuclearSpecies::new(protons, neutrons).expect("valid test species");
        let outcome = scene
            .apply_command(DomainCommand::add_atom(
                AtomSpec::neutral(species, position, Velocity::zero()),
                MultiplicitySelection::AutomaticLowestValid,
            ))
            .expect("valid test atom addition");
        match outcome.effect() {
            CommandEffect::AtomAdded { atom_id } => *atom_id,
            other => panic!("unexpected test effect: {other:?}"),
        }
    }

    fn add_hydrogen(scene: &mut ChemicalScene, x: f64) -> AtomId {
        add_atom(
            scene,
            1,
            0,
            Position::new(x, 0.0, 0.0).expect("finite test position"),
        )
    }

    fn hydrogen_radius() -> f32 {
        AtomDisplayRadiusPolicy::default()
            .radius_for_atomic_number(1)
            .expect("hydrogen display radius")
            .radius_world
    }

    #[test]
    fn exact_coincidence_is_rejected_as_overlap() {
        let mut scene = ChemicalScene::new();
        let existing = add_hydrogen(&mut scene, 0.0);

        let error =
            first_display_sphere_overlap(&scene, 1, Vec3::ZERO, AtomDisplayRadiusPolicy::default())
                .expect("geometry evaluates")
                .expect("coincident atoms overlap");

        assert_eq!(error.existing_atom, existing);
        assert_eq!(error.center_separation_world, 0.0);
    }

    #[test]
    fn tangency_is_rejected_and_just_outside_is_accepted() {
        let radius = hydrogen_radius();
        let tangent_distance = f64::from(radius) * 2.0;
        for (distance, expected) in [
            (tangent_distance * 0.999, true),
            (tangent_distance, true),
            (tangent_distance * 1.001, false),
        ] {
            let mut scene = ChemicalScene::new();
            add_hydrogen(&mut scene, 0.0);
            let result = first_display_sphere_overlap(
                &scene,
                1,
                Vec3::new(distance as f32, 0.0, 0.0),
                AtomDisplayRadiusPolicy::default(),
            )
            .expect("geometry evaluates");
            assert_eq!(
                result.is_some(),
                expected,
                "distance {distance} overlap expectation"
            );
        }
    }

    #[test]
    fn mixed_element_rule_uses_scaled_display_radii_not_raw_covalent_radii() {
        let policy = AtomDisplayRadiusPolicy::default();
        let hydrogen = policy.radius_for_atomic_number(1).unwrap().radius_world;
        let carbon = policy.radius_for_atomic_number(6).unwrap().radius_world;
        let display_threshold = f64::from(hydrogen) + f64::from(carbon);
        assert!(display_threshold < 1.07);

        let mut scene = ChemicalScene::new();
        add_atom(&mut scene, 6, 6, Position::new(0.0, 0.0, 0.0).unwrap());
        let result = first_display_sphere_overlap(
            &scene,
            1,
            Vec3::new((display_threshold * 1.001) as f32, 0.0, 0.0),
            policy,
        )
        .expect("geometry evaluates");
        assert!(result.is_none());
    }

    #[test]
    fn multiple_overlaps_are_reported_in_stable_atom_id_order() {
        let mut scene = ChemicalScene::new();
        let first = add_hydrogen(&mut scene, 0.0);
        add_hydrogen(&mut scene, 0.01);

        let overlap =
            first_display_sphere_overlap(&scene, 1, Vec3::ZERO, AtomDisplayRadiusPolicy::default())
                .unwrap()
                .expect("both atoms overlap");

        assert_eq!(overlap.existing_atom, first);
    }

    #[test]
    fn unrepresentable_existing_geometry_fails_closed() {
        let mut scene = ChemicalScene::new();
        let atom = add_hydrogen(&mut scene, 0.0);
        scene
            .apply_command(DomainCommand::move_atom(
                atom,
                Position::new(1.0e308, 0.0, 0.0).expect("finite huge test position"),
            ))
            .expect("finite huge positions are domain-valid");

        let error = first_display_sphere_overlap(
            &scene,
            1,
            Vec3::new(5.0, 0.0, 0.0),
            AtomDisplayRadiusPolicy::default(),
        )
        .expect_err("the unrepresentable atom must not be silently skipped");

        assert!(matches!(
            error,
            PlacementOverlapCheckError::ExistingGeometryUnavailable { atom_id, .. }
                if atom_id == atom
        ));
    }

    #[test]
    fn localized_overlap_errors_preserve_exact_default_english_wording() {
        assert_eq!(
            PlacementOverlapCheckError::NonFiniteCandidateCenter.to_string(),
            "candidate placement center is not finite"
        );
        assert_eq!(
            PlacementOverlapCheckError::CandidateRadiusUnavailable(
                GeometryError::NonPositiveRadius
            )
            .to_string(),
            "candidate atom display radius cannot be evaluated: radius must be positive"
        );
        let atom = AtomId::new(7).expect("nonzero test atom id");
        assert_eq!(
            PlacementOverlapCheckError::ExistingGeometryUnavailable {
                atom_id: atom,
                error: GeometryError::NonFinitePoint,
            }
            .to_string(),
            format!(
                "display-sphere overlap cannot be checked for {atom}: point or endpoint is not finite"
            )
        );
    }

    #[test]
    fn sphere_predicate_has_no_hidden_epsilon() {
        let tangent = display_spheres_touch_or_overlap(Vec3::ZERO, 0.25, Vec3::X * 0.5, 0.25)
            .expect("valid tangent spheres");
        let separated =
            display_spheres_touch_or_overlap(Vec3::ZERO, 0.25, Vec3::X * 0.500_001, 0.25)
                .expect("valid separated spheres");
        assert!(tangent);
        assert!(!separated);
    }
}
