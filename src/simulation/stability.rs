//! Numerical-stability validation at the force/backend boundary.
//!
//! The canonical force unit at this boundary is **electronvolt per angstrom
//! (eV/Å)**. Backend-specific units must be converted by a future backend
//! adapter before validation. Validation checks shape and finiteness only; it
//! does not calculate forces, does not assess chemical accuracy, and makes no
//! validation claims about any quantum method.

use std::fmt;

use crate::i18n::tr_args;

/// Force component vector layout is `[x, y, z]` in eV/Å.
pub type CartesianForceComponents = [f64; 3];

/// Error encountered while validating a backend force batch.
#[derive(Clone, Debug, PartialEq)]
pub enum ForceValidationError {
    /// The backend returned the wrong number of force vectors.
    WrongLength {
        /// Expected atom/vector count.
        expected: usize,
        /// Actual vector count returned.
        actual: usize,
    },
    /// One force component was NaN or infinite.
    NonFiniteComponent {
        /// Zero-based atom/vector index.
        atom_index: usize,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
        /// Rejected component value in eV/Å.
        value: f64,
    },
}

impl fmt::Display for ForceValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::WrongLength { expected, actual } => tr_args(
                "simulation-error-force-validation-count-mismatch",
                &crate::i18n_args!(
                    "actual" => actual.to_string(),
                    "expected" => expected.to_string(),
                ),
            ),
            Self::NonFiniteComponent {
                atom_index,
                component_index,
                value,
            } => tr_args(
                "simulation-error-force-validation-component-non-finite",
                &crate::i18n_args!(
                    "atom-index" => atom_index.to_string(),
                    "component-index" => component_index.to_string(),
                    "value" => value.to_string(),
                ),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for ForceValidationError {}

/// An immutable copy of a force batch whose length and every component have
/// been validated as finite.
///
/// The existence of this type is a validation proof, not evidence that forces
/// came from a real quantum backend. Test fixtures can construct an empty batch
/// for a zero-atom system through the same validator.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedForceBatch {
    components_electronvolt_per_angstrom: Vec<CartesianForceComponents>,
}

impl ValidatedForceBatch {
    /// Validates and copies a Cartesian force batch in eV/Å.
    ///
    /// Length is checked before scanning components. A wrong-length batch is
    /// rejected even if every supplied component is finite. No part of an
    /// invalid batch may be integrated.
    pub fn from_cartesian_components(
        components_electronvolt_per_angstrom: &[CartesianForceComponents],
        expected_atom_count: usize,
    ) -> Result<Self, ForceValidationError> {
        if components_electronvolt_per_angstrom.len() != expected_atom_count {
            return Err(ForceValidationError::WrongLength {
                expected: expected_atom_count,
                actual: components_electronvolt_per_angstrom.len(),
            });
        }

        for (atom_index, vector) in components_electronvolt_per_angstrom.iter().enumerate() {
            for (component_index, value) in vector.iter().copied().enumerate() {
                if !value.is_finite() {
                    return Err(ForceValidationError::NonFiniteComponent {
                        atom_index,
                        component_index,
                        value,
                    });
                }
            }
        }

        Ok(Self {
            components_electronvolt_per_angstrom: components_electronvolt_per_angstrom.to_vec(),
        })
    }

    /// Number of force vectors.
    pub fn len(&self) -> usize {
        self.components_electronvolt_per_angstrom.len()
    }

    /// Whether the batch is empty. Empty is valid only for a zero-atom system.
    pub fn is_empty(&self) -> bool {
        self.components_electronvolt_per_angstrom.is_empty()
    }

    /// Returns the validated immutable rows in eV/Å.
    pub fn as_slice(&self) -> &[CartesianForceComponents] {
        &self.components_electronvolt_per_angstrom
    }
}

/// Validates a Cartesian force batch in eV/Å.
///
/// This free function is a concise boundary helper equivalent to
/// [`ValidatedForceBatch::from_cartesian_components`].
pub fn validate_cartesian_forces_electronvolt_per_angstrom(
    components: &[CartesianForceComponents],
    expected_atom_count: usize,
) -> Result<ValidatedForceBatch, ForceValidationError> {
    ValidatedForceBatch::from_cartesian_components(components, expected_atom_count)
}

/// Required control response when a non-finite force is detected.
///
/// The single variant is deliberate: there is no mode in which NaN or infinite
/// forces are numerically integrated. Rejection happens before integration,
/// and the affected step is held for explicit retry/recovery rather than being
/// silently skipped.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
pub enum NonFiniteForcePolicy {
    /// Reject the complete force batch before integration and hold the step.
    #[default]
    RejectBeforeIntegrationAndHoldStep,
}

/// Backend-independent numerical-stability decisions used by the simulation
/// control layer.
///
/// This type currently records the non-finite-force decision. Integrator-level
/// position/velocity stability checks require an actual integrator and are
/// intentionally outside this backend-independent boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
pub struct NumericalStabilityPolicy {
    /// Response to NaN or infinite force components.
    pub non_finite_forces: NonFiniteForcePolicy,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_batch_with_expected_length_is_accepted_and_copied() {
        let mut source = vec![[1.0, -2.0, 3.5], [0.0, 0.25, -0.5]];
        let validated = validate_cartesian_forces_electronvolt_per_angstrom(&source, 2).unwrap();

        assert_eq!(validated.len(), 2);
        assert!(!validated.is_empty());
        assert_eq!(validated.as_slice(), source.as_slice());

        source[0][0] = 999.0;
        assert_eq!(
            validated.as_slice()[0][0],
            1.0,
            "validated batch must be a copy"
        );
    }

    #[test]
    fn empty_batch_is_valid_for_zero_atoms() {
        let validated = validate_cartesian_forces_electronvolt_per_angstrom(&[], 0).unwrap();
        assert!(validated.is_empty());
    }

    #[test]
    fn wrong_length_is_rejected_before_component_scanning() {
        let err = validate_cartesian_forces_electronvolt_per_angstrom(&[[f64::NAN, 0.0, 0.0]], 2)
            .unwrap_err();
        assert_eq!(
            err,
            ForceValidationError::WrongLength {
                expected: 2,
                actual: 1
            }
        );
    }

    #[test]
    fn nan_and_infinite_components_are_rejected_with_location() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = validate_cartesian_forces_electronvolt_per_angstrom(
                &[[0.0, 0.0, 0.0], [1.0, value, 3.0]],
                2,
            )
            .unwrap_err();

            match err {
                ForceValidationError::NonFiniteComponent {
                    atom_index,
                    component_index,
                    value: rejected,
                } => {
                    assert_eq!(atom_index, 1);
                    assert_eq!(component_index, 1);
                    if value.is_nan() {
                        assert!(rejected.is_nan());
                    } else {
                        assert_eq!(rejected, value);
                    }
                }
                other => panic!("expected nonfinite rejection, got {other:?}"),
            }
        }
    }

    #[test]
    fn default_policy_rejects_and_holds_nonfinite_force_step() {
        assert_eq!(
            NonFiniteForcePolicy::default(),
            NonFiniteForcePolicy::RejectBeforeIntegrationAndHoldStep
        );
        assert_eq!(
            NumericalStabilityPolicy::default().non_finite_forces,
            NonFiniteForcePolicy::RejectBeforeIntegrationAndHoldStep
        );
    }

    #[test]
    fn force_validation_error_display_matches_default_english_exactly() {
        for (error, expected) in [
            (
                ForceValidationError::WrongLength {
                    expected: 2,
                    actual: 1,
                },
                "force batch has 1 vectors but 2 were expected",
            ),
            (
                ForceValidationError::NonFiniteComponent {
                    atom_index: 1,
                    component_index: 2,
                    value: f64::NAN,
                },
                "force component 2 for atom index 1 must be finite, got NaN",
            ),
        ] {
            assert_eq!(error.to_string(), expected, "variant {error:?}");
            assert!(std::error::Error::source(&error).is_none());
        }
    }
}
