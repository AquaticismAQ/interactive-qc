//! Maxwell–Boltzmann initial velocity sampling.
//!
//! Each Cartesian velocity component is sampled independently from a normal
//! distribution with mean zero and standard deviation `sqrt(k_B T / m)`. The
//! public velocity unit is **angstrom per femtosecond (Å/fs)**. Mass input is
//! the mass of a neutral atom in unified atomic mass units (u); an integer mass
//! number is not an exact atomic mass and is not accepted as a substitute.
//!
//! [`AtomicMass`] admits only finite positive values and [`Kelvin`] admits only
//! finite non-negative values, so invalid physical inputs are rejected before
//! they can reach the sampling functions. The exact SI Boltzmann constant,
//! CODATA 2022 unified atomic mass unit conversion, and Å/fs conversion are
//! shared through [`crate::simulation::units`] so related simulation-unit
//! calculations cannot drift numerically.
//!
//! These functions are intended for atom creation only. They deliberately do
//! not accept an atom identifier or mutable atom record, so this module exposes
//! no operation that resamples the velocity of an already existing atom.

use std::fmt;

use crate::domain::Velocity;
use crate::i18n::tr_args;
use crate::simulation::rng::Xoshiro256StarStar;
use crate::simulation::units::{
    AtomicMass, BOLTZMANN_CONSTANT_J_PER_K, Kelvin, METERS_PER_SECOND_TO_ANGSTROM_PER_FEMTOSECOND,
    QuantityError, UNIFIED_ATOMIC_MASS_UNIT_KG,
};
use serde::{Deserialize, Serialize};

/// Binding initial-velocity temperature: 298.15 K.
pub const INITIAL_TEMPERATURE_KELVIN: f64 = 298.15;

/// Validated Cartesian velocity in angstrom per femtosecond (Å/fs).
///
/// This representation is a thin simulation-layer wrapper around the domain
/// [`Velocity`] type. It preserves convenient scalar component access for
/// sampling/adapters while guaranteeing the same finite-component invariant and
/// providing a zero-cost conversion back to the domain representation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct VelocityVectorAngstromPerFemtosecond(Velocity);

impl VelocityVectorAngstromPerFemtosecond {
    /// Constructs a finite velocity vector from components in Å/fs.
    pub fn new(x: f64, y: f64, z: f64) -> Result<Self, QuantityError> {
        Velocity::new(x, y, z)
            .map(Self)
            .map_err(|_| QuantityError::NonFinite)
    }

    /// Wraps an already validated domain velocity.
    pub const fn from_domain_velocity(velocity: Velocity) -> Self {
        Self(velocity)
    }

    /// Returns the wrapped domain velocity.
    pub const fn to_domain_velocity(self) -> Velocity {
        self.0
    }

    /// X component in Å/fs.
    pub const fn x(self) -> f64 {
        self.0.x().value()
    }

    /// Y component in Å/fs.
    pub const fn y(self) -> f64 {
        self.0.y().value()
    }

    /// Z component in Å/fs.
    pub const fn z(self) -> f64 {
        self.0.z().value()
    }

    /// Returns `[x, y, z]` in Å/fs.
    pub const fn as_array(self) -> [f64; 3] {
        [self.x(), self.y(), self.z()]
    }
}

impl From<VelocityVectorAngstromPerFemtosecond> for Velocity {
    fn from(velocity: VelocityVectorAngstromPerFemtosecond) -> Self {
        velocity.to_domain_velocity()
    }
}

impl From<Velocity> for VelocityVectorAngstromPerFemtosecond {
    fn from(velocity: Velocity) -> Self {
        Self::from_domain_velocity(velocity)
    }
}

/// Numerical failure while calculating a width or sampling a velocity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaxwellSamplingError {
    /// Floating-point overflow or underflow made the component width unusable.
    NonFiniteComponentWidth,
    /// A finite width combined with a random normal variate produced a
    /// non-representable velocity component.
    NonFiniteVelocityComponent,
}

impl fmt::Display for MaxwellSamplingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::NonFiniteComponentWidth => tr_args(
                "simulation-error-maxwell-component-width-unrepresentable",
                &crate::i18n_args!("algorithm" => "Maxwell-Boltzmann"),
            ),
            Self::NonFiniteVelocityComponent => tr_args(
                "simulation-error-maxwell-sampled-velocity-component-non-finite",
                &crate::i18n_args!("algorithm" => "Maxwell-Boltzmann"),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for MaxwellSamplingError {}

/// Returns the one-component Maxwell–Boltzmann standard deviation in Å/fs.
///
/// This is the width of each independent Cartesian velocity component, not the
/// mean speed and not the width of the speed magnitude distribution.
///
/// Mathematically, for mass `m_u` in u and temperature `T` in kelvin,
///
/// ```text
/// sigma = 1e-5 * sqrt((k_B / u_kg) * (T / m_u))
/// ```
///
/// where the leading `1e-5` converts m/s to Å/fs. The implementation evaluates
/// the equivalent form `1e-5 * sqrt(k_B / u_kg) * sqrt(T) / sqrt(m_u)`. This
/// avoids spurious underflow from first converting very small positive masses
/// to kilograms and avoids spurious overflow from forming `T / m_u` before the
/// square root. If the resulting positive width cannot be represented as a
/// finite `f64`, the function returns
/// [`MaxwellSamplingError::NonFiniteComponentWidth`] rather than NaN or
/// infinity.
pub fn component_sigma_angstrom_per_fs(
    neutral_atomic_mass: AtomicMass,
    temperature: Kelvin,
) -> Result<f64, MaxwellSamplingError> {
    let temperature_kelvin = temperature.as_f64();
    if temperature_kelvin == 0.0 {
        return Ok(0.0);
    }

    let mass_u = neutral_atomic_mass.as_atomic_mass_units();
    let width_coefficient_angstrom_per_fs =
        (BOLTZMANN_CONSTANT_J_PER_K / UNIFIED_ATOMIC_MASS_UNIT_KG).sqrt()
            * METERS_PER_SECOND_TO_ANGSTROM_PER_FEMTOSECOND;
    let sigma = width_coefficient_angstrom_per_fs * temperature_kelvin.sqrt() / mass_u.sqrt();

    // A positive-temperature width whose closest representation is zero or
    // infinity cannot correctly scale a finite standard-normal sample.
    if !sigma.is_finite() || sigma == 0.0 {
        return Err(MaxwellSamplingError::NonFiniteComponentWidth);
    }
    Ok(sigma)
}

/// Samples three independent initial velocity components at 298.15 K.
///
/// The input mass is the neutral atomic mass in unified atomic mass units. The
/// returned value is a validated velocity representation in Å/fs that converts
/// directly to the domain [`Velocity`] type. Call this once when creating an
/// atom; the API intentionally has no atom mutation or resampling operation.
pub fn sample_initial_velocity_components(
    neutral_atomic_mass: AtomicMass,
    rng: &mut Xoshiro256StarStar,
) -> Result<VelocityVectorAngstromPerFemtosecond, MaxwellSamplingError> {
    let temperature = Kelvin::new(INITIAL_TEMPERATURE_KELVIN)
        .expect("the binding initial temperature constant is valid");
    sample_velocity_components(neutral_atomic_mass, temperature, rng)
}

/// Samples three independent Maxwell–Boltzmann velocity components at an
/// explicitly supplied temperature.
///
/// Each component consumes fresh randomness; no normal variate is cached or
/// shared between components. Even at zero temperature, three normal draws are
/// consumed and discarded before returning zero velocity. This keeps random
/// stream consumption dependent on the number of sampling calls rather than on
/// the thermodynamic width, which makes replay behavior explicit when a scene
/// creation script later changes temperature inputs.
///
/// The returned value is a validated velocity representation in Å/fs that
/// converts directly to the domain [`Velocity`] type.
pub fn sample_velocity_components(
    neutral_atomic_mass: AtomicMass,
    temperature: Kelvin,
    rng: &mut Xoshiro256StarStar,
) -> Result<VelocityVectorAngstromPerFemtosecond, MaxwellSamplingError> {
    let sigma = component_sigma_angstrom_per_fs(neutral_atomic_mass, temperature)?;

    if sigma == 0.0 {
        // The zero-temperature distribution is degenerate. Consume the same
        // three fresh variates as a nonzero-temperature sample, but return the
        // canonical positive-zero domain velocity rather than signed zeros
        // produced by multiplication.
        let _ = rng.standard_normal();
        let _ = rng.standard_normal();
        let _ = rng.standard_normal();
        return Ok(VelocityVectorAngstromPerFemtosecond::from_domain_velocity(
            Velocity::zero(),
        ));
    }

    // Deliberately draw all three variates before constructing the result. A
    // numerical overflow therefore cannot change how much randomness a sampling
    // call consumes.
    let x = sigma * rng.standard_normal();
    let y = sigma * rng.standard_normal();
    let z = sigma * rng.standard_normal();

    VelocityVectorAngstromPerFemtosecond::new(x, y, z)
        .map_err(|_| MaxwellSamplingError::NonFiniteVelocityComponent)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::units::QuantityError;

    fn components(velocity: VelocityVectorAngstromPerFemtosecond) -> [f64; 3] {
        velocity.as_array()
    }

    fn approx_eq(a: f64, b: f64, tolerance: f64) {
        assert!(
            (a - b).abs() <= tolerance,
            "{a} and {b} differ by more than {tolerance}"
        );
    }

    #[test]
    fn invalid_mass_and_temperature_values_are_rejected() {
        assert_eq!(
            AtomicMass::new(f64::NAN),
            Err(QuantityError::NonFinite),
            "NaN mass"
        );
        assert_eq!(
            AtomicMass::new(f64::INFINITY),
            Err(QuantityError::NonFinite),
            "infinite mass"
        );
        assert_eq!(
            AtomicMass::new(0.0),
            Err(QuantityError::NonPositive),
            "zero mass"
        );
        assert_eq!(
            AtomicMass::new(-1.0),
            Err(QuantityError::NonPositive),
            "negative mass"
        );

        assert_eq!(
            Kelvin::new(f64::NAN),
            Err(QuantityError::NonFinite),
            "NaN temperature"
        );
        assert_eq!(
            Kelvin::new(f64::INFINITY),
            Err(QuantityError::NonFinite),
            "infinite temperature"
        );
        assert_eq!(
            Kelvin::new(-1.0),
            Err(QuantityError::Negative),
            "negative temperature"
        );
        assert!(
            Kelvin::new(0.0).is_ok(),
            "zero temperature is valid and produces a degenerate distribution"
        );
    }

    #[test]
    fn velocity_vector_wraps_domain_velocity_and_validates_components() {
        let velocity = VelocityVectorAngstromPerFemtosecond::new(1.0, -2.0, 3.0).unwrap();
        assert_eq!(velocity.as_array(), [1.0, -2.0, 3.0]);

        let domain_velocity = velocity.to_domain_velocity();
        assert_eq!(domain_velocity.x().value(), 1.0);
        assert_eq!(domain_velocity.y().value(), -2.0);
        assert_eq!(domain_velocity.z().value(), 3.0);
        assert_eq!(
            VelocityVectorAngstromPerFemtosecond::from_domain_velocity(domain_velocity),
            velocity
        );
        let converted: Velocity = velocity.into();
        assert_eq!(converted, domain_velocity);

        let encoded = serde_json::to_string(&velocity).unwrap();
        let decoded: VelocityVectorAngstromPerFemtosecond = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, velocity);

        assert_eq!(
            VelocityVectorAngstromPerFemtosecond::new(0.0, f64::NAN, 0.0),
            Err(QuantityError::NonFinite)
        );
        assert!(
            serde_json::from_str::<VelocityVectorAngstromPerFemtosecond>(
                r#"{"x":0.0,"y":"NaN","z":0.0}"#
            )
            .is_err()
        );
    }

    #[test]
    fn one_u_sigma_at_initial_temperature_has_expected_magnitude() {
        let sigma = component_sigma_angstrom_per_fs(
            AtomicMass::new(1.0).unwrap(),
            Kelvin::new(INITIAL_TEMPERATURE_KELVIN).unwrap(),
        )
        .unwrap();

        // CODATA 2022 constants give approximately 1574.47 m/s for one u at
        // 298.15 K. In the domain velocity unit this is 1.57447e-2 Å/fs. The
        // broad tolerance is intentional: this is a scale/unit check, not a
        // bitwise floating-point oracle.
        assert!(
            (sigma - 1.57447e-2).abs() < 5.0e-6,
            "sigma in Å/fs was {sigma}"
        );
    }

    #[test]
    fn sigma_scales_with_temperature_and_inverse_square_root_of_mass() {
        let mass_one = AtomicMass::new(1.0).unwrap();
        let mass_four = AtomicMass::new(4.0).unwrap();
        let temperature = Kelvin::new(INITIAL_TEMPERATURE_KELVIN).unwrap();
        let four_temperature = Kelvin::new(4.0 * INITIAL_TEMPERATURE_KELVIN).unwrap();

        let base = component_sigma_angstrom_per_fs(mass_one, temperature).unwrap();
        let heavy = component_sigma_angstrom_per_fs(mass_four, temperature).unwrap();
        let hot = component_sigma_angstrom_per_fs(mass_one, four_temperature).unwrap();

        approx_eq(heavy / base, 0.5, 1.0e-14);
        approx_eq(hot / base, 2.0, 1.0e-14);
    }

    #[test]
    fn very_small_positive_mass_in_u_does_not_underflow_during_unit_conversion() {
        // Directly converting 1e-300 u to kilograms underflows f64. The mass
        // ratio formulation remains finite and correctly produces a very large
        // but representable width.
        let sigma = component_sigma_angstrom_per_fs(
            AtomicMass::new(1.0e-300).unwrap(),
            Kelvin::new(INITIAL_TEMPERATURE_KELVIN).unwrap(),
        )
        .unwrap();

        assert!(sigma.is_finite());
        assert!(sigma > 1.0e140, "sigma was {sigma}");
    }

    #[test]
    fn unrepresentable_component_width_is_an_error() {
        let lightest_positive_f64 = f64::from_bits(1);
        let result = component_sigma_angstrom_per_fs(
            AtomicMass::new(lightest_positive_f64).unwrap(),
            Kelvin::new(f64::MAX).unwrap(),
        );

        assert_eq!(result, Err(MaxwellSamplingError::NonFiniteComponentWidth));
    }

    #[test]
    fn nonfinite_sampled_component_is_an_error_after_fixed_rng_consumption() {
        // Choose a positive finite mass/temperature pair whose width is very
        // close to f64::MAX. With seed zero the second normal draw has magnitude
        // greater than one, so multiplication overflow must be reported rather
        // than hidden in an infinite velocity.
        let width_coefficient = (BOLTZMANN_CONSTANT_J_PER_K / UNIFIED_ATOMIC_MASS_UNIT_KG).sqrt()
            * METERS_PER_SECOND_TO_ANGSTROM_PER_FEMTOSECOND;
        let mass_u = (width_coefficient * f64::MAX.sqrt() / f64::MAX).powi(2);
        let mass = AtomicMass::new(mass_u).unwrap();
        let temperature = Kelvin::new(f64::MAX).unwrap();
        assert!(
            component_sigma_angstrom_per_fs(mass, temperature)
                .unwrap()
                .is_finite()
        );

        let mut rng = Xoshiro256StarStar::seed_from_u64(0);
        let initial_state = rng.state();
        let result = sample_velocity_components(mass, temperature, &mut rng);
        assert_eq!(
            result,
            Err(MaxwellSamplingError::NonFiniteVelocityComponent)
        );

        let mut expected_rng = Xoshiro256StarStar::seed_from_u64(0);
        let _ = expected_rng.standard_normal();
        let _ = expected_rng.standard_normal();
        let _ = expected_rng.standard_normal();
        assert_ne!(rng.state(), initial_state);
        assert_eq!(
            rng.state(),
            expected_rng.state(),
            "even a numerically rejected sample consumes exactly three normal draws"
        );
    }

    #[test]
    fn initial_samples_are_reproducible_from_a_fixed_seed() {
        let mass = AtomicMass::new(15.994_914_619_56).unwrap();
        let mut first = Xoshiro256StarStar::seed_from_u64(1_234);
        let mut second = Xoshiro256StarStar::seed_from_u64(1_234);

        let a = sample_initial_velocity_components(mass, &mut first).unwrap();
        let b = sample_initial_velocity_components(mass, &mut second).unwrap();

        assert_eq!(a, b);
        assert_eq!(first.state(), second.state());
        assert!(components(a).iter().all(|value| value.is_finite()));
        assert_ne!(
            first.state(),
            Xoshiro256StarStar::seed_from_u64(1_234).state()
        );
    }

    #[test]
    fn sampling_resumes_reproducibly_from_an_exact_fixed_rng_state() {
        let mass = AtomicMass::new(12.0).unwrap();
        let mut original = Xoshiro256StarStar::seed_from_u64(777);
        let _first_atom_velocity = sample_initial_velocity_components(mass, &mut original).unwrap();

        let seed = original.seed();
        let exact_state = original.state();
        let mut restored = Xoshiro256StarStar::from_parts(seed, exact_state).unwrap();

        let continued = sample_initial_velocity_components(mass, &mut original).unwrap();
        let resumed = sample_initial_velocity_components(mass, &mut restored).unwrap();
        assert_eq!(continued, resumed);
        assert_eq!(original.state(), restored.state());
    }

    #[test]
    fn components_use_three_consecutive_fresh_normal_draws() {
        let mass = AtomicMass::new(12.0).unwrap();
        let temperature = Kelvin::new(300.0).unwrap();
        let sigma = component_sigma_angstrom_per_fs(mass, temperature).unwrap();
        let mut sampled_rng = Xoshiro256StarStar::seed_from_u64(0xB017);
        let mut expected_rng = Xoshiro256StarStar::seed_from_u64(0xB017);

        let expected = VelocityVectorAngstromPerFemtosecond::new(
            sigma * expected_rng.standard_normal(),
            sigma * expected_rng.standard_normal(),
            sigma * expected_rng.standard_normal(),
        )
        .unwrap();
        let actual = sample_velocity_components(mass, temperature, &mut sampled_rng).unwrap();

        assert_eq!(actual, expected);
        assert_eq!(sampled_rng.state(), expected_rng.state());
    }

    #[test]
    fn successive_samples_independently_advance_the_shared_rng_state() {
        let mass = AtomicMass::new(1.007_825).unwrap();
        let mut rng = Xoshiro256StarStar::seed_from_u64(0x5EED);
        let initial_state = rng.state();

        let first = sample_initial_velocity_components(mass, &mut rng).unwrap();
        let after_first = rng.state();
        let second = sample_initial_velocity_components(mass, &mut rng).unwrap();
        let after_second = rng.state();

        assert_ne!(initial_state, after_first);
        assert_ne!(after_first, after_second);
        assert_ne!(first, second);
    }

    #[test]
    fn zero_temperature_returns_canonical_zero_velocity_and_advances_rng() {
        let mass = AtomicMass::new(12.0).unwrap();
        let zero = Kelvin::new(0.0).unwrap();
        let mut rng = Xoshiro256StarStar::seed_from_u64(99);
        let initial_state = rng.state();

        let velocity = sample_velocity_components(mass, zero, &mut rng).unwrap();

        assert_eq!(velocity.to_domain_velocity(), Velocity::zero());
        assert_eq!(velocity.as_array(), [0.0, 0.0, 0.0]);
        for component in components(velocity) {
            assert_eq!(component.to_bits(), 0.0f64.to_bits());
        }
        assert_ne!(
            rng.state(),
            initial_state,
            "zero-temperature samples intentionally consume random variates"
        );
        let mut expected_rng = Xoshiro256StarStar::seed_from_u64(99);
        let _ = expected_rng.standard_normal();
        let _ = expected_rng.standard_normal();
        let _ = expected_rng.standard_normal();
        assert_eq!(
            rng.state(),
            expected_rng.state(),
            "zero-temperature samples consume three fresh normal draws"
        );

        let mut repeated_rng = Xoshiro256StarStar::seed_from_u64(99);
        let repeated = sample_velocity_components(mass, zero, &mut repeated_rng).unwrap();
        assert_eq!(repeated, velocity);
        assert_eq!(repeated_rng.state(), rng.state());
    }

    #[test]
    fn distribution_moments_and_component_correlations_are_sane() {
        let mass = AtomicMass::new(1.007_825).unwrap();
        let temperature = Kelvin::new(INITIAL_TEMPERATURE_KELVIN).unwrap();
        let sigma = component_sigma_angstrom_per_fs(mass, temperature).unwrap();
        let mut rng = Xoshiro256StarStar::seed_from_u64(0xC0FFEE);
        let count = 4096;

        let mut all_components = Vec::with_capacity(count * 3);
        let mut xs = Vec::with_capacity(count);
        let mut ys = Vec::with_capacity(count);
        let mut zs = Vec::with_capacity(count);

        for _ in 0..count {
            let sample = sample_velocity_components(mass, temperature, &mut rng).unwrap();
            let [x, y, z] = components(sample);
            assert!(x.is_finite() && y.is_finite() && z.is_finite());
            all_components.extend([x, y, z]);
            xs.push(x);
            ys.push(y);
            zs.push(z);
        }

        let mean = all_components.iter().sum::<f64>() / all_components.len() as f64;
        let mean_tolerance = 5.0 * sigma / (all_components.len() as f64).sqrt();
        assert!(
            mean.abs() < mean_tolerance,
            "component mean {mean} is implausibly far from zero; tolerance {mean_tolerance}"
        );

        let variance = all_components
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>()
            / all_components.len() as f64;
        let expected = sigma * sigma;
        let relative_error = (variance - expected).abs() / expected;
        assert!(
            relative_error < 0.10,
            "variance {variance}, expected approximately {expected}, relative error {relative_error}"
        );

        for (name, a, b) in [("x/y", &xs, &ys), ("x/z", &xs, &zs), ("y/z", &ys, &zs)] {
            let correlation = pearson_correlation(a, b);
            assert!(
                correlation.abs() < 0.05,
                "{name} correlation {correlation} is too large"
            );
        }
    }

    fn pearson_correlation(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mean_a = a.iter().sum::<f64>() / a.len() as f64;
        let mean_b = b.iter().sum::<f64>() / b.len() as f64;

        let mut covariance = 0.0;
        let mut variance_a = 0.0;
        let mut variance_b = 0.0;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let da = x - mean_a;
            let db = y - mean_b;
            covariance += da * db;
            variance_a += da * da;
            variance_b += db * db;
        }

        covariance / (variance_a.sqrt() * variance_b.sqrt())
    }

    #[test]
    fn maxwell_sampling_error_display_matches_default_english_exactly() {
        for (error, expected) in [
            (
                MaxwellSamplingError::NonFiniteComponentWidth,
                "Maxwell-Boltzmann velocity component width is not representable as a positive finite value",
            ),
            (
                MaxwellSamplingError::NonFiniteVelocityComponent,
                "sampled Maxwell-Boltzmann velocity component is not finite",
            ),
        ] {
            assert_eq!(error.to_string(), expected, "variant {error:?}");
            assert!(std::error::Error::source(&error).is_none());
        }
    }
}
