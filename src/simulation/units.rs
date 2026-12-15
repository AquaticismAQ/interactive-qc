//! Explicit scalar units used by the simulation control layer.
//!
//! These types intentionally do not attempt to be a complete dimensional
//! analysis library. They make the units that cross persistence and backend
//! boundaries explicit while keeping arithmetic simple and deterministic.

use serde::Serialize;
use std::fmt;
use std::time::Duration;

use crate::i18n::tr;

/// Number of femtoseconds in one wall-clock or simulated second.
pub const FEMTOSECONDS_PER_SECOND: f64 = 1.0e15;

/// Number of femtoseconds in one picosecond.
pub const FEMTOSECONDS_PER_PICOSECOND: f64 = 1.0e3;

/// Exact SI Boltzmann constant in joule per kelvin.
///
/// Since the 2019 SI revision, the Boltzmann constant is defined exactly as
/// 1.380 649e-23 J/K.
pub const BOLTZMANN_CONSTANT_J_PER_K: f64 = 1.380_649e-23;

/// CODATA 2022 mass of one unified atomic mass unit in kilograms.
///
/// The recommended value is 1.660 539 068 92(52)e-27 kg; the digits in
/// parentheses are the CODATA standard uncertainty in the final digits. Unlike
/// the Boltzmann constant, this conversion is measured rather than exact. The
/// central value is shared by Maxwell–Boltzmann sampling and instantaneous
/// kinetic-temperature diagnostics so their unit conversions cannot drift.
pub const UNIFIED_ATOMIC_MASS_UNIT_KG: f64 = 1.660_539_068_92e-27;

/// Multiply a speed in meters per second by this factor to obtain Å/fs.
///
/// One meter per second equals 1e10 Å / 1e15 fs = 1e-5 Å/fs.
pub const METERS_PER_SECOND_TO_ANGSTROM_PER_FEMTOSECOND: f64 = 1.0e-5;

/// Multiply a speed in Å/fs by this factor to obtain meters per second.
///
/// One Å/fs equals 1e-10 m / 1e-15 s = 1e5 m/s.
pub const ANGSTROM_PER_FEMTOSECOND_TO_METERS_PER_SECOND: f64 = 1.0e5;

macro_rules! impl_validated_transparent_deserialize {
    ($ty:ty) => {
        impl<'de> serde::Deserialize<'de> for $ty {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                let value = <f64 as serde::Deserialize>::deserialize(deserializer)?;
                Self::new(value).map_err(serde::de::Error::custom)
            }
        }
    };
}

/// Validation failure for a scalar physical quantity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuantityError {
    /// The value was NaN or infinite.
    NonFinite,
    /// The quantity permits zero but the value was negative.
    Negative,
    /// The quantity must be strictly greater than zero.
    NonPositive,
}

impl fmt::Display for QuantityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::NonFinite => tr("simulation-error-quantity-non-finite"),
            Self::Negative => tr("simulation-error-quantity-negative"),
            Self::NonPositive => tr("simulation-error-quantity-non-positive"),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for QuantityError {}

/// A non-negative finite duration or time coordinate measured in femtoseconds.
///
/// This type is used for simulation-time quantities. Wall-clock time remains
/// [`Duration`] so callers cannot confuse the two time bases.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct Femtoseconds(f64);

impl Femtoseconds {
    /// Zero femtoseconds.
    pub const ZERO: Self = Self(0.0);

    /// Constructs a finite, non-negative femtosecond quantity.
    pub fn new(value: f64) -> Result<Self, QuantityError> {
        if !value.is_finite() {
            return Err(QuantityError::NonFinite);
        }
        if value < 0.0 {
            return Err(QuantityError::Negative);
        }
        Ok(Self(value))
    }

    /// Returns the scalar value in femtoseconds.
    pub const fn as_f64(self) -> f64 {
        self.0
    }
}

impl_validated_transparent_deserialize!(Femtoseconds);

/// A finite, non-negative thermodynamic temperature in kelvin.
///
/// Zero is representable because zero-temperature initial velocities have a
/// well-defined zero width. The default initial-velocity temperature is defined
/// by the Maxwell–Boltzmann module rather than by this type.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct Kelvin(f64);

impl Kelvin {
    /// Constructs a finite, non-negative temperature.
    pub fn new(value: f64) -> Result<Self, QuantityError> {
        if !value.is_finite() {
            return Err(QuantityError::NonFinite);
        }
        if value < 0.0 {
            return Err(QuantityError::Negative);
        }
        Ok(Self(value))
    }

    /// Returns the scalar value in kelvin.
    pub const fn as_f64(self) -> f64 {
        self.0
    }
}

impl_validated_transparent_deserialize!(Kelvin);

/// A finite, positive neutral atomic mass in unified atomic mass units (u,
/// also called atomic mass units or amu).
///
/// This is the mass appropriate for the classical translational motion of a
/// neutral atom. It is not a bare-nucleus mass and not an integer mass number.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct AtomicMass(f64);

impl AtomicMass {
    /// Constructs a finite, positive mass in atomic mass units.
    pub fn new(value_atomic_mass_units: f64) -> Result<Self, QuantityError> {
        if !value_atomic_mass_units.is_finite() {
            return Err(QuantityError::NonFinite);
        }
        if value_atomic_mass_units <= 0.0 {
            return Err(QuantityError::NonPositive);
        }
        Ok(Self(value_atomic_mass_units))
    }

    /// Returns the scalar value in unified atomic mass units.
    pub const fn as_atomic_mass_units(self) -> f64 {
        self.0
    }
}

impl_validated_transparent_deserialize!(AtomicMass);

/// Requested simulated time divided by wall-clock time.
///
/// The ratio is dimensionless because both times are measured in the same
/// underlying time unit. A value of `1.0` requests one femtosecond of
/// simulated time per wall-clock femtosecond; smaller values request slower
/// than real time. This quantity deliberately has no dependence on the fixed
/// integration timestep.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct SpeedRatio(f64);

impl SpeedRatio {
    /// Constructs a finite, positive speed ratio.
    pub fn new(value: f64) -> Result<Self, QuantityError> {
        if !value.is_finite() {
            return Err(QuantityError::NonFinite);
        }
        if value <= 0.0 {
            return Err(QuantityError::NonPositive);
        }
        Ok(Self(value))
    }

    /// Returns the dimensionless scalar ratio.
    pub const fn as_f64(self) -> f64 {
        self.0
    }
}

impl_validated_transparent_deserialize!(SpeedRatio);

/// Converts wall-clock elapsed time to requested simulation time in
/// femtoseconds at a speed ratio.
///
/// The return type is a raw `f64` because multiplication of two finite but
/// extreme inputs can overflow. Normal control-layer use immediately applies
/// bounded backpressure to this requested amount. The unit of the return value
/// is unambiguous: **femtoseconds of simulation time**.
pub fn wall_clock_to_simulation_fs(elapsed_wall_clock: Duration, speed: SpeedRatio) -> f64 {
    elapsed_wall_clock.as_secs_f64() * FEMTOSECONDS_PER_SECOND * speed.as_f64()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantity_validation_distinguishes_nonfinite_negative_and_nonpositive() {
        assert_eq!(Femtoseconds::new(-1.0), Err(QuantityError::Negative));
        assert_eq!(Femtoseconds::new(f64::NAN), Err(QuantityError::NonFinite));
        assert_eq!(Kelvin::new(-0.1), Err(QuantityError::Negative));
        assert_eq!(AtomicMass::new(0.0), Err(QuantityError::NonPositive));
        assert_eq!(SpeedRatio::new(0.0), Err(QuantityError::NonPositive));
        assert_eq!(
            SpeedRatio::new(f64::INFINITY),
            Err(QuantityError::NonFinite)
        );

        assert_eq!(Femtoseconds::new(0.0).unwrap().as_f64(), 0.0);
        assert_eq!(Kelvin::new(0.0).unwrap().as_f64(), 0.0);
    }

    #[test]
    fn wall_clock_conversion_uses_femtoseconds() {
        let speed = SpeedRatio::new(1.0).unwrap();
        assert!(
            (wall_clock_to_simulation_fs(Duration::from_nanos(1), speed) - 1.0e6).abs() < 1.0e-9
        );

        let half_speed = SpeedRatio::new(0.5).unwrap();
        assert!(
            (wall_clock_to_simulation_fs(Duration::from_nanos(2), half_speed) - 1.0e6).abs()
                < 1.0e-9
        );
    }

    #[test]
    fn quantity_deserialization_is_validated() {
        assert!(serde_json::from_str::<Femtoseconds>("-1.0").is_err());
        assert!(serde_json::from_str::<Kelvin>("-1.0").is_err());
        assert!(serde_json::from_str::<AtomicMass>("0.0").is_err());
        assert!(serde_json::from_str::<SpeedRatio>("0.0").is_err());

        let mass: AtomicMass = serde_json::from_str("15.99491461956").unwrap();
        assert_eq!(mass.as_atomic_mass_units(), 15.994_914_619_56);
    }

    #[test]
    fn quantity_error_display_matches_default_english_exactly() {
        for (error, expected) in [
            (QuantityError::NonFinite, "value must be finite"),
            (QuantityError::Negative, "value must be non-negative"),
            (QuantityError::NonPositive, "value must be positive"),
        ] {
            assert_eq!(error.to_string(), expected, "variant {error:?}");
            assert!(std::error::Error::source(&error).is_none());
        }
    }
}
