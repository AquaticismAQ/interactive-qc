//! Explicit physical units used by the domain model.
//!
//! Authoritative positions and displacements are stored in **angstroms**.
//! Velocities are stored in **angstroms per femtosecond**. Time quantities use
//! **femtoseconds**, and isotope masses use **unified atomic mass units (u)**.
//! The scalar wrappers accept only finite `f64` values. Contextual positivity
//! (for example, covalent radii and isotope masses) is validated where those
//! quantities are used rather than silently inferred from the unit type.

use serde::{Deserialize, Serialize};

use crate::domain::DomainError;

macro_rules! finite_unit {
    ($name:ident, $symbol:literal, $doc:literal) => {
        #[doc = $doc]
        #[derive(Copy, Clone, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
        #[serde(try_from = "f64")]
        pub struct $name(f64);

        impl $name {
            /// Constructs a finite value in this unit.
            pub fn new(value: f64) -> Result<Self, DomainError> {
                if value.is_finite() {
                    Ok(Self(value))
                } else {
                    Err(DomainError::NonFinite {
                        field: stringify!($name),
                    })
                }
            }

            /// Returns the raw numeric value in this unit.
            pub const fn value(self) -> f64 {
                self.0
            }
        }

        impl TryFrom<f64> for $name {
            type Error = DomainError;

            fn try_from(value: f64) -> Result<Self, Self::Error> {
                Self::new(value)
            }
        }

        impl core::fmt::Display for $name {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(f, "{} {}", self.0, $symbol)
            }
        }
    };
}

finite_unit!(
    Angstrom,
    "Å",
    "A finite length or coordinate measured in angstroms (Å)."
);
finite_unit!(
    Femtosecond,
    "fs",
    "A finite time quantity measured in femtoseconds (fs)."
);
finite_unit!(
    AngstromPerFemtosecond,
    "Å/fs",
    "A finite velocity component measured in angstroms per femtosecond (Å/fs)."
);
finite_unit!(
    UnifiedAtomicMassUnit,
    "u",
    "A finite mass measured in unified atomic mass units (u)."
);

/// A three-dimensional displacement vector in angstroms.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Displacement {
    x: Angstrom,
    y: Angstrom,
    z: Angstrom,
}

impl Displacement {
    /// Constructs a finite displacement from angstrom components.
    pub fn new(x: f64, y: f64, z: f64) -> Result<Self, DomainError> {
        Ok(Self {
            x: Angstrom::new(x)?,
            y: Angstrom::new(y)?,
            z: Angstrom::new(z)?,
        })
    }

    /// X component in angstroms.
    pub const fn x(self) -> Angstrom {
        self.x
    }

    /// Y component in angstroms.
    pub const fn y(self) -> Angstrom {
        self.y
    }

    /// Z component in angstroms.
    pub const fn z(self) -> Angstrom {
        self.z
    }

    /// Euclidean length in angstroms.
    ///
    /// `f64::hypot` is used to avoid unnecessary overflow, but a length too
    /// large to represent is still rejected rather than becoming infinite.
    pub fn length(self) -> Result<Angstrom, DomainError> {
        let length = self.x.value().hypot(self.y.value()).hypot(self.z.value());
        Angstrom::new(length).map_err(|_| DomainError::NonFiniteCalculation {
            field: "displacement length",
        })
    }

    /// Scales the displacement by a finite scalar.
    pub fn scaled(self, factor: f64) -> Result<Self, DomainError> {
        if !factor.is_finite() {
            return Err(DomainError::NonFinite {
                field: "displacement scale factor",
            });
        }
        Self::new(
            self.x.value() * factor,
            self.y.value() * factor,
            self.z.value() * factor,
        )
        .map_err(|_| DomainError::NonFiniteCalculation {
            field: "scaled displacement",
        })
    }

    /// Returns a unit vector in the same direction.
    pub fn normalized(self) -> Result<UnitVector, DomainError> {
        let length = self.length()?;
        if length.value() == 0.0 {
            return Err(DomainError::NonPositive {
                field: "displacement length",
            });
        }
        UnitVector::new(
            self.x.value() / length.value(),
            self.y.value() / length.value(),
            self.z.value() / length.value(),
        )
    }
}

/// A finite dimensionless unit vector used by geometry helpers.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct UnitVector {
    x: f64,
    y: f64,
    z: f64,
}

impl UnitVector {
    /// Constructs a finite vector and normalizes it. Zero-length and
    /// non-representable vectors are rejected.
    pub fn new(x: f64, y: f64, z: f64) -> Result<Self, DomainError> {
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err(DomainError::NonFinite {
                field: "unit vector component",
            });
        }
        let norm = x.hypot(y).hypot(z);
        if !norm.is_finite() || norm == 0.0 {
            return Err(DomainError::NonFiniteCalculation {
                field: "unit vector norm",
            });
        }
        let inverse = 1.0 / norm;
        let normalized = Self {
            x: x * inverse,
            y: y * inverse,
            z: z * inverse,
        };
        if normalized.x.is_finite() && normalized.y.is_finite() && normalized.z.is_finite() {
            Ok(normalized)
        } else {
            Err(DomainError::NonFiniteCalculation {
                field: "normalized unit vector",
            })
        }
    }

    /// World +X axis, used by the binding manual-intervention rule when two
    /// nuclei are exactly coincident.
    pub const fn world_x() -> Self {
        Self {
            x: 1.0,
            y: 0.0,
            z: 0.0,
        }
    }

    /// X component.
    pub const fn x(self) -> f64 {
        self.x
    }

    /// Y component.
    pub const fn y(self) -> f64 {
        self.y
    }

    /// Z component.
    pub const fn z(self) -> f64 {
        self.z
    }

    /// Produces a displacement of `length` along this direction.
    pub fn displacement_of_length(self, length: Angstrom) -> Result<Displacement, DomainError> {
        Displacement::new(
            self.x * length.value(),
            self.y * length.value(),
            self.z * length.value(),
        )
        .map_err(|_| DomainError::NonFiniteCalculation {
            field: "directed displacement",
        })
    }
}

/// Authoritative nuclear position in angstroms.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Position {
    x: Angstrom,
    y: Angstrom,
    z: Angstrom,
}

impl Position {
    /// Constructs a finite position from angstrom coordinates.
    pub fn new(x: f64, y: f64, z: f64) -> Result<Self, DomainError> {
        Ok(Self {
            x: Angstrom::new(x)?,
            y: Angstrom::new(y)?,
            z: Angstrom::new(z)?,
        })
    }

    /// Constructs a position from already validated unit components.
    pub const fn from_units(x: Angstrom, y: Angstrom, z: Angstrom) -> Self {
        Self { x, y, z }
    }

    /// The origin `(0, 0, 0) Å`.
    pub fn origin() -> Self {
        Self::from_units(
            Angstrom::new(0.0).expect("zero is finite"),
            Angstrom::new(0.0).expect("zero is finite"),
            Angstrom::new(0.0).expect("zero is finite"),
        )
    }

    /// X coordinate in angstroms.
    pub const fn x(self) -> Angstrom {
        self.x
    }

    /// Y coordinate in angstroms.
    pub const fn y(self) -> Angstrom {
        self.y
    }

    /// Z coordinate in angstroms.
    pub const fn z(self) -> Angstrom {
        self.z
    }

    /// Displacement from `self` to `other`, rejecting non-finite arithmetic.
    pub fn displacement_to(self, other: Self) -> Result<Displacement, DomainError> {
        Displacement::new(
            other.x.value() - self.x.value(),
            other.y.value() - self.y.value(),
            other.z.value() - self.z.value(),
        )
        .map_err(|_| DomainError::NonFiniteCalculation {
            field: "position displacement",
        })
    }

    /// Euclidean distance to another position in angstroms.
    pub fn distance_to(self, other: Self) -> Result<Angstrom, DomainError> {
        self.displacement_to(other)?.length()
    }

    /// Translates this position, rejecting non-finite arithmetic.
    pub fn translated(self, displacement: Displacement) -> Result<Self, DomainError> {
        Self::new(
            self.x.value() + displacement.x().value(),
            self.y.value() + displacement.y().value(),
            self.z.value() + displacement.z().value(),
        )
        .map_err(|_| DomainError::NonFiniteCalculation {
            field: "translated position",
        })
    }

    /// Returns the midpoint, using a numerically conservative formulation.
    pub fn midpoint(self, other: Self) -> Result<Self, DomainError> {
        Self::new(
            self.x.value() / 2.0 + other.x.value() / 2.0,
            self.y.value() / 2.0 + other.y.value() / 2.0,
            self.z.value() / 2.0 + other.z.value() / 2.0,
        )
        .map_err(|_| DomainError::NonFiniteCalculation {
            field: "position midpoint",
        })
    }
}

/// Authoritative nuclear velocity in angstroms per femtosecond.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Velocity {
    x: AngstromPerFemtosecond,
    y: AngstromPerFemtosecond,
    z: AngstromPerFemtosecond,
}

impl Velocity {
    /// Constructs a finite velocity from Å/fs components.
    pub fn new(x: f64, y: f64, z: f64) -> Result<Self, DomainError> {
        Ok(Self {
            x: AngstromPerFemtosecond::new(x)?,
            y: AngstromPerFemtosecond::new(y)?,
            z: AngstromPerFemtosecond::new(z)?,
        })
    }

    /// Constructs a velocity from already validated unit components.
    pub const fn from_units(
        x: AngstromPerFemtosecond,
        y: AngstromPerFemtosecond,
        z: AngstromPerFemtosecond,
    ) -> Self {
        Self { x, y, z }
    }

    /// Zero velocity.
    pub fn zero() -> Self {
        Self::from_units(
            AngstromPerFemtosecond::new(0.0).expect("zero is finite"),
            AngstromPerFemtosecond::new(0.0).expect("zero is finite"),
            AngstromPerFemtosecond::new(0.0).expect("zero is finite"),
        )
    }

    /// X component in Å/fs.
    pub const fn x(self) -> AngstromPerFemtosecond {
        self.x
    }

    /// Y component in Å/fs.
    pub const fn y(self) -> AngstromPerFemtosecond {
        self.y
    }

    /// Z component in Å/fs.
    pub const fn z(self) -> AngstromPerFemtosecond {
        self.z
    }
}
