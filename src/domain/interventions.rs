//! Geometry-only manual bond intervention helpers and availability status types.
//!
//! The binding intervention rules have a geometric part and an electronic-
//! structure part. This module implements only the geometry. Backend adapters
//! and calculation orchestration exist elsewhere in the crate/application, but
//! this domain module neither invokes them nor decides whether they are ready.
//! Consequently geometry planning/execution alone is not evidence that a bond
//! exists, that electron allocation is valid, or that a backend accepted the
//! intervention. Homolytic and heterolytic cleavage remain disabled because the
//! required electron-pair allocation and backend-aware validation pathway are
//! not implemented or integrated.

use serde::{Deserialize, Serialize};

use crate::domain::{Angstrom, AtomId, BondId, DomainError, Position, UnitVector};

/// Positions two nuclei at `target_separation` along their current connecting
/// axis while preserving their midpoint. Exactly coincident nuclei use the
/// world X axis as required by the binding intervention decision.
fn positions_at_separation(
    first_position: Position,
    second_position: Position,
    target_separation: Angstrom,
) -> Result<(Position, Position), DomainError> {
    if target_separation.value() <= 0.0 {
        return Err(DomainError::NonPositive {
            field: "target interatomic separation",
        });
    }

    let displacement = first_position.displacement_to(second_position)?;
    let axis = if displacement.length()?.value() == 0.0 {
        UnitVector::world_x()
    } else {
        displacement.normalized()?
    };

    let midpoint = first_position.midpoint(second_position)?;
    let half = Angstrom::new(target_separation.value() / 2.0).map_err(|_| {
        DomainError::NonFiniteCalculation {
            field: "half target interatomic separation",
        }
    })?;
    let offset = axis.displacement_of_length(half)?;
    let first = midpoint.translated(offset.scaled(-1.0)?)?;
    let second = midpoint.translated(offset)?;
    Ok((first, second))
}

fn validate_positive_radius(radius: Angstrom) -> Result<(), DomainError> {
    if radius.value() <= 0.0 {
        Err(DomainError::NonPositive {
            field: "covalent radius",
        })
    } else {
        Ok(())
    }
}

fn summed_positive_radii(
    first_radius: Angstrom,
    second_radius: Angstrom,
) -> Result<Angstrom, DomainError> {
    validate_positive_radius(first_radius)?;
    validate_positive_radius(second_radius)?;
    Angstrom::new(first_radius.value() + second_radius.value()).map_err(|_| {
        DomainError::NonFiniteCalculation {
            field: "covalent radius sum",
        }
    })
}

/// Geometry-only positioning rule for approximate manual bond formation.
///
/// The target separation is the sum of the two supplied covalent radii. The
/// current connecting axis and midpoint are preserved; coincident nuclei are
/// separated along world X. This pure geometry helper does not alter electron
/// counts, assign bond pairs, or assert that a bond will exist after electronic
/// structure calculation.
pub fn manual_bond_formation_positions(
    first_position: Position,
    second_position: Position,
    first_radius: Angstrom,
    second_radius: Angstrom,
) -> Result<(Position, Position), DomainError> {
    let target = summed_positive_radii(first_radius, second_radius)?;
    positions_at_separation(first_position, second_position, target)
}

/// Geometry-only positioning rule for approximate whole-connection cleavage.
///
/// The target separation is `2.0` times the sum of the two supplied covalent
/// radii. The current connecting axis and midpoint are preserved; coincident
/// nuclei use world X. This helper does not perform homolytic or heterolytic
/// electron allocation and does not predict subsequent relaxation.
pub fn manual_bond_cleavage_positions(
    first_position: Position,
    second_position: Position,
    first_radius: Angstrom,
    second_radius: Angstrom,
) -> Result<(Position, Position), DomainError> {
    let summed = summed_positive_radii(first_radius, second_radius)?;
    let target =
        Angstrom::new(2.0 * summed.value()).map_err(|_| DomainError::NonFiniteCalculation {
            field: "cleavage target separation",
        })?;
    positions_at_separation(first_position, second_position, target)
}

/// Backend-dependent manual bond interventions requested by a user.
///
/// These are approximate external interventions, not predicted reactions. The
/// initial UI semantics remove/form a whole connection, including every bond
/// pair represented by a multiple bond. The formation variant expresses user
/// intent only; the domain's implemented portion is the separate explicit
/// nuclear-position geometry operation, not electronic-structure acceptance.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ManualBondIntervention {
    /// Form a connection between two atoms.
    FormBond {
        /// First atom.
        first: AtomId,
        /// Second atom.
        second: AtomId,
    },
    /// Homolytic whole-connection cleavage: initial intent is one electron of
    /// each bond pair assigned to each fragment.
    CleaveHomolytic {
        /// Derived bond identifying the connection to cleave.
        bond: BondId,
    },
    /// Heterolytic whole-connection cleavage: initial intent is every bond
    /// pair assigned to `recipient`.
    CleaveHeterolytic {
        /// Derived bond identifying the connection to cleave.
        bond: BondId,
        /// Endpoint intended to receive the bonding electron pairs.
        recipient: AtomId,
    },
}

/// Reason a manual intervention or its domain-local geometry planning is disabled.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InterventionDisabledReason {
    /// No validated backend-aware manual-intervention pathway is integrated, so
    /// electron allocation and acceptance of the resulting total state cannot be
    /// validated. Geometry alone is not sufficient.
    ///
    /// This variant name is retained for compatibility. It must not be read as a
    /// claim that no calculation backend implementation exists elsewhere in the
    /// crate; the missing piece is the validated intervention/electron-allocation
    /// pathway, not necessarily a force/energy backend.
    NoElectronicStructureBackend,
    /// A referenced atom does not exist.
    AtomNotFound(AtomId),
    /// A referenced derived bond does not exist in the current cache.
    BondNotFound(BondId),
    /// Heterolysis recipient is not an endpoint of the selected connection.
    RecipientNotEndpoint {
        /// Selected connection.
        bond: BondId,
        /// Invalid recipient.
        recipient: AtomId,
    },
    /// The endpoints are identical and cannot define a connection.
    IndistinctEndpoints,
    /// No sourced covalent radius was available for an endpoint. The domain does
    /// not substitute a radius by fiat.
    MissingCovalentRadius {
        /// Endpoint whose element lacks radius data.
        atom_id: AtomId,
        /// Atomic number for which no radius was available.
        atomic_number: u16,
    },
    /// A supplied covalent radius was NaN or infinite.
    NonFiniteCovalentRadius {
        /// Endpoint whose element supplied invalid radius data.
        atom_id: AtomId,
        /// Atomic number for which the radius was non-finite.
        atomic_number: u16,
    },
    /// A supplied covalent radius was zero or negative.
    NonPositiveCovalentRadius {
        /// Endpoint whose element supplied invalid radius data.
        atom_id: AtomId,
        /// Atomic number for which the radius was non-positive.
        atomic_number: u16,
    },
    /// Finite input positions/radii could not be combined into finite target
    /// positions, for example because intermediate arithmetic overflowed.
    GeometryCalculationFailed,
}

/// Domain-local availability of a manual intervention operation.
///
/// [`Self::GeometryPlannable`] is deliberately **not** an end-to-end enabled or
/// scientifically validated variant. It means only that the domain can construct
/// the approximate nuclear-position command for manual formation. Backend
/// readiness, electron-pair allocation, wavefunction acceptance, reanalysis and
/// any claim that a bond exists remain outside this domain result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InterventionAvailability {
    /// Manual bond-formation geometry can be planned from valid endpoints,
    /// finite positions and sourced positive covalent radii. This is not backend
    /// operational availability and is not evidence of bond formation.
    GeometryPlannable,
    /// The intervention or geometry plan is disabled for an explicit reason.
    Disabled {
        /// Explicit user-presentable reason.
        reason: InterventionDisabledReason,
    },
}

impl InterventionAvailability {
    /// Convenience constructor for a backend-intervention-pathway-unavailable result.
    ///
    /// The constructor name is retained for compatibility with the legacy reason
    /// variant; see that variant's documentation for the precise meaning.
    pub const fn no_backend() -> Self {
        Self::Disabled {
            reason: InterventionDisabledReason::NoElectronicStructureBackend,
        }
    }

    /// Convenience constructor for a domain-local geometry-plannable result.
    ///
    /// This does not represent end-to-end manual bond formation availability.
    pub const fn geometry_plannable() -> Self {
        Self::GeometryPlannable
    }
}
