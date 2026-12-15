//! Derived bond records and connectivity-analysis metadata.
//!
//! Bonds are never authoritative chemistry in this domain model. They are an
//! invalidatable analysis cache derived either from caller/backend-supplied
//! quantum bond orders or from the explicitly approximate distance-threshold
//! fallback. A rendered or cached bond therefore must always carry mode,
//! provenance, calculation generation and confidence metadata.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::domain::{Angstrom, AtomId, BondId, DomainError};

/// Generation of the calculation/analysis that produced derived data.
///
/// Generation allocation is owned by the calculation coordinator (or by tests
/// and local distance analysis). The domain stores it so stale results can be
/// identified; it does not interpret the numeric value scientifically.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct CalculationGeneration(pub u64);

/// A finite, non-negative quantum bond-order value.
///
/// Zero is representable because a backend may report zero for a non-bonded
/// pair. A derived bond record can omit this value entirely when the active
/// distance fallback has no quantum order.
#[derive(Copy, Clone, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "f64")]
pub struct BondOrder(f64);

impl BondOrder {
    /// Creates a finite non-negative bond order.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        if !value.is_finite() {
            Err(DomainError::NonFinite {
                field: "bond order",
            })
        } else if value < 0.0 {
            Err(DomainError::Negative {
                field: "bond order",
            })
        } else {
            Ok(Self(value))
        }
    }

    /// Numeric bond-order value.
    pub const fn value(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for BondOrder {
    type Error = DomainError;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

/// A finite positive dimensionless ratio.
#[derive(Copy, Clone, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "f64")]
pub struct UnitlessRatio(f64);

impl UnitlessRatio {
    /// Creates a finite positive ratio.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        if !value.is_finite() {
            Err(DomainError::NonFinite {
                field: "dimensionless ratio",
            })
        } else if value <= 0.0 {
            Err(DomainError::NonPositive {
                field: "dimensionless ratio",
            })
        } else {
            Ok(Self(value))
        }
    }

    /// Numeric ratio.
    pub const fn value(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for UnitlessRatio {
    type Error = DomainError;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

/// Hysteresis thresholds for derived connectivity.
///
/// The defaults are the binding product decisions: quantum formation at order
/// `>= 0.30` and removal below `0.25`; distance formation at `<= 1.20` times
/// summed covalent radii and removal above `1.30` times that sum. Values are
/// editable through construction, but the ordering invariants are mandatory.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "BondAnalysisThresholdsWire")]
pub struct BondAnalysisThresholds {
    quantum_formation_order: BondOrder,
    quantum_removal_order: BondOrder,
    distance_formation_ratio: UnitlessRatio,
    distance_removal_ratio: UnitlessRatio,
}

#[derive(Deserialize)]
struct BondAnalysisThresholdsWire {
    quantum_formation_order: BondOrder,
    quantum_removal_order: BondOrder,
    distance_formation_ratio: UnitlessRatio,
    distance_removal_ratio: UnitlessRatio,
}

impl BondAnalysisThresholds {
    /// Creates validated hysteresis thresholds.
    pub fn new(
        quantum_formation_order: BondOrder,
        quantum_removal_order: BondOrder,
        distance_formation_ratio: UnitlessRatio,
        distance_removal_ratio: UnitlessRatio,
    ) -> Result<Self, DomainError> {
        if quantum_removal_order.value() >= quantum_formation_order.value() {
            return Err(DomainError::InvalidQuantumThresholds);
        }
        if distance_removal_ratio.value() <= distance_formation_ratio.value() {
            return Err(DomainError::InvalidDistanceThresholds);
        }
        Ok(Self {
            quantum_formation_order,
            quantum_removal_order,
            distance_formation_ratio,
            distance_removal_ratio,
        })
    }

    /// Quantum order at or above which an absent bond forms.
    pub const fn quantum_formation_order(self) -> BondOrder {
        self.quantum_formation_order
    }

    /// Existing quantum bonds are removed only below this order.
    pub const fn quantum_removal_order(self) -> BondOrder {
        self.quantum_removal_order
    }

    /// Distance ratio at or below which an absent bond forms.
    pub const fn distance_formation_ratio(self) -> UnitlessRatio {
        self.distance_formation_ratio
    }

    /// Existing distance bonds are removed only above this ratio.
    pub const fn distance_removal_ratio(self) -> UnitlessRatio {
        self.distance_removal_ratio
    }
}

impl Default for BondAnalysisThresholds {
    fn default() -> Self {
        Self::new(
            BondOrder::new(0.30).expect("binding default is finite and non-negative"),
            BondOrder::new(0.25).expect("binding default is finite and non-negative"),
            UnitlessRatio::new(1.20).expect("binding default is finite and positive"),
            UnitlessRatio::new(1.30).expect("binding default is finite and positive"),
        )
        .expect("binding default thresholds satisfy hysteresis ordering")
    }
}

impl TryFrom<BondAnalysisThresholdsWire> for BondAnalysisThresholds {
    type Error = DomainError;

    fn try_from(value: BondAnalysisThresholdsWire) -> Result<Self, Self::Error> {
        Self::new(
            value.quantum_formation_order,
            value.quantum_removal_order,
            value.distance_formation_ratio,
            value.distance_removal_ratio,
        )
    }
}

/// Connectivity-analysis mode. Both modes are approximate; the distance
/// fallback is especially approximate and must be labeled as such.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BondAnalysisMode {
    /// Derived from quantum bond orders supplied by a validated backend.
    Quantum,
    /// Distance-threshold fallback using sourced covalent radii.
    DistanceFallback,
}

/// Confidence/availability metadata supplied by an analysis source.
///
/// `Unknown` is the default for local geometric analysis because the domain
/// does not invent a scientific confidence score.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnalysisConfidence {
    /// The analysis source explicitly reports high confidence.
    High,
    /// The analysis source explicitly reports medium confidence.
    Medium,
    /// The analysis source explicitly reports low confidence.
    Low,
    /// Confidence is unavailable or not meaningful for the source.
    Unknown,
}

/// Provenance of a connectivity analysis.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnalysisProvenance {
    /// Quantum bond orders came from a named backend, version and method.
    QuantumBackend {
        /// Backend project/distribution name.
        backend: String,
        /// Exact backend version or build identifier.
        version: String,
        /// Method and relevant model configuration.
        method: String,
    },
    /// Distance thresholds used a named, versioned covalent-radius source.
    DistanceThresholds {
        /// Sourced radii data identifier/version.
        radii_source: String,
    },
}

impl AnalysisProvenance {
    /// Constructs quantum-backend provenance after validating audit fields.
    pub fn quantum_backend(
        backend: impl Into<String>,
        version: impl Into<String>,
        method: impl Into<String>,
    ) -> Result<Self, DomainError> {
        let value = Self::QuantumBackend {
            backend: backend.into(),
            version: version.into(),
            method: method.into(),
        };
        value.validate()?;
        Ok(value)
    }

    /// Constructs distance-mode provenance after validating audit fields.
    pub fn distance_thresholds(radii_source: impl Into<String>) -> Result<Self, DomainError> {
        let value = Self::DistanceThresholds {
            radii_source: radii_source.into(),
        };
        value.validate()?;
        Ok(value)
    }

    /// Validates non-empty provenance metadata.
    pub fn validate(&self) -> Result<(), DomainError> {
        match self {
            Self::QuantumBackend {
                backend,
                version,
                method,
            } => {
                if backend.trim().is_empty() {
                    Err(DomainError::EmptyProvenanceField { field: "backend" })
                } else if version.trim().is_empty() {
                    Err(DomainError::EmptyProvenanceField { field: "version" })
                } else if method.trim().is_empty() {
                    Err(DomainError::EmptyProvenanceField { field: "method" })
                } else {
                    Ok(())
                }
            }
            Self::DistanceThresholds { radii_source } => {
                if radii_source.trim().is_empty() {
                    Err(DomainError::EmptyProvenanceField {
                        field: "radii_source",
                    })
                } else {
                    Ok(())
                }
            }
        }
    }

    /// Mode with which this provenance is consistent.
    pub const fn mode(&self) -> BondAnalysisMode {
        match self {
            Self::QuantumBackend { .. } => BondAnalysisMode::Quantum,
            Self::DistanceThresholds { .. } => BondAnalysisMode::DistanceFallback,
        }
    }
}

/// Canonical unordered pair of distinct atom IDs.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(try_from = "BondEndpointsWire")]
pub struct BondEndpoints {
    first: AtomId,
    second: AtomId,
}

#[derive(Deserialize)]
struct BondEndpointsWire {
    first: AtomId,
    second: AtomId,
}

impl BondEndpoints {
    /// Creates a canonical endpoint pair. Input order does not matter.
    pub fn new(a: AtomId, b: AtomId) -> Result<Self, DomainError> {
        if a == b {
            return Err(DomainError::IndistinctBondEndpoints);
        }
        if a <= b {
            Ok(Self {
                first: a,
                second: b,
            })
        } else {
            Ok(Self {
                first: b,
                second: a,
            })
        }
    }

    /// Canonical first endpoint.
    pub const fn first(self) -> AtomId {
        self.first
    }

    /// Canonical second endpoint.
    pub const fn second(self) -> AtomId {
        self.second
    }

    /// Returns true when `id` is either endpoint.
    pub const fn contains(self, id: AtomId) -> bool {
        self.first.get() == id.get() || self.second.get() == id.get()
    }
}

impl TryFrom<BondEndpointsWire> for BondEndpoints {
    type Error = DomainError;

    fn try_from(value: BondEndpointsWire) -> Result<Self, Self::Error> {
        Self::new(value.first, value.second)
    }
}

/// A derived bond cache record.
///
/// The record is approximate analysis output. It is not an authoritative
/// chemical bond and must not be edited as a source of truth.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "DerivedBondWire")]
pub struct DerivedBond {
    id: BondId,
    endpoints: BondEndpoints,
    order: Option<BondOrder>,
    mode: BondAnalysisMode,
    provenance: AnalysisProvenance,
    generation: CalculationGeneration,
    confidence: AnalysisConfidence,
}

#[derive(Deserialize)]
struct DerivedBondWire {
    id: BondId,
    endpoints: BondEndpoints,
    order: Option<BondOrder>,
    mode: BondAnalysisMode,
    provenance: AnalysisProvenance,
    generation: CalculationGeneration,
    confidence: AnalysisConfidence,
}

impl DerivedBond {
    pub(crate) fn new(
        id: BondId,
        endpoints: BondEndpoints,
        order: Option<BondOrder>,
        mode: BondAnalysisMode,
        provenance: AnalysisProvenance,
        generation: CalculationGeneration,
        confidence: AnalysisConfidence,
    ) -> Result<Self, DomainError> {
        let value = Self {
            id,
            endpoints,
            order,
            mode,
            provenance,
            generation,
            confidence,
        };
        value.validate()?;
        Ok(value)
    }

    /// Stable derived-bond ID while this derived connection remains present.
    pub const fn id(&self) -> BondId {
        self.id
    }

    /// Canonical endpoint atom IDs.
    pub const fn endpoints(&self) -> BondEndpoints {
        self.endpoints
    }

    /// Quantum bond order when meaningful. Distance fallback records use
    /// `None` because geometry alone does not supply a bond order.
    pub const fn order(&self) -> Option<BondOrder> {
        self.order
    }

    /// Analysis mode.
    pub const fn mode(&self) -> BondAnalysisMode {
        self.mode
    }

    /// Analysis provenance.
    pub fn provenance(&self) -> &AnalysisProvenance {
        &self.provenance
    }

    /// Calculation/analysis generation.
    pub const fn generation(&self) -> CalculationGeneration {
        self.generation
    }

    /// Source-reported confidence or explicit unknown.
    pub const fn confidence(&self) -> AnalysisConfidence {
        self.confidence
    }

    /// Validates consistency of mode, order and provenance.
    pub fn validate(&self) -> Result<(), DomainError> {
        self.provenance.validate()?;
        if self.provenance.mode() != self.mode {
            return Err(DomainError::InvalidDerivedBond {
                reason: "analysis provenance does not match bond mode",
            });
        }
        match self.mode {
            BondAnalysisMode::Quantum if self.order.is_none() => {
                Err(DomainError::InvalidDerivedBond {
                    reason: "quantum-mode bond lacks its bond order",
                })
            }
            BondAnalysisMode::DistanceFallback if self.order.is_some() => {
                Err(DomainError::InvalidDerivedBond {
                    reason: "distance fallback cannot supply a quantum bond order",
                })
            }
            _ => Ok(()),
        }
    }
}

impl TryFrom<DerivedBondWire> for DerivedBond {
    type Error = DomainError;

    fn try_from(value: DerivedBondWire) -> Result<Self, Self::Error> {
        Self::new(
            value.id,
            value.endpoints,
            value.order,
            value.mode,
            value.provenance,
            value.generation,
            value.confidence,
        )
    }
}

/// Input observation used to replace derived connectivity.
///
/// For quantum mode `order` must be `Some`; for distance fallback it must be
/// `None`. The scene validates this before committing a new cache.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BondObservation {
    /// Canonical endpoints.
    pub endpoints: BondEndpoints,
    /// Quantum order when available/meaningful.
    pub order: Option<BondOrder>,
    /// Source-reported confidence or explicit unknown.
    pub confidence: AnalysisConfidence,
}

/// Quantum bond-order observation supplied by an external backend/test double.
///
/// The domain never synthesizes these values. It only applies documented
/// hysteresis and stores them with provenance when a caller supplies them.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantumBondOrderObservation {
    /// Canonical endpoints.
    pub endpoints: BondEndpoints,
    /// Backend-supplied finite non-negative bond order.
    pub order: BondOrder,
    /// Backend/source-reported confidence.
    pub confidence: AnalysisConfidence,
}

/// In-memory derived connectivity cache.
///
/// The cache is deliberately separate from authoritative atoms/electronic
/// state. `analyzed_structure_revision` identifies which authoritative
/// structural revision it describes; callers must inspect staleness before
/// presenting it as current.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DerivedConnectivity {
    bonds: BTreeMap<BondId, DerivedBond>,
    last_mode: Option<BondAnalysisMode>,
    last_generation: Option<CalculationGeneration>,
    last_thresholds: Option<BondAnalysisThresholds>,
    analyzed_structure_revision: Option<u64>,
}

impl DerivedConnectivity {
    /// Iterate over cached bonds in stable ID order.
    pub fn bonds(&self) -> impl Iterator<Item = &DerivedBond> + '_ {
        self.bonds.values()
    }

    /// Get a bond by stable ID.
    pub fn bond(&self, id: BondId) -> Option<&DerivedBond> {
        self.bonds.get(&id)
    }

    /// Find a currently cached bond by endpoints.
    pub fn find_by_endpoints(&self, endpoints: BondEndpoints) -> Option<&DerivedBond> {
        self.bonds
            .values()
            .find(|bond| bond.endpoints() == endpoints)
    }

    /// Number of currently cached derived bonds.
    pub fn len(&self) -> usize {
        self.bonds.len()
    }

    /// True when the cache contains no bonds. This does not mean "never
    /// analyzed": inspect the metadata accessors as well.
    pub fn is_empty(&self) -> bool {
        self.bonds.is_empty()
    }

    /// Mode of the latest analysis, even if it produced zero bonds.
    pub const fn last_mode(&self) -> Option<BondAnalysisMode> {
        self.last_mode
    }

    /// Generation of the latest analysis, even if it produced zero bonds.
    pub const fn last_generation(&self) -> Option<CalculationGeneration> {
        self.last_generation
    }

    /// Exact hysteresis thresholds used by the latest analysis. Connectivity
    /// freshness must include these values: they parameterize derivation but
    /// are not authoritative force-calculation input.
    pub const fn last_thresholds(&self) -> Option<BondAnalysisThresholds> {
        self.last_thresholds
    }

    /// Authoritative structure revision described by this cache.
    pub const fn analyzed_structure_revision(&self) -> Option<u64> {
        self.analyzed_structure_revision
    }

    pub(crate) fn replace(
        &mut self,
        bonds: BTreeMap<BondId, DerivedBond>,
        mode: BondAnalysisMode,
        generation: CalculationGeneration,
        thresholds: BondAnalysisThresholds,
        structure_revision: u64,
    ) {
        self.bonds = bonds;
        self.last_mode = Some(mode);
        self.last_generation = Some(generation);
        self.last_thresholds = Some(thresholds);
        self.analyzed_structure_revision = Some(structure_revision);
    }

    pub(crate) fn remove_incident_to(&mut self, atom: AtomId) -> Vec<DerivedBond> {
        let ids: Vec<BondId> = self
            .bonds
            .values()
            .filter(|bond| bond.endpoints().contains(atom))
            .map(DerivedBond::id)
            .collect();
        let mut removed = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(bond) = self.bonds.remove(&id) {
                removed.push(bond);
            }
        }
        removed
    }

    /// Validates cache-local consistency. Endpoint existence is validated by
    /// the containing scene because the cache does not own atoms.
    pub fn validate(&self) -> Result<(), DomainError> {
        let metadata_count = usize::from(self.last_mode.is_some())
            + usize::from(self.last_generation.is_some())
            + usize::from(self.last_thresholds.is_some())
            + usize::from(self.analyzed_structure_revision.is_some());
        if metadata_count != 0 && metadata_count != 4 {
            return Err(DomainError::InvalidConnectivity {
                reason: "analysis metadata is only partially present",
            });
        }
        if !self.bonds.is_empty() && metadata_count != 4 {
            return Err(DomainError::InvalidConnectivity {
                reason: "bonds exist without analysis metadata",
            });
        }

        let mut endpoint_pairs = BTreeSet::new();
        for (key, bond) in &self.bonds {
            if *key != bond.id() {
                return Err(DomainError::InvalidConnectivity {
                    reason: "bond map key does not match record ID",
                });
            }
            bond.validate()
                .map_err(|_| DomainError::InvalidConnectivity {
                    reason: "invalid derived bond record",
                })?;
            if Some(bond.mode()) != self.last_mode {
                return Err(DomainError::InvalidConnectivity {
                    reason: "bond mode differs from latest analysis mode",
                });
            }
            if Some(bond.generation()) != self.last_generation {
                return Err(DomainError::InvalidConnectivity {
                    reason: "bond generation differs from latest analysis generation",
                });
            }
            if !endpoint_pairs.insert(bond.endpoints()) {
                return Err(DomainError::InvalidConnectivity {
                    reason: "duplicate endpoint pair",
                });
            }
        }
        Ok(())
    }
}

/// Applies binding quantum hysteresis to one pair.
///
/// Absent bonds form at `order >= formation`; present bonds are removed only
/// when `order < removal`. Between thresholds the prior state is preserved.
pub fn quantum_pair_is_bonded(
    previously_present: bool,
    order: BondOrder,
    thresholds: &BondAnalysisThresholds,
) -> bool {
    if previously_present {
        order.value() >= thresholds.quantum_removal_order().value()
    } else {
        order.value() >= thresholds.quantum_formation_order().value()
    }
}

/// Applies binding distance hysteresis to one pair.
///
/// Absent bonds form at `distance <= formation * radius_sum`; present bonds
/// are removed only when `distance > removal * radius_sum`. Between thresholds
/// the prior state is preserved. Radii must be finite positive angstrom values.
pub fn distance_pair_is_bonded(
    previously_present: bool,
    distance: Angstrom,
    first_radius: Angstrom,
    second_radius: Angstrom,
    thresholds: &BondAnalysisThresholds,
) -> Result<bool, DomainError> {
    if first_radius.value() <= 0.0 || second_radius.value() <= 0.0 {
        return Err(DomainError::NonPositive {
            field: "covalent radius",
        });
    }
    if distance.value() < 0.0 {
        return Err(DomainError::Negative {
            field: "interatomic distance",
        });
    }
    let radius_sum = first_radius.value() + second_radius.value();
    if !radius_sum.is_finite() {
        return Err(DomainError::NonFiniteCalculation {
            field: "covalent radius sum",
        });
    }
    let formation_distance = thresholds.distance_formation_ratio().value() * radius_sum;
    let removal_distance = thresholds.distance_removal_ratio().value() * radius_sum;
    if !formation_distance.is_finite() || !removal_distance.is_finite() {
        return Err(DomainError::NonFiniteCalculation {
            field: "distance hysteresis threshold",
        });
    }

    if previously_present {
        Ok(distance.value() <= removal_distance)
    } else {
        Ok(distance.value() <= formation_distance)
    }
}
