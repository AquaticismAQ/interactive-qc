//! Static, backend-independent reference cases for initial validation screening.
//!
//! This module intentionally has no dependency on either quantum backend or on
//! domain types. Coordinates are Cartesian positions in angstroms, internal
//! distances are in angstroms, angles are in degrees, and gradient screening is
//! expressed in hartree/bohr.
//!
//! The geometries are reference inputs for the exact neutral gas-phase cases
//! listed here. They are not a claim that a particular method will reproduce
//! them, and the geometry citations are not total-energy accuracy references.
//! Total energies obtained for these cases are suitable only for same-code,
//! same-method, same-version regression comparisons unless compatible energy
//! references and tolerances are separately defined.

use std::error::Error;
use std::fmt;
use std::sync::OnceLock;

/// Owner-approved reference H-H length for molecular hydrogen, in angstroms.
pub const H2_REFERENCE_HH_DISTANCE_ANGSTROM: f64 = 0.741;
/// Owner-approved reference O-H length for water, in angstroms.
pub const H2O_REFERENCE_OH_DISTANCE_ANGSTROM: f64 = 0.9578;
/// Owner-approved reference H-O-H angle for water, in degrees.
pub const H2O_REFERENCE_HOH_ANGLE_DEGREES: f64 = 104.4776;
/// Owner-approved reference C-H length for methane, in angstroms.
pub const CH4_REFERENCE_CH_DISTANCE_ANGSTROM: f64 = 1.087;
/// Owner-approved legacy spectroscopic N-H length for ammonia, in angstroms.
///
/// The CCCBDB/Herzberg provenance does not clearly identify this as an `re`
/// value; see the case provenance note before interpreting it.
pub const NH3_REFERENCE_NH_DISTANCE_ANGSTROM: f64 = 1.0124;
/// Owner-approved legacy spectroscopic H-N-H angle for ammonia, in degrees.
///
/// The CCCBDB/Herzberg provenance does not clearly identify the geometric type.
pub const NH3_REFERENCE_HNH_ANGLE_DEGREES: f64 = 106.67;
/// Owner-approved equilibrium C-O length for carbon dioxide, in angstroms.
pub const CO2_REFERENCE_CO_DISTANCE_ANGSTROM: f64 = 1.16005;

/// Owner-approved provisional screening limit for a bond-length observable.
///
/// This is a screening criterion for the reference cases only, not proof of
/// general predictive accuracy.
pub const SCREENING_BOND_LENGTH_LIMIT_ANGSTROM: f64 = 0.03;
/// Owner-approved provisional screening limit for an angle observable.
///
/// This is a screening criterion for the reference cases only, not proof of
/// general predictive accuracy.
pub const SCREENING_ANGLE_LIMIT_DEGREES: f64 = 3.0;
/// Owner-approved provisional screening limit for analytic gradients compared
/// with finite differences, in hartree/bohr.
///
/// This is a screening criterion for the reference cases only, not proof of
/// general predictive accuracy.
pub const SCREENING_GRADIENT_LIMIT_HARTREE_PER_BOHR: f64 = 1.0e-4;

/// Required finite-difference displacement for validation metadata, in bohr.
pub const FINITE_DIFFERENCE_DISPLACEMENT_BOHR: f64 = 0.001;
/// Upper bound for the SCF `conv_tol` used in finite-difference validation.
pub const FINITE_DIFFERENCE_SCF_CONV_TOL_UPPER_BOUND: f64 = 1.0e-9;
/// Minimum PySCF DFT grid level for finite-difference validation.
pub const PYSCF_FD_DFT_GRID_LEVEL_MINIMUM: u32 = 5;

/// Energy-reference policy copied into every case.
///
/// No raw total-energy accuracy reference is asserted here. In particular, the
/// geometry citations do not establish compatible total-energy references for
/// PySCF, xTB, or any particular method/basis/parameter set.
pub const ENERGY_REFERENCE_NOTE: &str = "No raw total-energy accuracy reference is asserted by this case. Total energies are suitable only for same-code, same-method, same-version regression comparisons unless compatible energy references and tolerances are separately defined.";

/// Identifier for each required minimum reference case.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ReferenceCaseId {
    /// Molecular hydrogen, H2.
    H2,
    /// Water, H2O.
    H2O,
    /// Methane, CH4.
    CH4,
    /// Ammonia, NH3.
    NH3,
    /// Carbon dioxide, CO2.
    CO2,
    /// Isolated atomic hydrogen.
    H,
    /// Isolated atomic carbon.
    C,
    /// Isolated atomic nitrogen.
    N,
    /// Isolated atomic oxygen.
    O,
}

impl ReferenceCaseId {
    /// All required cases in deterministic order.
    pub const ALL: [Self; 9] = [
        Self::H2,
        Self::H2O,
        Self::CH4,
        Self::NH3,
        Self::CO2,
        Self::H,
        Self::C,
        Self::N,
        Self::O,
    ];

    /// ASCII formula-like identifier.
    pub const fn formula(self) -> &'static str {
        match self {
            Self::H2 => "H2",
            Self::H2O => "H2O",
            Self::CH4 => "CH4",
            Self::NH3 => "NH3",
            Self::CO2 => "CO2",
            Self::H => "H",
            Self::C => "C",
            Self::N => "N",
            Self::O => "O",
        }
    }

    /// Human-facing case name.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::H2 => "molecular hydrogen",
            Self::H2O => "water",
            Self::CH4 => "methane",
            Self::NH3 => "ammonia",
            Self::CO2 => "carbon dioxide",
            Self::H => "atomic hydrogen",
            Self::C => "atomic carbon",
            Self::N => "atomic nitrogen",
            Self::O => "atomic oxygen",
        }
    }
}

/// Neutral gas-phase electronic-state input common to both backend adapters.
///
/// `pyscf_spin_unpaired` is the PySCF spin/unpaired-electron count and
/// `xtb_uhf` is the xTB UHF count. For every case here both are exactly
/// `multiplicity - 1`, as approved for the validation matrix. These counts are
/// input metadata only; they do not assert that the selected multiplicity is a
/// ground state.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ElectronicState {
    charge: i32,
    multiplicity: u32,
    pyscf_spin_unpaired: u32,
    xtb_uhf: u32,
}

impl ElectronicState {
    const fn new(charge: i32, multiplicity: u32, pyscf_spin_unpaired: u32, xtb_uhf: u32) -> Self {
        Self {
            charge,
            multiplicity,
            pyscf_spin_unpaired,
            xtb_uhf,
        }
    }

    /// Total charge in elementary-charge units.
    pub const fn charge(self) -> i32 {
        self.charge
    }

    /// Total spin multiplicity.
    pub const fn multiplicity(self) -> u32 {
        self.multiplicity
    }

    /// PySCF spin/unpaired-electron count.
    pub const fn pyscf_spin_unpaired(self) -> u32 {
        self.pyscf_spin_unpaired
    }

    /// xTB UHF count.
    pub const fn xtb_uhf(self) -> u32 {
        self.xtb_uhf
    }

    /// Returns true when both backend input counts equal multiplicity - 1.
    pub const fn has_consistent_backend_spin_counts(self) -> bool {
        self.multiplicity > 0
            && self.pyscf_spin_unpaired == self.multiplicity - 1
            && self.xtb_uhf == self.multiplicity - 1
    }
}

/// Physical phase represented by the reference cases.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ReferencePhase {
    /// Isolated gas-phase species without solvent or periodic boundary conditions.
    GasPhase,
}

impl ReferencePhase {
    /// Stable machine-readable phase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GasPhase => "gas phase",
        }
    }
}

/// Standard atomic number Z of one element symbol used in the reference cases.
///
/// This is deliberately limited to the elements appearing in the nine static
/// reference cases (hydrogen, carbon, nitrogen and oxygen). It is not a
/// periodic-table database and must not be treated as one. The values are the
/// standard elemental identities H=1, C=6, N=7 and O=8; no other chemical
/// claim is encoded here. Symbols outside this small set, including real
/// elements that simply do not appear in the reference cases, return `None`
/// so that nuclear identity is never silently assumed.
pub fn reference_element_atomic_number(symbol: &str) -> Option<u16> {
    match symbol {
        "H" => Some(1),
        "C" => Some(6),
        "N" => Some(7),
        "O" => Some(8),
        _ => None,
    }
}

/// One atom in a reference geometry.
///
/// The exact element symbol is the single source of truth for element
/// identity. The atomic number is derived mechanically from it through
/// [`reference_element_atomic_number`] rather than stored separately, so the
/// two cannot disagree.
#[derive(Clone, Debug, PartialEq)]
pub struct ReferenceAtom {
    element_symbol: &'static str,
    position_angstrom: [f64; 3],
}

impl ReferenceAtom {
    /// Creates one atom entry. Coordinates are in angstroms.
    pub const fn new(element_symbol: &'static str, position_angstrom: [f64; 3]) -> Self {
        Self {
            element_symbol,
            position_angstrom,
        }
    }

    /// Element symbol supplied to backend input generation.
    pub const fn element_symbol(&self) -> &'static str {
        self.element_symbol
    }

    /// Atomic number Z derived from the exact element symbol.
    ///
    /// Every atom of the nine static reference cases has a mapped atomic
    /// number; this is enforced when a [`ReferenceCase`] is constructed.
    /// `None` means the symbol is outside the deliberately small
    /// reference-case element set, not that the atom has no atomic number.
    pub fn atomic_number(&self) -> Option<u16> {
        reference_element_atomic_number(self.element_symbol)
    }

    /// Cartesian position in angstroms.
    pub const fn position_angstrom(&self) -> [f64; 3] {
        self.position_angstrom
    }
}

/// Explicit geometric-reference typing.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum GeometryReferenceKind {
    /// Equilibrium internuclear geometry, conventionally labeled `re`.
    EquilibriumRe,
    /// Legacy spectroscopic geometry whose precise type (`re`, `r0`, `rg`, or
    /// another operational type) is not clear in the cited entry.
    LegacySpectroscopicTypeUnclear,
    /// A single isolated atom placed at the origin by convention. There is no
    /// internal geometry to cite.
    IsolatedAtomPoint,
}

impl GeometryReferenceKind {
    /// Compact stable label for reports and provenance output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EquilibriumRe => "re",
            Self::LegacySpectroscopicTypeUnclear => "legacy spectroscopic, type unclear",
            Self::IsolatedAtomPoint => "isolated atom point",
        }
    }
}

/// Bibliographic or database provenance for a geometry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceCitation {
    label: &'static str,
    citation: &'static str,
    doi: Option<&'static str>,
    url: Option<&'static str>,
}

impl SourceCitation {
    const fn new(
        label: &'static str,
        citation: &'static str,
        doi: Option<&'static str>,
        url: Option<&'static str>,
    ) -> Self {
        Self {
            label,
            citation,
            doi,
            url,
        }
    }

    /// Short source-role label.
    pub const fn label(&self) -> &'static str {
        self.label
    }

    /// Human-readable citation string.
    pub const fn citation(&self) -> &'static str {
        self.citation
    }

    /// DOI without a resolver prefix, when one is known.
    pub const fn doi(&self) -> Option<&'static str> {
        self.doi
    }

    /// Source URL, generally a CCCBDB page or DOI resolver URL.
    pub const fn url(&self) -> Option<&'static str> {
        self.url
    }
}

/// Geometry type, citations, and interpretation notes for one case.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GeometryProvenance {
    kind: GeometryReferenceKind,
    sources: Vec<SourceCitation>,
    note: &'static str,
}

impl GeometryProvenance {
    fn new(kind: GeometryReferenceKind, sources: Vec<SourceCitation>, note: &'static str) -> Self {
        Self {
            kind,
            sources,
            note,
        }
    }

    /// Explicit geometric-reference type.
    pub const fn kind(&self) -> GeometryReferenceKind {
        self.kind
    }

    /// Literature/database provenance. Isolated atoms have no geometry sources.
    pub fn sources(&self) -> &[SourceCitation] {
        &self.sources
    }

    /// Interpretive note, including uncertainty in reference typing.
    pub const fn note(&self) -> &'static str {
        self.note
    }
}

/// Kind of geometric observable used in screening.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ObservableKind {
    /// Internuclear distance in angstroms.
    BondLength,
    /// Three-center angle in degrees.
    BondAngle,
}

impl ObservableKind {
    /// Unit of the observable and its screening limit.
    pub const fn unit(self) -> &'static str {
        match self {
            Self::BondLength => "angstrom",
            Self::BondAngle => "degree",
        }
    }

    /// Exact owner-approved provisional screening limit for this observable kind.
    pub const fn screening_limit(self) -> f64 {
        match self {
            Self::BondLength => SCREENING_BOND_LENGTH_LIMIT_ANGSTROM,
            Self::BondAngle => SCREENING_ANGLE_LIMIT_DEGREES,
        }
    }
}

/// One geometric observable identified by zero-based atom indices.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum GeometricObservable {
    /// Distance between `first` and `second`, in angstroms.
    Distance {
        /// Zero-based index of the first atom.
        first: usize,
        /// Zero-based index of the second atom.
        second: usize,
    },
    /// Angle `first`-`vertex`-`third`, in degrees.
    Angle {
        /// Zero-based index of one terminal atom.
        first: usize,
        /// Zero-based index of the vertex atom.
        vertex: usize,
        /// Zero-based index of the other terminal atom.
        third: usize,
    },
}

impl GeometricObservable {
    /// Constructs a distance observable.
    pub const fn distance(first: usize, second: usize) -> Self {
        Self::Distance { first, second }
    }

    /// Constructs an angle observable `first`-`vertex`-`third`.
    pub const fn angle(first: usize, vertex: usize, third: usize) -> Self {
        Self::Angle {
            first,
            vertex,
            third,
        }
    }

    /// Kind of this observable.
    pub const fn kind(self) -> ObservableKind {
        match self {
            Self::Distance { .. } => ObservableKind::BondLength,
            Self::Angle { .. } => ObservableKind::BondAngle,
        }
    }
}

/// Whether an observable's numerical expectation is directly reported or a
/// consequence of the symmetric construction.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ReferenceValueStatus {
    /// The numerical value is directly present in, or directly specified by,
    /// the cited reference/provenance for the case.
    DirectlyReportedReferenceValue,
    /// The numerical value is derived from symmetry or from the mathematical
    /// construction rather than being an independent measurement.
    ConstructionOrSymmetryDerived,
}

impl ReferenceValueStatus {
    /// Stable label for reports.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DirectlyReportedReferenceValue => "directly reported reference value",
            Self::ConstructionOrSymmetryDerived => "construction or symmetry derived",
        }
    }
}

/// A set of symmetry-equivalent observables screened against one reference value.
///
/// The screening limit stored here is selected mechanically from the observable
/// kind: 0.03 Å for lengths and 3° for angles. These are provisional screening
/// criteria only, not proof of general accuracy.
#[derive(Clone, Debug, PartialEq)]
pub struct ScreenedObservableGroup {
    label: &'static str,
    kind: ObservableKind,
    members: Vec<GeometricObservable>,
    reference_value: f64,
    reference_value_status: ReferenceValueStatus,
    screening_limit: f64,
}

impl ScreenedObservableGroup {
    /// Creates a group and derives its screening limit from `kind`.
    pub fn new(
        label: &'static str,
        kind: ObservableKind,
        members: Vec<GeometricObservable>,
        reference_value: f64,
        reference_value_status: ReferenceValueStatus,
    ) -> Self {
        Self {
            label,
            kind,
            members,
            reference_value,
            reference_value_status,
            screening_limit: kind.screening_limit(),
        }
    }

    /// Human-readable group label.
    pub const fn label(&self) -> &'static str {
        self.label
    }

    /// Observable kind shared by every member.
    pub const fn kind(&self) -> ObservableKind {
        self.kind
    }

    /// Symmetry-equivalent observables in this group.
    pub fn members(&self) -> &[GeometricObservable] {
        &self.members
    }

    /// Reference value in the unit returned by [`ObservableKind::unit`].
    pub const fn reference_value(&self) -> f64 {
        self.reference_value
    }

    /// Whether the value is directly reported or construction-derived.
    pub const fn reference_value_status(&self) -> ReferenceValueStatus {
        self.reference_value_status
    }

    /// Exact provisional screening limit in the observable unit.
    pub const fn screening_limit(&self) -> f64 {
        self.screening_limit
    }
}

/// Errors from geometric helper validation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GeometryError {
    /// An observable referenced an atom index outside the coordinate array.
    AtomIndexOutOfRange {
        /// Requested zero-based atom index.
        atom_index: usize,
        /// Number of coordinate entries.
        atom_count: usize,
    },
    /// A coordinate component was NaN or infinite.
    NonFiniteCoordinate {
        /// Zero-based atom index containing the invalid component.
        atom_index: usize,
        /// Cartesian component index: 0=x, 1=y, 2=z.
        component: usize,
    },
    /// A distance observable was zero-length or otherwise degenerate.
    DegenerateDistance {
        /// First atom index.
        first: usize,
        /// Second atom index.
        second: usize,
    },
    /// An angle observable had repeated indices or a zero-length arm.
    DegenerateAngle {
        /// First terminal atom index.
        first: usize,
        /// Vertex atom index.
        vertex: usize,
        /// Third terminal atom index.
        third: usize,
    },
    /// A symmetry-equivalent observable group had no members.
    EmptyObservableSet,
    /// A group member did not have the kind declared by its group.
    ObservableKindMismatch {
        /// Kind declared by the group.
        expected: ObservableKind,
        /// Kind of the offending member.
        actual: ObservableKind,
    },
    /// Finite inputs led to a non-finite intermediate or result.
    NonFiniteResult,
}

impl fmt::Display for GeometryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::AtomIndexOutOfRange {
                atom_index,
                atom_count,
            } => write!(
                f,
                "atom index {atom_index} is outside coordinate array of length {atom_count}"
            ),
            Self::NonFiniteCoordinate {
                atom_index,
                component,
            } => write!(
                f,
                "coordinate component {component} of atom {atom_index} is not finite"
            ),
            Self::DegenerateDistance { first, second } => {
                write!(f, "distance observable ({first}, {second}) is degenerate")
            }
            Self::DegenerateAngle {
                first,
                vertex,
                third,
            } => write!(
                f,
                "angle observable ({first}, {vertex}, {third}) is degenerate"
            ),
            Self::EmptyObservableSet => write!(f, "observable set is empty"),
            Self::ObservableKindMismatch { expected, actual } => write!(
                f,
                "observable kind mismatch: expected {expected:?}, found {actual:?}"
            ),
            Self::NonFiniteResult => {
                write!(f, "geometric calculation produced a non-finite result")
            }
        }
    }
}

impl Error for GeometryError {}

fn finite_point(points: &[[f64; 3]], atom_index: usize) -> Result<[f64; 3], GeometryError> {
    let point = points
        .get(atom_index)
        .copied()
        .ok_or(GeometryError::AtomIndexOutOfRange {
            atom_index,
            atom_count: points.len(),
        })?;
    for (component, value) in point.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(GeometryError::NonFiniteCoordinate {
                atom_index,
                component,
            });
        }
    }
    Ok(point)
}

/// Computes an internuclear distance in angstroms from Cartesian coordinates.
///
/// The function validates indices, finite coordinates, finite arithmetic, and
/// zero-length degeneracies. It deliberately operates only on `[f64; 3]` data.
pub fn distance_angstrom(
    points: &[[f64; 3]],
    first: usize,
    second: usize,
) -> Result<f64, GeometryError> {
    if first == second {
        return Err(GeometryError::DegenerateDistance { first, second });
    }
    let a = finite_point(points, first)?;
    let b = finite_point(points, second)?;
    let delta = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let squared = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
    let distance = squared.sqrt();
    if !distance.is_finite() {
        return Err(GeometryError::NonFiniteResult);
    }
    if distance == 0.0 {
        return Err(GeometryError::DegenerateDistance { first, second });
    }
    Ok(distance)
}

/// Computes the angle `first`-`vertex`-`third` in degrees.
///
/// Collinear 0° and 180° angles are valid. Repeated atom indices, zero-length
/// arms, invalid indices, non-finite coordinates and non-finite arithmetic are
/// rejected. The cosine ratio is clamped only after finite validation so that
/// roundoff at ideal linear/tetrahedral geometries does not become a NaN.
pub fn angle_degrees(
    points: &[[f64; 3]],
    first: usize,
    vertex: usize,
    third: usize,
) -> Result<f64, GeometryError> {
    if first == vertex || first == third || vertex == third {
        return Err(GeometryError::DegenerateAngle {
            first,
            vertex,
            third,
        });
    }

    let a = finite_point(points, first)?;
    let v = finite_point(points, vertex)?;
    let c = finite_point(points, third)?;

    let arm_a = [a[0] - v[0], a[1] - v[1], a[2] - v[2]];
    let arm_c = [c[0] - v[0], c[1] - v[1], c[2] - v[2]];
    let norm_a = (arm_a[0] * arm_a[0] + arm_a[1] * arm_a[1] + arm_a[2] * arm_a[2]).sqrt();
    let norm_c = (arm_c[0] * arm_c[0] + arm_c[1] * arm_c[1] + arm_c[2] * arm_c[2]).sqrt();

    if !norm_a.is_finite() || !norm_c.is_finite() {
        return Err(GeometryError::NonFiniteResult);
    }
    if norm_a == 0.0 || norm_c == 0.0 {
        return Err(GeometryError::DegenerateAngle {
            first,
            vertex,
            third,
        });
    }

    let dot = arm_a[0] * arm_c[0] + arm_a[1] * arm_c[1] + arm_a[2] * arm_c[2];
    let denominator = norm_a * norm_c;
    if !dot.is_finite() || !denominator.is_finite() {
        return Err(GeometryError::NonFiniteResult);
    }
    let cosine = dot / denominator;
    if !cosine.is_finite() {
        return Err(GeometryError::NonFiniteResult);
    }
    let angle = cosine.clamp(-1.0, 1.0).acos().to_degrees();
    if !angle.is_finite() {
        return Err(GeometryError::NonFiniteResult);
    }
    Ok(angle)
}

/// Evaluates one geometric observable.
pub fn observable_value(
    points: &[[f64; 3]],
    observable: GeometricObservable,
) -> Result<f64, GeometryError> {
    match observable {
        GeometricObservable::Distance { first, second } => distance_angstrom(points, first, second),
        GeometricObservable::Angle {
            first,
            vertex,
            third,
        } => angle_degrees(points, first, vertex, third),
    }
}

/// Extracts every member of a symmetry-equivalent observable group.
///
/// The returned vector has the same ordering as `group.members()`. Empty groups,
/// kind mismatches, invalid indices, non-finite values and degeneracies are
/// errors rather than silently skipped data.
pub fn extract_observable_group(
    points: &[[f64; 3]],
    group: &ScreenedObservableGroup,
) -> Result<Vec<f64>, GeometryError> {
    if group.members().is_empty() {
        return Err(GeometryError::EmptyObservableSet);
    }

    let mut values = Vec::with_capacity(group.members().len());
    for &member in group.members() {
        let actual = member.kind();
        if actual != group.kind() {
            return Err(GeometryError::ObservableKindMismatch {
                expected: group.kind(),
                actual,
            });
        }
        let value = observable_value(points, member)?;
        if !value.is_finite() {
            return Err(GeometryError::NonFiniteResult);
        }
        values.push(value);
    }
    Ok(values)
}

/// Returns the maximum absolute deviation from a reference value.
pub fn max_abs_deviation(values: &[f64], reference_value: f64) -> Result<f64, GeometryError> {
    if values.is_empty() {
        return Err(GeometryError::EmptyObservableSet);
    }
    if !reference_value.is_finite() || values.iter().any(|value| !value.is_finite()) {
        return Err(GeometryError::NonFiniteResult);
    }
    Ok(values
        .iter()
        .map(|value| (value - reference_value).abs())
        .fold(0.0, f64::max))
}

/// Returns the maximum pairwise spread within an equivalence group.
pub fn max_pairwise_spread(values: &[f64]) -> Result<f64, GeometryError> {
    if values.is_empty() {
        return Err(GeometryError::EmptyObservableSet);
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(GeometryError::NonFiniteResult);
    }

    let minimum = values.iter().copied().fold(f64::INFINITY, f64::min);
    let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let spread = maximum - minimum;
    if !spread.is_finite() {
        return Err(GeometryError::NonFiniteResult);
    }
    Ok(spread)
}

/// Owner-approved provisional screening limits and their interpretation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreeningCriteria {
    bond_length_limit_angstrom: f64,
    angle_limit_degrees: f64,
    gradient_limit_hartree_per_bohr: f64,
    label: &'static str,
    caveat: &'static str,
    geometry_application: &'static str,
}

impl ScreeningCriteria {
    /// Bond-length screening limit in angstroms.
    pub const fn bond_length_limit_angstrom(self) -> f64 {
        self.bond_length_limit_angstrom
    }

    /// Angle screening limit in degrees.
    pub const fn angle_limit_degrees(self) -> f64 {
        self.angle_limit_degrees
    }

    /// Analytic-gradient versus finite-difference screening limit in hartree/bohr.
    pub const fn gradient_limit_hartree_per_bohr(self) -> f64 {
        self.gradient_limit_hartree_per_bohr
    }

    /// Explicit classification of these numbers.
    pub const fn label(self) -> &'static str {
        self.label
    }

    /// Accuracy caveat that must accompany use of the criteria.
    pub const fn caveat(self) -> &'static str {
        self.caveat
    }

    /// Description of how geometric limits map to observable groups.
    pub const fn geometry_application(self) -> &'static str {
        self.geometry_application
    }
}

/// Exact owner-approved provisional screening criteria.
///
/// These are screening gates for the minimum reference cases only. Passing them
/// is not proof of general predictive accuracy.
pub const PROVISIONAL_SCREENING_CRITERIA: ScreeningCriteria = ScreeningCriteria {
    bond_length_limit_angstrom: SCREENING_BOND_LENGTH_LIMIT_ANGSTROM,
    angle_limit_degrees: SCREENING_ANGLE_LIMIT_DEGREES,
    gradient_limit_hartree_per_bohr: SCREENING_GRADIENT_LIMIT_HARTREE_PER_BOHR,
    label: "provisional screening criteria",
    caveat: "These limits are screening checks for the specified reference cases only; passing them is not proof of general accuracy.",
    geometry_application: "Bond-length limits apply to every member of each bond-length equivalence group; angle limits apply to every member of each angle equivalence group in the molecular reference cases.",
};

/// Finite-difference scheme required for validation comparisons.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum FiniteDifferenceScheme {
    /// Central difference using paired positive and negative displacements.
    Central,
}

impl FiniteDifferenceScheme {
    /// Stable machine-readable label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Central => "central",
        }
    }
}

/// PySCF DFT grid-pruning setting representable in finite-difference provenance.
///
/// [`Self::NoPruning`] is the only setting compliant with the owner-approved
/// finite-difference protocol. The pruned variant exists so observed run
/// metadata can record a non-compliant setting exactly instead of downgrading
/// it to unknown or silently treating it as compliant.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum PyscfDftGridPruningPolicy {
    /// Pruned grids must not be used for these finite-difference checks.
    NoPruning,
    /// PySCF's predefined `nwchem_prune` grid pruning. This is explicit,
    /// exactly recorded non-compliance with the finite-difference protocol.
    NwchemPrune,
}

impl PyscfDftGridPruningPolicy {
    /// Stable machine-readable label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoPruning => "no pruning",
            Self::NwchemPrune => "nwchem_prune",
        }
    }
}

/// Protocol metadata for PySCF finite-difference gradient checks.
///
/// This is metadata only. No backend process execution, numerical differentiation,
/// or PySCF object construction is implemented in this module.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PyscfFiniteDifferenceProtocol {
    scheme: FiniteDifferenceScheme,
    displacement_bohr: f64,
    scf_conv_tol_upper_bound: f64,
    dft_grid_level_minimum: u32,
    dft_grid_pruning_policy: PyscfDftGridPruningPolicy,
    note: &'static str,
}

impl PyscfFiniteDifferenceProtocol {
    /// Required finite-difference scheme.
    pub const fn scheme(self) -> FiniteDifferenceScheme {
        self.scheme
    }

    /// Required finite-difference displacement in bohr.
    pub const fn displacement_bohr(self) -> f64 {
        self.displacement_bohr
    }

    /// SCF `conv_tol` must be less than or equal to this upper bound.
    pub const fn scf_conv_tol_upper_bound(self) -> f64 {
        self.scf_conv_tol_upper_bound
    }

    /// PySCF DFT grid level must be greater than or equal to this minimum.
    pub const fn dft_grid_level_minimum(self) -> u32 {
        self.dft_grid_level_minimum
    }

    /// Required DFT grid-pruning policy.
    pub const fn dft_grid_pruning_policy(self) -> PyscfDftGridPruningPolicy {
        self.dft_grid_pruning_policy
    }

    /// Scope/limitations note.
    pub const fn note(self) -> &'static str {
        self.note
    }
}

/// Required protocol metadata for PySCF finite-difference gradient checks.
pub const PYSCF_FINITE_DIFFERENCE_PROTOCOL: PyscfFiniteDifferenceProtocol =
    PyscfFiniteDifferenceProtocol {
        scheme: FiniteDifferenceScheme::Central,
        displacement_bohr: FINITE_DIFFERENCE_DISPLACEMENT_BOHR,
        scf_conv_tol_upper_bound: FINITE_DIFFERENCE_SCF_CONV_TOL_UPPER_BOUND,
        dft_grid_level_minimum: PYSCF_FD_DFT_GRID_LEVEL_MINIMUM,
        dft_grid_pruning_policy: PyscfDftGridPruningPolicy::NoPruning,
        note: "Metadata only: central-difference PySCF validation requires displacement 0.001 bohr, SCF conv_tol <= 1e-9, DFT grid level >= 5, and no grid pruning; backend execution is not implemented in this module.",
    };

/// One complete static reference case.
#[derive(Clone, Debug, PartialEq)]
pub struct ReferenceCase {
    id: ReferenceCaseId,
    formula: &'static str,
    name: &'static str,
    phase: ReferencePhase,
    electronic_state: ElectronicState,
    atoms: Vec<ReferenceAtom>,
    geometry_provenance: GeometryProvenance,
    screened_observable_groups: Vec<ScreenedObservableGroup>,
    energy_reference_note: &'static str,
}

impl ReferenceCase {
    fn new(
        id: ReferenceCaseId,
        electronic_state: ElectronicState,
        atoms: Vec<ReferenceAtom>,
        geometry_provenance: GeometryProvenance,
        screened_observable_groups: Vec<ScreenedObservableGroup>,
    ) -> Self {
        // Element identity in a reference case must be complete enough for
        // validation to compare nuclear identity exactly. Because this is the
        // only constructor, every reference case that can exist has a mapped
        // atomic number for each atom; extending the case set to another
        // element requires extending `reference_element_atomic_number` first.
        for atom in &atoms {
            assert!(
                atom.atomic_number().is_some(),
                "reference case {} uses element symbol `{}`, which is outside the deliberately limited reference-case atomic-number mapping",
                id.formula(),
                atom.element_symbol()
            );
        }
        Self {
            id,
            formula: id.formula(),
            name: id.display_name(),
            phase: ReferencePhase::GasPhase,
            electronic_state,
            atoms,
            geometry_provenance,
            screened_observable_groups,
            energy_reference_note: ENERGY_REFERENCE_NOTE,
        }
    }

    /// Case identifier.
    pub const fn id(&self) -> ReferenceCaseId {
        self.id
    }

    /// ASCII formula-like identifier.
    pub const fn formula(&self) -> &'static str {
        self.formula
    }

    /// Human-facing case name.
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// Physical phase. Every case in this module is gas phase.
    pub const fn phase(&self) -> ReferencePhase {
        self.phase
    }

    /// Neutral charge/spin input metadata.
    pub const fn electronic_state(&self) -> ElectronicState {
        self.electronic_state
    }

    /// Atoms in deterministic backend-input order.
    pub fn atoms(&self) -> &[ReferenceAtom] {
        &self.atoms
    }

    /// Number of atoms in the case.
    pub fn atom_count(&self) -> usize {
        self.atoms.len()
    }

    /// Cartesian coordinates in angstroms in atom order.
    pub fn coordinates_angstrom(&self) -> Vec<[f64; 3]> {
        self.atoms
            .iter()
            .map(ReferenceAtom::position_angstrom)
            .collect()
    }

    /// Geometry type and citations.
    pub const fn geometry_provenance(&self) -> &GeometryProvenance {
        &self.geometry_provenance
    }

    /// Symmetry-equivalent geometric observables subject to screening.
    pub fn screened_observable_groups(&self) -> &[ScreenedObservableGroup] {
        &self.screened_observable_groups
    }

    /// Energy-reference limitation for this case.
    pub const fn energy_reference_note(&self) -> &'static str {
        self.energy_reference_note
    }

    /// Validates finite atom coordinates and every configured observable group.
    pub fn validate_geometry(&self) -> Result<(), GeometryError> {
        let points = self.coordinates_angstrom();
        for (atom_index, point) in points.iter().enumerate() {
            for (component, value) in point.iter().copied().enumerate() {
                if !value.is_finite() {
                    return Err(GeometryError::NonFiniteCoordinate {
                        atom_index,
                        component,
                    });
                }
            }
        }
        for group in self.screened_observable_groups() {
            extract_observable_group(&points, group)?;
        }
        Ok(())
    }
}

static REFERENCE_CASES: OnceLock<[ReferenceCase; 9]> = OnceLock::new();

/// Returns all required reference cases in deterministic order.
pub fn reference_cases() -> &'static [ReferenceCase] {
    REFERENCE_CASES
        .get_or_init(build_reference_cases)
        .as_slice()
}

/// Returns one required reference case by identifier.
pub fn reference_case(id: ReferenceCaseId) -> &'static ReferenceCase {
    reference_cases()
        .iter()
        .find(|case| case.id() == id)
        .expect("ReferenceCaseId::ALL and constructed cases are inconsistent")
}

/// Mathematical tetrahedral angle `acos(-1/3)` in degrees.
///
/// This is not an independent experimental measurement. It is the exact angle
/// implied by ideal tetrahedral symmetry and is therefore labeled as
/// construction/symmetry-derived in the methane case.
pub fn tetrahedral_angle_degrees() -> f64 {
    (-1.0_f64 / 3.0).acos().to_degrees()
}

const NEUTRAL_SINGLET: ElectronicState = ElectronicState::new(0, 1, 0, 0);

fn atoms_from_symbols_positions(
    symbols: &[&'static str],
    positions: &[[f64; 3]],
) -> Vec<ReferenceAtom> {
    assert_eq!(
        symbols.len(),
        positions.len(),
        "reference geometry symbol/position count mismatch"
    );
    symbols
        .iter()
        .zip(positions.iter())
        .map(|(&symbol, &position)| ReferenceAtom::new(symbol, position))
        .collect()
}

fn cccbdb_source(label: &'static str, url: &'static str) -> SourceCitation {
    SourceCitation::new(
        label,
        "NIST Computational Chemistry Comparison and Benchmark Database (CCCBDB), experimental geometry entry",
        None,
        Some(url),
    )
}

fn literature_source(
    citation: &'static str,
    doi: Option<&'static str>,
    url: Option<&'static str>,
) -> SourceCitation {
    SourceCitation::new("underlying reference", citation, doi, url)
}

fn build_reference_cases() -> [ReferenceCase; 9] {
    [
        build_h2(),
        build_h2o(),
        build_ch4(),
        build_nh3(),
        build_co2(),
        build_isolated_atom(ReferenceCaseId::H, 2),
        build_isolated_atom(ReferenceCaseId::C, 3),
        build_isolated_atom(ReferenceCaseId::N, 4),
        build_isolated_atom(ReferenceCaseId::O, 3),
    ]
}

fn build_h2() -> ReferenceCase {
    let half_length = H2_REFERENCE_HH_DISTANCE_ANGSTROM / 2.0;
    let positions = [[0.0, 0.0, -half_length], [0.0, 0.0, half_length]];
    let atoms = atoms_from_symbols_positions(&["H", "H"], &positions);
    let groups = vec![ScreenedObservableGroup::new(
        "H-H bond length",
        ObservableKind::BondLength,
        vec![GeometricObservable::distance(0, 1)],
        H2_REFERENCE_HH_DISTANCE_ANGSTROM,
        ReferenceValueStatus::DirectlyReportedReferenceValue,
    )];
    let provenance = GeometryProvenance::new(
        GeometryReferenceKind::EquilibriumRe,
        vec![
            cccbdb_source(
                "CCCBDB H2 experimental geometry entry",
                "https://cccbdb.nist.gov/expgeom2x.asp?casno=1333740",
            ),
            literature_source(
                "Huber, K. P.; Herzberg, G., Molecular Spectra and Molecular Structure. IV. Constants of Diatomic Molecules, Van Nostrand Reinhold Co., 1979.",
                Some("10.1007/978-1-4757-0961-2"),
                Some("https://doi.org/10.1007/978-1-4757-0961-2"),
            ),
        ],
        "CCCBDB labels the H-H internal-coordinate entry as re. The reference case uses the owner-approved tabulated value 0.741 Å exactly; no energy accuracy reference is implied.",
    );
    ReferenceCase::new(
        ReferenceCaseId::H2,
        NEUTRAL_SINGLET,
        atoms,
        provenance,
        groups,
    )
}

fn build_h2o() -> ReferenceCase {
    let half_angle = H2O_REFERENCE_HOH_ANGLE_DEGREES.to_radians() / 2.0;
    let in_plane = H2O_REFERENCE_OH_DISTANCE_ANGSTROM * half_angle.sin();
    let axial = H2O_REFERENCE_OH_DISTANCE_ANGSTROM * half_angle.cos();
    let positions = [
        [0.0, 0.0, 0.0],
        [0.0, in_plane, axial],
        [0.0, -in_plane, axial],
    ];
    let atoms = atoms_from_symbols_positions(&["O", "H", "H"], &positions);
    let groups = vec![
        ScreenedObservableGroup::new(
            "equivalent O-H bond lengths",
            ObservableKind::BondLength,
            vec![
                GeometricObservable::distance(0, 1),
                GeometricObservable::distance(0, 2),
            ],
            H2O_REFERENCE_OH_DISTANCE_ANGSTROM,
            ReferenceValueStatus::DirectlyReportedReferenceValue,
        ),
        ScreenedObservableGroup::new(
            "H-O-H bond angle",
            ObservableKind::BondAngle,
            vec![GeometricObservable::angle(1, 0, 2)],
            H2O_REFERENCE_HOH_ANGLE_DEGREES,
            ReferenceValueStatus::DirectlyReportedReferenceValue,
        ),
    ];
    let provenance = GeometryProvenance::new(
        GeometryReferenceKind::EquilibriumRe,
        vec![
            cccbdb_source(
                "CCCBDB H2O experimental geometry entry",
                "https://cccbdb.nist.gov/expgeom2x.asp?casno=7732185",
            ),
            literature_source(
                "Hoy, A. R.; Bunker, P. R., \"A precise solution of the rotation bending Schrödinger equation for a triatomic molecule with application to the water molecule\", Journal of Molecular Spectroscopy 74, 1-8 (1979).",
                Some("10.1016/0022-2852(79)90019-5"),
                Some("https://doi.org/10.1016/0022-2852(79)90019-5"),
            ),
        ],
        "CCCBDB labels the O-H entry re and the H-O-H angle entry equilibrium; both are treated as equilibrium-geometry observables. No energy accuracy reference is implied.",
    );
    ReferenceCase::new(
        ReferenceCaseId::H2O,
        NEUTRAL_SINGLET,
        atoms,
        provenance,
        groups,
    )
}

fn build_ch4() -> ReferenceCase {
    let component = CH4_REFERENCE_CH_DISTANCE_ANGSTROM / 3.0_f64.sqrt();
    let positions = [
        [0.0, 0.0, 0.0],
        [component, component, component],
        [component, -component, -component],
        [-component, component, -component],
        [-component, -component, component],
    ];
    let atoms = atoms_from_symbols_positions(&["C", "H", "H", "H", "H"], &positions);

    let mut hch_angles = Vec::new();
    for first in 1usize..5 {
        for third in (first + 1)..5 {
            hch_angles.push(GeometricObservable::angle(first, 0, third));
        }
    }

    let groups = vec![
        ScreenedObservableGroup::new(
            "equivalent C-H bond lengths",
            ObservableKind::BondLength,
            vec![
                GeometricObservable::distance(0, 1),
                GeometricObservable::distance(0, 2),
                GeometricObservable::distance(0, 3),
                GeometricObservable::distance(0, 4),
            ],
            CH4_REFERENCE_CH_DISTANCE_ANGSTROM,
            ReferenceValueStatus::DirectlyReportedReferenceValue,
        ),
        ScreenedObservableGroup::new(
            "symmetry-equivalent H-C-H tetrahedral angles",
            ObservableKind::BondAngle,
            hch_angles,
            tetrahedral_angle_degrees(),
            ReferenceValueStatus::ConstructionOrSymmetryDerived,
        ),
    ];
    let provenance = GeometryProvenance::new(
        GeometryReferenceKind::EquilibriumRe,
        vec![
            cccbdb_source(
                "CCCBDB CH4 experimental geometry entry",
                "https://cccbdb.nist.gov/expgeom2x.asp?casno=74828",
            ),
            literature_source(
                "Hirota, E., \"Anharmonic potential function and equilibrium structure of methane\", Journal of Molecular Spectroscopy 77, 213-221 (1979).",
                Some("10.1016/0022-2852(79)90103-6"),
                Some("https://doi.org/10.1016/0022-2852(79)90103-6"),
            ),
        ],
        "The C-H length is labeled re by CCCBDB/Hirota. The H-C-H angle used here is the exact mathematical consequence of ideal tetrahedral construction, not an independently cited experimental angle.",
    );
    ReferenceCase::new(
        ReferenceCaseId::CH4,
        NEUTRAL_SINGLET,
        atoms,
        provenance,
        groups,
    )
}

fn build_nh3() -> ReferenceCase {
    let angle_radians = NH3_REFERENCE_HNH_ANGLE_DEGREES.to_radians();
    let cosine = angle_radians.cos();
    let axial = NH3_REFERENCE_NH_DISTANCE_ANGSTROM * ((1.0 + 2.0 * cosine) / 3.0).sqrt();
    let radial = NH3_REFERENCE_NH_DISTANCE_ANGSTROM * ((2.0 * (1.0 - cosine)) / 3.0).sqrt();
    let sqrt_three_half = 3.0_f64.sqrt() / 2.0;
    let positions = [
        [0.0, 0.0, 0.0],
        [0.0, radial, -axial],
        [sqrt_three_half * radial, -0.5 * radial, -axial],
        [-sqrt_three_half * radial, -0.5 * radial, -axial],
    ];
    let atoms = atoms_from_symbols_positions(&["N", "H", "H", "H"], &positions);

    let groups = vec![
        ScreenedObservableGroup::new(
            "equivalent N-H bond lengths",
            ObservableKind::BondLength,
            vec![
                GeometricObservable::distance(0, 1),
                GeometricObservable::distance(0, 2),
                GeometricObservable::distance(0, 3),
            ],
            NH3_REFERENCE_NH_DISTANCE_ANGSTROM,
            ReferenceValueStatus::DirectlyReportedReferenceValue,
        ),
        ScreenedObservableGroup::new(
            "symmetry-equivalent H-N-H angles",
            ObservableKind::BondAngle,
            vec![
                GeometricObservable::angle(1, 0, 2),
                GeometricObservable::angle(1, 0, 3),
                GeometricObservable::angle(2, 0, 3),
            ],
            NH3_REFERENCE_HNH_ANGLE_DEGREES,
            ReferenceValueStatus::DirectlyReportedReferenceValue,
        ),
    ];
    let provenance = GeometryProvenance::new(
        GeometryReferenceKind::LegacySpectroscopicTypeUnclear,
        vec![
            cccbdb_source(
                "CCCBDB NH3 experimental geometry entry",
                "https://cccbdb.nist.gov/expgeom2x.asp?casno=7664417",
            ),
            literature_source(
                "Herzberg, G., Electronic Spectra and Electronic Structure of Polyatomic Molecules, Van Nostrand, New York, 1966.",
                None,
                None,
            ),
        ],
        "CCCBDB lists these NH3 values from Herzberg (1966) without an re/r0/rg type comment. They are therefore treated as legacy spectroscopic reference values of unclear type, not as a confirmed equilibrium re structure. The owner-approved working length is 1.0124 Å, matching the CCCBDB Cartesian distance display even though the internal-coordinate table is rounded to 1.012 Å.",
    );
    ReferenceCase::new(
        ReferenceCaseId::NH3,
        NEUTRAL_SINGLET,
        atoms,
        provenance,
        groups,
    )
}

fn build_co2() -> ReferenceCase {
    let positions = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, CO2_REFERENCE_CO_DISTANCE_ANGSTROM],
        [0.0, 0.0, -CO2_REFERENCE_CO_DISTANCE_ANGSTROM],
    ];
    let atoms = atoms_from_symbols_positions(&["C", "O", "O"], &positions);
    let groups = vec![
        ScreenedObservableGroup::new(
            "equivalent C-O bond lengths",
            ObservableKind::BondLength,
            vec![
                GeometricObservable::distance(0, 1),
                GeometricObservable::distance(0, 2),
            ],
            CO2_REFERENCE_CO_DISTANCE_ANGSTROM,
            ReferenceValueStatus::DirectlyReportedReferenceValue,
        ),
        ScreenedObservableGroup::new(
            "linear O-C-O angle",
            ObservableKind::BondAngle,
            vec![GeometricObservable::angle(1, 0, 2)],
            180.0,
            ReferenceValueStatus::ConstructionOrSymmetryDerived,
        ),
    ];
    let provenance = GeometryProvenance::new(
        GeometryReferenceKind::EquilibriumRe,
        vec![literature_source(
            "Herzberg, G.; Herzberg, L., \"Rotation-vibration spectra of diatomic and simple polyatomic molecules with long absorbing paths. XI. The spectrum of carbon dioxide (CO2) below 125 μ\", Journal of the Optical Society of America 43, 1037 (1953).",
            Some("10.1364/JOSA.43.001037"),
            Some("https://doi.org/10.1364/JOSA.43.001037"),
        )],
        "Herzberg and Herzberg report re = 1.16005 × 10^-8 cm for CO2, numerically 1.16005 Å. The linear O-C-O construction imposes a 180° angle; no energy accuracy reference is implied.",
    );
    ReferenceCase::new(
        ReferenceCaseId::CO2,
        NEUTRAL_SINGLET,
        atoms,
        provenance,
        groups,
    )
}

fn build_isolated_atom(id: ReferenceCaseId, multiplicity: u32) -> ReferenceCase {
    let unpaired = multiplicity - 1;
    let electronic_state = ElectronicState::new(0, multiplicity, unpaired, unpaired);
    let atoms = vec![ReferenceAtom::new(id.formula(), [0.0, 0.0, 0.0])];
    let provenance = GeometryProvenance::new(
        GeometryReferenceKind::IsolatedAtomPoint,
        Vec::new(),
        "Isolated-atom reference cases have no internal bond length or angle reference; the single nucleus is placed at the origin by explicit convention. This is a calculation input convention, not experimental geometry provenance.",
    );
    ReferenceCase::new(id, electronic_state, atoms, provenance, Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual {actual:?} differed from expected {expected:?} by more than {tolerance:?}"
        );
    }

    fn coordinates(id: ReferenceCaseId) -> Vec<[f64; 3]> {
        reference_case(id).coordinates_angstrom()
    }

    #[test]
    fn contains_exact_minimum_cases_and_atom_counts() {
        let cases = reference_cases();
        assert_eq!(cases.len(), 9);
        assert_eq!(ReferenceCaseId::ALL.len(), 9);

        for id in ReferenceCaseId::ALL {
            assert_eq!(reference_case(id).id(), id);
        }

        let expected: &[(ReferenceCaseId, usize, &[&str])] = &[
            (ReferenceCaseId::H2, 2, &["H", "H"]),
            (ReferenceCaseId::H2O, 3, &["O", "H", "H"]),
            (ReferenceCaseId::CH4, 5, &["C", "H", "H", "H", "H"]),
            (ReferenceCaseId::NH3, 4, &["N", "H", "H", "H"]),
            (ReferenceCaseId::CO2, 3, &["C", "O", "O"]),
            (ReferenceCaseId::H, 1, &["H"]),
            (ReferenceCaseId::C, 1, &["C"]),
            (ReferenceCaseId::N, 1, &["N"]),
            (ReferenceCaseId::O, 1, &["O"]),
        ];

        let mut total_atoms = 0;
        for &(id, atom_count, symbols) in expected {
            let case = reference_case(id);
            assert_eq!(case.atom_count(), atom_count, "wrong atom count for {id:?}");
            let actual_symbols: Vec<&str> = case
                .atoms()
                .iter()
                .map(ReferenceAtom::element_symbol)
                .collect();
            assert_eq!(actual_symbols, symbols.to_vec(), "wrong symbols for {id:?}");
            total_atoms += atom_count;
        }
        assert_eq!(total_atoms, 21);
    }

    #[test]
    fn all_cases_are_neutral_gas_phase_with_expected_spin_mapping() {
        let expected_multiplicities = [
            (ReferenceCaseId::H2, 1),
            (ReferenceCaseId::H2O, 1),
            (ReferenceCaseId::CH4, 1),
            (ReferenceCaseId::NH3, 1),
            (ReferenceCaseId::CO2, 1),
            (ReferenceCaseId::H, 2),
            (ReferenceCaseId::C, 3),
            (ReferenceCaseId::N, 4),
            (ReferenceCaseId::O, 3),
        ];

        for (id, multiplicity) in expected_multiplicities {
            let case = reference_case(id);
            assert_eq!(case.phase(), ReferencePhase::GasPhase);
            assert_eq!(case.phase().as_str(), "gas phase");

            let state = case.electronic_state();
            assert_eq!(state.charge(), 0, "charge mismatch for {id:?}");
            assert_eq!(
                state.multiplicity(),
                multiplicity,
                "multiplicity mismatch for {id:?}"
            );
            assert_eq!(state.pyscf_spin_unpaired(), multiplicity - 1);
            assert_eq!(state.xtb_uhf(), multiplicity - 1);
            assert!(state.has_consistent_backend_spin_counts());
        }
    }

    #[test]
    fn coordinates_reproduce_reference_internals_tightly() {
        let h2 = coordinates(ReferenceCaseId::H2);
        assert_close(
            distance_angstrom(&h2, 0, 1).unwrap(),
            H2_REFERENCE_HH_DISTANCE_ANGSTROM,
            1.0e-12,
        );

        let h2o = coordinates(ReferenceCaseId::H2O);
        assert_close(
            distance_angstrom(&h2o, 0, 1).unwrap(),
            H2O_REFERENCE_OH_DISTANCE_ANGSTROM,
            1.0e-12,
        );
        assert_close(
            distance_angstrom(&h2o, 0, 2).unwrap(),
            H2O_REFERENCE_OH_DISTANCE_ANGSTROM,
            1.0e-12,
        );
        assert_close(
            angle_degrees(&h2o, 1, 0, 2).unwrap(),
            H2O_REFERENCE_HOH_ANGLE_DEGREES,
            1.0e-10,
        );

        let ch4 = coordinates(ReferenceCaseId::CH4);
        for hydrogen in 1..5 {
            assert_close(
                distance_angstrom(&ch4, 0, hydrogen).unwrap(),
                CH4_REFERENCE_CH_DISTANCE_ANGSTROM,
                1.0e-12,
            );
        }
        for first in 1usize..5 {
            for third in (first + 1)..5 {
                assert_close(
                    angle_degrees(&ch4, first, 0, third).unwrap(),
                    tetrahedral_angle_degrees(),
                    1.0e-10,
                );
            }
        }

        let nh3 = coordinates(ReferenceCaseId::NH3);
        for hydrogen in 1..4 {
            assert_close(
                distance_angstrom(&nh3, 0, hydrogen).unwrap(),
                NH3_REFERENCE_NH_DISTANCE_ANGSTROM,
                1.0e-12,
            );
        }
        for (first, third) in [(1, 2), (1, 3), (2, 3)] {
            assert_close(
                angle_degrees(&nh3, first, 0, third).unwrap(),
                NH3_REFERENCE_HNH_ANGLE_DEGREES,
                1.0e-10,
            );
        }

        let co2 = coordinates(ReferenceCaseId::CO2);
        assert_close(
            distance_angstrom(&co2, 0, 1).unwrap(),
            CO2_REFERENCE_CO_DISTANCE_ANGSTROM,
            1.0e-12,
        );
        assert_close(
            distance_angstrom(&co2, 0, 2).unwrap(),
            CO2_REFERENCE_CO_DISTANCE_ANGSTROM,
            1.0e-12,
        );
        assert_close(angle_degrees(&co2, 1, 0, 2).unwrap(), 180.0, 1.0e-10);
    }

    #[test]
    fn isolated_atoms_are_single_points_at_origin() {
        for id in [
            ReferenceCaseId::H,
            ReferenceCaseId::C,
            ReferenceCaseId::N,
            ReferenceCaseId::O,
        ] {
            let case = reference_case(id);
            assert_eq!(case.atom_count(), 1);
            assert_eq!(case.atoms()[0].position_angstrom(), [0.0, 0.0, 0.0]);
            assert!(case.screened_observable_groups().is_empty());
        }
    }

    #[test]
    fn all_configured_geometry_validates_and_equivalence_groups_extract() {
        for case in reference_cases() {
            case.validate_geometry().unwrap();
            let points = case.coordinates_angstrom();
            for group in case.screened_observable_groups() {
                let values = extract_observable_group(&points, group).unwrap();
                assert_eq!(values.len(), group.members().len());
                assert!(
                    max_pairwise_spread(&values).unwrap() <= 1.0e-10,
                    "unexpected spread in {} for {:?}",
                    group.label(),
                    case.id()
                );
                assert!(
                    max_abs_deviation(&values, group.reference_value()).unwrap() <= 1.0e-10,
                    "unexpected deviation in {} for {:?}",
                    group.label(),
                    case.id()
                );
            }
        }
    }

    #[test]
    fn provenance_is_explicit_and_sources_are_present_for_molecules() {
        let expected_kinds = [
            (ReferenceCaseId::H2, GeometryReferenceKind::EquilibriumRe),
            (ReferenceCaseId::H2O, GeometryReferenceKind::EquilibriumRe),
            (ReferenceCaseId::CH4, GeometryReferenceKind::EquilibriumRe),
            (
                ReferenceCaseId::NH3,
                GeometryReferenceKind::LegacySpectroscopicTypeUnclear,
            ),
            (ReferenceCaseId::CO2, GeometryReferenceKind::EquilibriumRe),
        ];

        for (id, kind) in expected_kinds {
            let provenance = reference_case(id).geometry_provenance();
            assert_eq!(provenance.kind(), kind);
            assert!(!provenance.note().is_empty());
            assert!(
                !provenance.sources().is_empty(),
                "missing sources for {id:?}"
            );
            assert!(
                provenance
                    .sources()
                    .iter()
                    .all(|source| !source.citation().is_empty()),
                "empty citation for {id:?}"
            );
            assert!(
                provenance
                    .sources()
                    .iter()
                    .any(|source| source.url().is_some()),
                "missing URL for {id:?}"
            );
        }

        for id in [
            ReferenceCaseId::H2,
            ReferenceCaseId::H2O,
            ReferenceCaseId::CH4,
            ReferenceCaseId::CO2,
        ] {
            assert!(
                reference_case(id)
                    .geometry_provenance()
                    .sources()
                    .iter()
                    .any(|source| source.doi().is_some()),
                "missing DOI for {id:?}"
            );
        }

        let nh3_note = reference_case(ReferenceCaseId::NH3)
            .geometry_provenance()
            .note();
        assert!(nh3_note.contains("unclear type"));
        assert!(nh3_note.contains("not as a confirmed equilibrium re"));

        for id in [
            ReferenceCaseId::H,
            ReferenceCaseId::C,
            ReferenceCaseId::N,
            ReferenceCaseId::O,
        ] {
            let provenance = reference_case(id).geometry_provenance();
            assert_eq!(provenance.kind(), GeometryReferenceKind::IsolatedAtomPoint);
            assert!(provenance.sources().is_empty());
            assert!(
                provenance
                    .note()
                    .contains("no internal bond length or angle")
            );
        }
    }

    #[test]
    fn energy_reference_policy_is_same_code_regression_only() {
        assert!(ENERGY_REFERENCE_NOTE.contains("same-code"));
        assert!(ENERGY_REFERENCE_NOTE.contains("separately defined"));
        for case in reference_cases() {
            assert_eq!(case.energy_reference_note(), ENERGY_REFERENCE_NOTE);
        }
    }

    #[test]
    fn screening_constants_are_exact_and_marked_as_screening_only() {
        assert_eq!(SCREENING_BOND_LENGTH_LIMIT_ANGSTROM, 0.03);
        assert_eq!(SCREENING_ANGLE_LIMIT_DEGREES, 3.0);
        assert_eq!(SCREENING_GRADIENT_LIMIT_HARTREE_PER_BOHR, 1.0e-4);

        let criteria = PROVISIONAL_SCREENING_CRITERIA;
        assert_eq!(criteria.bond_length_limit_angstrom(), 0.03);
        assert_eq!(criteria.angle_limit_degrees(), 3.0);
        assert_eq!(criteria.gradient_limit_hartree_per_bohr(), 1.0e-4);
        assert_eq!(criteria.label(), "provisional screening criteria");
        assert!(criteria.caveat().contains("not proof of general accuracy"));
        assert!(
            criteria
                .geometry_application()
                .contains("equivalence group")
        );
    }

    #[test]
    fn screened_groups_match_expected_equivalence_structure() {
        let expected = [
            (ReferenceCaseId::H2, &[1usize][..]),
            (ReferenceCaseId::H2O, &[2, 1][..]),
            (ReferenceCaseId::CH4, &[4, 6][..]),
            (ReferenceCaseId::NH3, &[3, 3][..]),
            (ReferenceCaseId::CO2, &[2, 1][..]),
        ];
        for (id, member_counts) in expected {
            let groups = reference_case(id).screened_observable_groups();
            let actual_counts: Vec<usize> =
                groups.iter().map(|group| group.members().len()).collect();
            assert_eq!(actual_counts, member_counts, "wrong groups for {id:?}");
            for group in groups {
                assert_eq!(group.screening_limit(), group.kind().screening_limit());
                match group.kind() {
                    ObservableKind::BondLength => {
                        assert_eq!(group.screening_limit(), 0.03);
                        assert_eq!(group.kind().unit(), "angstrom");
                    }
                    ObservableKind::BondAngle => {
                        assert_eq!(group.screening_limit(), 3.0);
                        assert_eq!(group.kind().unit(), "degree");
                    }
                }
            }
        }
    }

    #[test]
    fn finite_difference_protocol_constants_are_exact() {
        assert_eq!(FINITE_DIFFERENCE_DISPLACEMENT_BOHR, 0.001);
        assert_eq!(FINITE_DIFFERENCE_SCF_CONV_TOL_UPPER_BOUND, 1.0e-9);
        assert_eq!(PYSCF_FD_DFT_GRID_LEVEL_MINIMUM, 5);

        let protocol = PYSCF_FINITE_DIFFERENCE_PROTOCOL;
        assert_eq!(protocol.scheme(), FiniteDifferenceScheme::Central);
        assert_eq!(protocol.scheme().as_str(), "central");
        assert_eq!(protocol.displacement_bohr(), 0.001);
        assert_eq!(protocol.scf_conv_tol_upper_bound(), 1.0e-9);
        assert_eq!(protocol.dft_grid_level_minimum(), 5);
        assert_eq!(
            protocol.dft_grid_pruning_policy(),
            PyscfDftGridPruningPolicy::NoPruning
        );
        assert!(
            protocol
                .note()
                .contains("backend execution is not implemented")
        );
    }

    #[test]
    fn geometry_helpers_reject_degenerate_and_nonfinite_inputs() {
        let points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        assert!(matches!(
            distance_angstrom(&points, 0, 0),
            Err(GeometryError::DegenerateDistance { .. })
        ));
        assert!(matches!(
            distance_angstrom(&points, 0, 2),
            Err(GeometryError::AtomIndexOutOfRange {
                atom_index: 2,
                atom_count: 2
            })
        ));

        let zero_distance = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        assert!(matches!(
            distance_angstrom(&zero_distance, 0, 1),
            Err(GeometryError::DegenerateDistance { .. })
        ));

        let nonfinite = [[0.0, 0.0, 0.0], [f64::NAN, 0.0, 0.0]];
        assert!(matches!(
            distance_angstrom(&nonfinite, 0, 1),
            Err(GeometryError::NonFiniteCoordinate {
                atom_index: 1,
                component: 0
            })
        ));

        assert!(matches!(
            angle_degrees(&points, 0, 0, 1),
            Err(GeometryError::DegenerateAngle { .. })
        ));
        let zero_arm = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        assert!(matches!(
            angle_degrees(&zero_arm, 0, 2, 1),
            Err(GeometryError::DegenerateAngle { .. })
        ));
    }

    #[test]
    fn group_extraction_rejects_empty_and_mismatched_groups() {
        let points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let empty = ScreenedObservableGroup::new(
            "empty",
            ObservableKind::BondLength,
            Vec::new(),
            1.0,
            ReferenceValueStatus::DirectlyReportedReferenceValue,
        );
        assert!(matches!(
            extract_observable_group(&points, &empty),
            Err(GeometryError::EmptyObservableSet)
        ));

        let mismatched = ScreenedObservableGroup::new(
            "mismatched",
            ObservableKind::BondLength,
            vec![GeometricObservable::angle(1, 0, 2)],
            90.0,
            ReferenceValueStatus::DirectlyReportedReferenceValue,
        );
        assert!(matches!(
            extract_observable_group(&points, &mismatched),
            Err(GeometryError::ObservableKindMismatch {
                expected: ObservableKind::BondLength,
                actual: ObservableKind::BondAngle
            })
        ));
    }

    #[test]
    fn reduction_helpers_validate_empty_and_nonfinite_inputs() {
        assert!(matches!(
            max_abs_deviation(&[], 0.0),
            Err(GeometryError::EmptyObservableSet)
        ));
        assert!(matches!(
            max_pairwise_spread(&[]),
            Err(GeometryError::EmptyObservableSet)
        ));
        assert!(matches!(
            max_abs_deviation(&[f64::NAN], 0.0),
            Err(GeometryError::NonFiniteResult)
        ));
        assert!(matches!(
            max_pairwise_spread(&[0.0, f64::INFINITY]),
            Err(GeometryError::NonFiniteResult)
        ));

        let values = [1.0, 1.01, 0.99];
        assert_close(max_abs_deviation(&values, 1.0).unwrap(), 0.01, 1.0e-15);
        assert_close(max_pairwise_spread(&values).unwrap(), 0.02, 1.0e-15);
    }

    #[test]
    fn reference_element_atomic_number_uses_only_standard_elemental_identities() {
        assert_eq!(reference_element_atomic_number("H"), Some(1));
        assert_eq!(reference_element_atomic_number("C"), Some(6));
        assert_eq!(reference_element_atomic_number("N"), Some(7));
        assert_eq!(reference_element_atomic_number("O"), Some(8));
        // The mapping is deliberately limited to the elements of the nine
        // reference cases; real elements outside that set are not silently
        // assigned a number, and exact case-sensitive spelling is required.
        assert_eq!(reference_element_atomic_number("Fe"), None);
        assert_eq!(reference_element_atomic_number("h"), None);
        assert_eq!(reference_element_atomic_number(""), None);
    }

    #[test]
    fn every_reference_case_atom_has_a_mapped_atomic_number_consistent_with_its_symbol() {
        let expected: &[(ReferenceCaseId, &[u16])] = &[
            (ReferenceCaseId::H2, &[1, 1]),
            (ReferenceCaseId::H2O, &[8, 1, 1]),
            (ReferenceCaseId::CH4, &[6, 1, 1, 1, 1]),
            (ReferenceCaseId::NH3, &[7, 1, 1, 1]),
            (ReferenceCaseId::CO2, &[6, 8, 8]),
            (ReferenceCaseId::H, &[1]),
            (ReferenceCaseId::C, &[6]),
            (ReferenceCaseId::N, &[7]),
            (ReferenceCaseId::O, &[8]),
        ];
        for &(id, expected_atomic_numbers) in expected {
            let case = reference_case(id);
            let actual: Vec<Option<u16>> = case
                .atoms()
                .iter()
                .map(ReferenceAtom::atomic_number)
                .collect();
            let expected: Vec<Option<u16>> =
                expected_atomic_numbers.iter().copied().map(Some).collect();
            assert_eq!(actual, expected, "wrong atomic numbers for {id:?}");
        }
    }

    #[test]
    fn reference_atom_atomic_number_is_derived_from_the_symbol_not_stored() {
        let atom = ReferenceAtom::new("N", [0.0, 0.0, 0.0]);
        assert_eq!(atom.element_symbol(), "N");
        assert_eq!(atom.atomic_number(), Some(7));
        // A symbol outside the reference-case element set yields no atomic
        // number even though the atom entry itself is structurally valid.
        let unmapped = ReferenceAtom::new("Fe", [0.0, 0.0, 0.0]);
        assert_eq!(unmapped.atomic_number(), None);
    }

    #[test]
    #[should_panic(
        expected = "outside the deliberately limited reference-case atomic-number mapping"
    )]
    fn reference_case_construction_rejects_unmapped_element_symbols() {
        // `ReferenceCase::new` is private, so every case that can exist is
        // built through this invariant-checked path. Constructing one with an
        // unmapped element must fail rather than silently weaken later
        // nuclear-identity comparisons.
        let atoms = vec![ReferenceAtom::new("Fe", [0.0, 0.0, 0.0])];
        let provenance = GeometryProvenance::new(
            GeometryReferenceKind::IsolatedAtomPoint,
            Vec::new(),
            "synthetic test-only provenance note",
        );
        let _ = ReferenceCase::new(
            ReferenceCaseId::H,
            ElectronicState::new(0, 2, 1, 1),
            atoms,
            provenance,
            Vec::new(),
        );
    }

    #[test]
    fn reference_cases_are_returned_in_canonical_all_order() {
        // The validation harness executes cases in this slice's order, so the
        // order itself is part of the deterministic reporting contract.
        let cases = reference_cases();
        assert_eq!(cases.len(), ReferenceCaseId::ALL.len());
        for (case, id) in cases.iter().zip(ReferenceCaseId::ALL) {
            assert_eq!(
                case.id(),
                id,
                "reference_cases() order must follow ReferenceCaseId::ALL"
            );
        }
    }

    #[test]
    fn reference_case_formulas_are_unique_nonempty_ascii_identifiers() {
        // The `--case` command-line interface of the validation harness selects
        // cases by exact formula string, so formulas must be unique,
        // non-empty ASCII identifiers; duplicates would make selection ambiguous.
        let mut seen = std::collections::BTreeSet::new();
        for id in ReferenceCaseId::ALL {
            let formula = id.formula();
            assert!(!formula.is_empty());
            assert!(formula.is_ascii(), "formula {formula} must be ASCII");
            assert!(
                seen.insert(formula),
                "duplicate reference-case formula {formula}"
            );
        }
        assert_eq!(seen.len(), 9);
    }

    #[test]
    fn every_reference_case_position_component_is_finite() {
        for case in reference_cases() {
            for (atom_index, position) in case.coordinates_angstrom().iter().enumerate() {
                for component in position {
                    assert!(
                        component.is_finite(),
                        "case {} atom {atom_index} has a non-finite component",
                        case.formula()
                    );
                }
            }
        }
    }

    #[test]
    fn tetrahedral_angle_is_the_exact_symmetry_value() {
        // acos(-1/3) in degrees; not an independent measurement.
        assert_close(tetrahedral_angle_degrees(), 109.47122063449069, 1.0e-12);
    }

    #[test]
    fn collinear_zero_and_straight_angles_are_valid_nondegenerate() {
        // Both terminal atoms on the same side of the vertex give a valid 0°
        // angle; opposite sides give a valid 180° angle (the CO2 case relies on
        // the latter). Neither is degenerate.
        let same_side = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        assert_close(angle_degrees(&same_side, 0, 1, 2).unwrap(), 0.0, 1.0e-12);
        let opposite_sides = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
        assert_close(
            angle_degrees(&opposite_sides, 0, 1, 2).unwrap(),
            180.0,
            1.0e-12,
        );
    }

    #[test]
    #[should_panic(expected = "symbol/position count mismatch")]
    fn atoms_from_symbols_positions_rejects_length_mismatch() {
        // The constructor pairs symbols with positions index-by-index; a count
        // mismatch can never silently produce a valid reference geometry.
        let _ = atoms_from_symbols_positions(&["H", "H"], &[[0.0, 0.0, 0.0]]);
    }

    #[test]
    fn distance_is_translation_invariant_and_exact_for_axis_aligned_pairs() {
        let points = [[1.5, -2.0, 0.25], [1.5, -2.0, 0.25 + 2.5]];
        assert_close(distance_angstrom(&points, 0, 1).unwrap(), 2.5, 1.0e-12);
        // The same pair translated far from the origin gives the same distance.
        let translated = [
            [1.5 + 100.0, -2.0 - 50.0, 0.25 + 25.0],
            [1.5 + 100.0, -2.0 - 50.0, 0.25 + 2.5 + 25.0],
        ];
        assert_close(distance_angstrom(&translated, 0, 1).unwrap(), 2.5, 1.0e-12);
    }
}
