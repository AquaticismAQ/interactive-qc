//! Quantum-chemistry backend interfaces and versioned calculation inputs.
//!
//! The types in this module describe the exact immutable input and output
//! boundary for an electronic-structure backend. They deliberately do not
//! select a method at runtime, infer scientific support, or treat a successful
//! process exit as a validated chemistry result. Backend adapters must validate
//! dimensions, units, convergence and finite values before returning output.
//!
//! Positions crossing this boundary are in angstroms. Backend energies are in
//! hartree and backend gradients are in hartree/bohr. Conversion to the
//! force units used by the integrator happens explicitly in the simulation
//! integration layer.

pub mod connectivity;
pub mod element_support;
pub mod manage;
pub mod probe;
pub(crate) mod process;
pub mod pyscf;
pub mod reanalysis;
pub mod reference_cases;
pub mod single_point;
pub mod tblite;
pub mod validation;
pub mod verlet;
pub mod xtb;

pub use element_support::{ElementBackendVerdict, element_backend_verdict};
pub use probe::{
    BackendDiscoveryOptions, BackendProbeHandle, BackendProbeOutcome, discover_backend,
    discover_backend_with_options,
};
pub use reanalysis::{
    BackendReanalysisRuntime, ReanalysisFailure, ReanalysisJobError, ReanalysisJobId,
    ReanalysisJobMessage, ReanalysisPhase, ReanalysisSuccess, StartReanalysisJobError,
};

use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use crate::domain::{
    AtomId, CanonicalSolvent, ChemicalScene, ElementSymbolLookup, ImplicitSolvation,
    ImplicitSolvationModel, IsotopeMassLookup, Position, SolvationEnvironment, Velocity,
};
use crate::i18n::{tr, tr_args};
use crate::simulation::{CalculationToken, StepWork};

/// Version of the immutable backend calculation snapshot structure.
///
/// This is an in-process interface version, not a persistence-file schema.
/// It exists so worker requests and diagnostics can reject ambiguous payloads
/// rather than silently interpreting them under the wrong conventions. Version
/// 2 is the first schema carrying the exact authoritative solvation environment.
pub const CALCULATION_SNAPSHOT_VERSION: u32 = 2;

/// Owner-approved quantum backend family.
///
/// This enum is a restart-time preference and provenance identifier only;
/// constructing it does not imply that the corresponding backend is installed,
/// compiled into this application binary, or scientifically validated.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum BackendKind {
    /// PySCF, initially using the approved B3LYP/def2-SVP method.
    #[default]
    Pyscf,
    /// The native xtb executable, initially using GFN2-xTB.
    Xtb,
    /// The in-process tblite 0.8.x implementation of GFN2-xTB.
    ///
    /// The adapter is compiled unconditionally, but native-library availability,
    /// exact version compatibility, numerical behavior, and scientific validity
    /// are separate probe/runtime concerns.
    Tblite,
}

impl BackendKind {
    /// All backend choices in deterministic UI order.
    pub const ALL: [Self; 3] = [Self::Pyscf, Self::Xtb, Self::Tblite];

    /// Canonical lowercase machine identifier used in preferences and provenance.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pyscf => "pyscf",
            Self::Xtb => "xtb",
            Self::Tblite => "tblite",
        }
    }

    /// Human-facing display name.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Pyscf => "PySCF",
            Self::Xtb => "xTB",
            Self::Tblite => "tblite",
        }
    }

    /// Parses the canonical lowercase machine identifier. Unknown and mixed-case
    /// spellings are deliberately rejected rather than normalized silently.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "pyscf" => Some(Self::Pyscf),
            "xtb" => Some(Self::Xtb),
            "tblite" => Some(Self::Tblite),
            _ => None,
        }
    }
}

/// Method and installation provenance reported by a successfully probed backend.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BackendDescriptor {
    kind: BackendKind,
    backend_version: Option<String>,
    method_name: String,
    method_version: Option<String>,
    executable: Option<PathBuf>,
}

impl BackendDescriptor {
    /// Constructs descriptor metadata. Absence of a version is explicit; callers
    /// must not invent one.
    pub fn new(
        kind: BackendKind,
        backend_version: Option<String>,
        method_name: impl Into<String>,
        method_version: Option<String>,
        executable: Option<PathBuf>,
    ) -> Self {
        Self {
            kind,
            backend_version,
            method_name: method_name.into(),
            method_version,
            executable,
        }
    }

    /// Backend family.
    pub const fn kind(&self) -> BackendKind {
        self.kind
    }

    /// Exact backend version if the installation reported one.
    pub fn backend_version(&self) -> Option<&str> {
        self.backend_version.as_deref()
    }

    /// Method/basis or parameter-set identifier used for calculations.
    pub fn method_name(&self) -> &str {
        &self.method_name
    }

    /// Method implementation or parameter version, when separately applicable.
    pub fn method_version(&self) -> Option<&str> {
        self.method_version.as_deref()
    }

    /// Executable/interpreter used by the adapter, when applicable.
    pub fn executable(&self) -> Option<&PathBuf> {
        self.executable.as_ref()
    }
}

/// Geometry and nuclear identity for one atom in a backend single-point input.
///
/// The electronic-structure calculation itself does not use isotope mass or
/// velocity. Those authoritative values remain in the dynamics snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct BackendGeometryAtom {
    atom_id: AtomId,
    atomic_number: u16,
    element_symbol: String,
    position: Position,
}

impl BackendGeometryAtom {
    /// Constructs a geometry atom from already validated domain data.
    pub fn new(
        atom_id: AtomId,
        atomic_number: u16,
        element_symbol: impl Into<String>,
        position: Position,
    ) -> Self {
        Self {
            atom_id,
            atomic_number,
            element_symbol: element_symbol.into(),
            position,
        }
    }

    /// Stable atom ID used only for result ordering/mapping.
    pub const fn atom_id(&self) -> AtomId {
        self.atom_id
    }

    /// Atomic number Z.
    pub const fn atomic_number(&self) -> u16 {
        self.atomic_number
    }

    /// Sourced element symbol supplied to the backend input generator.
    pub fn element_symbol(&self) -> &str {
        &self.element_symbol
    }

    /// Position in angstroms.
    pub const fn position(&self) -> Position {
        self.position
    }

    /// Cartesian coordinates in angstroms as `[x, y, z]`.
    pub fn position_array_angstrom(&self) -> [f64; 3] {
        [
            self.position.x().value(),
            self.position.y().value(),
            self.position.z().value(),
        ]
    }
}

/// Returns the first pair of exactly coincident nuclei in input order.
///
/// Exact coordinate equality is a singular point-nucleus configuration. This
/// deliberately does not define or reject a nonzero "near-coincidence"
/// threshold: such a threshold would be an invented scientific/numerical rule.
/// Signed zero compares equal to zero, correctly identifying the same Cartesian
/// point; domain positions are already finite.
pub(crate) fn exact_coincident_atom_pair(
    atoms: &[BackendGeometryAtom],
) -> Option<(usize, usize, AtomId, AtomId)> {
    for first_index in 0..atoms.len() {
        for second_index in (first_index + 1)..atoms.len() {
            if atoms[first_index].position_array_angstrom()
                == atoms[second_index].position_array_angstrom()
            {
                return Some((
                    first_index,
                    second_index,
                    atoms[first_index].atom_id(),
                    atoms[second_index].atom_id(),
                ));
            }
        }
    }
    None
}

/// Rejects exactly coincident nuclei before any backend process is spawned.
pub(crate) fn validate_no_exactly_coincident_nuclei(
    atoms: &[BackendGeometryAtom],
) -> Result<(), BackendError> {
    if let Some((first_index, second_index, first_id, second_id)) =
        exact_coincident_atom_pair(atoms)
    {
        return Err(BackendError::UnsupportedScene(format!(
            "atoms {} (input index {}) and {} (input index {}) have exactly coincident nuclei; the point-nucleus Coulomb interaction is singular. Move one nucleus before retrying; no nonzero minimum-separation rule is imposed",
            first_id,
            first_index + 1,
            second_id,
            second_index + 1,
        )));
    }
    Ok(())
}

/// Canonical solvent identifiers parameterized for GBSA/GFN2 in both pinned
/// xTB-family implementations currently adapted here.
///
/// This list is empirical/source evidence for native xtb 6.8.0 and tblite
/// 0.8.x, not a claim about any other version or Hamiltonian. Keep it in
/// sync with the exhaustive match in [`canonical_solvent_is_gfn2_gbsa_parameterized`].
pub(crate) const GFN2_GBSA_SOLVENT_IDENTIFIERS: &str = "acetone, acetonitrile, benzene, ch2cl2, chcl3, cs2, dmf, dmso, ether, hexane, methanol, thf, toluene, water";

/// Whether the canonical solvent has ALPB/GFN2 parameterized support in the
/// pinned xTB-family backend evidence.
///
/// The match is intentionally exhaustive with no wildcard: adding a canonical
/// solvent must force a backend-support evidence review instead of silently
/// widening support. The current domain inventory is exactly the complete
/// 25-solvent xTB 6.8-family ALPB namespace.
pub(crate) const fn canonical_solvent_is_gfn2_alpb_parameterized(
    solvent: CanonicalSolvent,
) -> bool {
    match solvent {
        CanonicalSolvent::Acetone
        | CanonicalSolvent::Acetonitrile
        | CanonicalSolvent::Aniline
        | CanonicalSolvent::Benzaldehyde
        | CanonicalSolvent::Benzene
        | CanonicalSolvent::Dichloromethane
        | CanonicalSolvent::Chloroform
        | CanonicalSolvent::CarbonDisulfide
        | CanonicalSolvent::Dioxane
        | CanonicalSolvent::Dimethylformamide
        | CanonicalSolvent::Dimethylsulfoxide
        | CanonicalSolvent::Ethanol
        | CanonicalSolvent::DiethylEther
        | CanonicalSolvent::EthylAcetate
        | CanonicalSolvent::Furan
        | CanonicalSolvent::Hexadecane
        | CanonicalSolvent::Hexane
        | CanonicalSolvent::Methanol
        | CanonicalSolvent::Nitromethane
        | CanonicalSolvent::Octanol
        | CanonicalSolvent::WetOctanol
        | CanonicalSolvent::Phenol
        | CanonicalSolvent::Toluene
        | CanonicalSolvent::Tetrahydrofuran
        | CanonicalSolvent::Water => true,
    }
}

/// Whether the canonical solvent has GBSA/GFN2 parameterized support in the
/// pinned xTB-family backend evidence.
///
/// The true and false arms are intentionally exhaustive with no wildcard:
/// adding a canonical solvent must force a backend-support evidence review.
/// This list matches the native xtb 6.8.0 help/observed behavior and the
/// tblite 0.8.0 GFN2 parameter tables/probe artifacts.
pub(crate) const fn canonical_solvent_is_gfn2_gbsa_parameterized(
    solvent: CanonicalSolvent,
) -> bool {
    match solvent {
        CanonicalSolvent::Acetone
        | CanonicalSolvent::Acetonitrile
        | CanonicalSolvent::Benzene
        | CanonicalSolvent::Dichloromethane
        | CanonicalSolvent::Chloroform
        | CanonicalSolvent::CarbonDisulfide
        | CanonicalSolvent::Dimethylformamide
        | CanonicalSolvent::Dimethylsulfoxide
        | CanonicalSolvent::DiethylEther
        | CanonicalSolvent::Hexane
        | CanonicalSolvent::Methanol
        | CanonicalSolvent::Tetrahydrofuran
        | CanonicalSolvent::Toluene
        | CanonicalSolvent::Water => true,
        CanonicalSolvent::Aniline
        | CanonicalSolvent::Benzaldehyde
        | CanonicalSolvent::Dioxane
        | CanonicalSolvent::Ethanol
        | CanonicalSolvent::EthylAcetate
        | CanonicalSolvent::Furan
        | CanonicalSolvent::Hexadecane
        | CanonicalSolvent::Nitromethane
        | CanonicalSolvent::Octanol
        | CanonicalSolvent::WetOctanol
        | CanonicalSolvent::Phenol => false,
    }
}

/// Validates and extracts implicit-solvation input for an xTB-family GFN2
/// backend whose support matrix is the pinned matrix documented above.
///
/// Gas phase is represented as `None` for convenient adapter input construction.
/// Implicit input is returned unchanged after support validation. Unsupported
/// model/solvent combinations are deterministic input errors; adapters must
/// never replace them with gas phase, another solvent, another model, or a
/// dielectric-only approximation.
pub(crate) fn validated_xtb_family_gfn2_solvation(
    environment: SolvationEnvironment,
    backend_implementation: &str,
) -> Result<Option<ImplicitSolvation>, BackendError> {
    let Some(solvation) = environment.implicit_solvation() else {
        return Ok(None);
    };

    let solvent = solvation.solvent();
    let supported = match solvation.model() {
        ImplicitSolvationModel::Alpb => canonical_solvent_is_gfn2_alpb_parameterized(solvent),
        ImplicitSolvationModel::Gbsa => canonical_solvent_is_gfn2_gbsa_parameterized(solvent),
    };
    if !supported {
        return Err(BackendError::UnsupportedScene(format!(
            "{backend_implementation} GFN2-xTB does not support {} with canonical solvent `{}`; pinned GFN2 parameterized support covers ALPB for all 25 canonical solvents and GBSA only for {GFN2_GBSA_SOLVENT_IDENTIFIERS}. No gas-phase, substitute-solvent, model-conversion, or dielectric-only fallback was used",
            solvation.model().identifier(),
            solvent.identifier()
        )));
    }
    Ok(Some(solvation))
}

/// Dynamics input for one atom in an immutable calculation snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct BackendDynamicsAtom {
    geometry: BackendGeometryAtom,
    neutron_count: u16,
    velocity: Velocity,
    mass_u: f64,
}

impl BackendDynamicsAtom {
    /// Constructs a dynamics atom. `mass_u` must be a finite positive sourced
    /// isotope mass; snapshot construction validates it before use.
    pub fn new(
        geometry: BackendGeometryAtom,
        neutron_count: u16,
        velocity: Velocity,
        mass_u: f64,
    ) -> Self {
        Self {
            geometry,
            neutron_count,
            velocity,
            mass_u,
        }
    }

    /// Geometry/identity part used by electronic-structure input.
    pub const fn geometry(&self) -> &BackendGeometryAtom {
        &self.geometry
    }

    /// Stable atom ID.
    pub const fn atom_id(&self) -> AtomId {
        self.geometry.atom_id()
    }

    /// Atomic number Z.
    pub const fn atomic_number(&self) -> u16 {
        self.geometry.atomic_number()
    }

    /// Neutron count N of the authoritative isotope.
    pub const fn neutron_count(&self) -> u16 {
        self.neutron_count
    }

    /// Position in angstroms.
    pub const fn position(&self) -> Position {
        self.geometry.position()
    }

    /// Velocity in Å/fs.
    pub const fn velocity(&self) -> Velocity {
        self.velocity
    }

    /// Sourced neutral-isotope mass in unified atomic mass units.
    pub const fn mass_u(&self) -> f64 {
        self.mass_u
    }
}

/// Errors while constructing the versioned immutable backend input.
#[derive(Clone, Debug, PartialEq)]
pub enum SnapshotError {
    /// The backend interface is only used for non-empty molecular systems;
    /// zero-atom bookkeeping is exact and does not need a chemistry backend.
    EmptyScene,
    /// Sourced reference data needed for the snapshot was unavailable.
    MissingReferenceData {
        /// Stable atom affected.
        atom_id: AtomId,
        /// Atomic number.
        z: u16,
        /// Neutron count.
        neutron_count: u16,
        /// Missing scientific data kind.
        data_kind: &'static str,
    },
    /// The reference mass was zero, negative or non-finite.
    InvalidMass {
        /// Stable atom affected.
        atom_id: AtomId,
        /// Mass returned by the scientific-data lookup.
        mass_u: f64,
    },
    /// Total charge did not fit the backend interface's explicit i32 range.
    UnsupportedTotalCharge {
        /// Calculated total charge.
        total_charge_e: i128,
    },
}
impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::EmptyScene => tr("snapshot-error-empty-scene"),
            Self::MissingReferenceData {
                atom_id,
                z,
                neutron_count,
                data_kind,
            } => {
                let atom_id = format!("{atom_id:?}");
                let z = z.to_string();
                let neutron_count = neutron_count.to_string();
                tr_args(
                    "snapshot-error-missing-reference-data",
                    &crate::i18n_args!(
                        "data-kind" => *data_kind,
                        "atom-id" => atom_id,
                        "z" => z,
                        "neutron-count" => neutron_count,
                    ),
                )
            }
            Self::InvalidMass { atom_id, mass_u } => {
                let atom_id = format!("{atom_id:?}");
                let mass_u = mass_u.to_string();
                tr_args(
                    "snapshot-error-invalid-mass",
                    &crate::i18n_args!(
                        "mass-u" => mass_u,
                        "mass-unit" => "u",
                        "atom-id" => atom_id,
                    ),
                )
            }
            Self::UnsupportedTotalCharge { total_charge_e } => {
                let total_charge_e = total_charge_e.to_string();
                tr_args(
                    "snapshot-error-unsupported-total-charge",
                    &crate::i18n_args!(
                        "total-charge-e" => total_charge_e,
                        "charge-unit" => "elementary charges",
                    ),
                )
            }
        };
        f.write_str(&text)
    }
}

impl std::error::Error for SnapshotError {}

/// Constructs one immutable single-point request directly from authoritative scene state.
///
/// This is the standalone-analysis counterpart of [`CalculationSnapshot::from_scene`]:
/// positions, stable atom IDs, nuclear identities, total charge and multiplicity are
/// cloned at the call boundary so later scene edits cannot mutate an in-flight request.
/// Missing element symbols are explicit reference-data failures; no substitute symbol
/// or narrowed charge is invented.
pub fn single_point_request_from_scene<L>(
    scene: &ChemicalScene,
    lookup: &L,
) -> Result<SinglePointRequest, SnapshotError>
where
    L: ElementSymbolLookup + ?Sized,
{
    if scene.atom_count() == 0 {
        return Err(SnapshotError::EmptyScene);
    }

    let mut atoms = Vec::with_capacity(scene.atom_count());
    for atom in scene.atoms() {
        let species = atom.species();
        let z = species.z();
        let neutron_count = species.neutron_count();
        let symbol = lookup
            .element_symbol(z)
            .ok_or(SnapshotError::MissingReferenceData {
                atom_id: atom.id(),
                z,
                neutron_count,
                data_kind: "element symbol",
            })?
            .to_owned();
        atoms.push(BackendGeometryAtom::new(
            atom.id(),
            z,
            symbol,
            atom.position(),
        ));
    }

    let total_charge_e = i32::try_from(scene.total_charge_e()).map_err(|_| {
        SnapshotError::UnsupportedTotalCharge {
            total_charge_e: scene.total_charge_e(),
        }
    })?;
    Ok(SinglePointRequest::new_with_solvation(
        atoms,
        total_charge_e,
        scene.electronic_state().multiplicity().get(),
        scene.solvation_environment(),
    ))
}

/// Immutable versioned input for one integration-step force calculation.
///
/// The controller token binds the snapshot to a step sequence, retry nonce and
/// authoritative-state generation. Cloning positions into this value is what
/// prevents later edits from silently mutating an in-flight calculation input.
#[derive(Clone, Debug, PartialEq)]
pub struct CalculationSnapshot {
    schema_version: u32,
    token: CalculationToken,
    step: StepWork,
    atoms: Vec<BackendDynamicsAtom>,
    total_electron_count: u64,
    multiplicity: u32,
    total_charge_e: i32,
    solvation_environment: SolvationEnvironment,
}

impl CalculationSnapshot {
    /// Constructs a snapshot from the current authoritative scene using sourced
    /// reference data. The input is cloned and therefore immutable with respect
    /// to later scene edits.
    pub fn from_scene<L>(
        scene: &ChemicalScene,
        token: CalculationToken,
        step: StepWork,
        lookup: &L,
    ) -> Result<Self, SnapshotError>
    where
        L: ElementSymbolLookup + IsotopeMassLookup,
    {
        if scene.atom_count() == 0 {
            return Err(SnapshotError::EmptyScene);
        }

        let mut atoms = Vec::with_capacity(scene.atom_count());
        let mut nuclear_charge = 0_i128;
        for atom in scene.atoms() {
            let species = atom.species();
            let z = species.z();
            let neutron_count = species.neutron_count();
            nuclear_charge += i128::from(z);
            let symbol = lookup
                .element_symbol(z)
                .ok_or(SnapshotError::MissingReferenceData {
                    atom_id: atom.id(),
                    z,
                    neutron_count,
                    data_kind: "element symbol",
                })?
                .to_owned();
            let mass_u = lookup.isotope_mass_u(z, neutron_count).ok_or(
                SnapshotError::MissingReferenceData {
                    atom_id: atom.id(),
                    z,
                    neutron_count,
                    data_kind: "isotope mass",
                },
            )?;
            if !mass_u.is_finite() || mass_u <= 0.0 {
                return Err(SnapshotError::InvalidMass {
                    atom_id: atom.id(),
                    mass_u,
                });
            }

            let geometry = BackendGeometryAtom::new(atom.id(), z, symbol, atom.position());
            atoms.push(BackendDynamicsAtom::new(
                geometry,
                neutron_count,
                atom.velocity(),
                mass_u,
            ));
        }

        let electronic_state = scene.electronic_state();
        let total_electron_count = electronic_state.total_electron_count();
        let total_charge_e = nuclear_charge - i128::from(total_electron_count);
        let total_charge_e = i32::try_from(total_charge_e)
            .map_err(|_| SnapshotError::UnsupportedTotalCharge { total_charge_e })?;

        Ok(Self {
            schema_version: CALCULATION_SNAPSHOT_VERSION,
            token,
            step,
            atoms,
            total_electron_count,
            multiplicity: electronic_state.multiplicity().get(),
            total_charge_e,
            solvation_environment: scene.solvation_environment(),
        })
    }

    /// In-process snapshot interface version.
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// Exact calculation token.
    pub const fn token(&self) -> CalculationToken {
        self.token
    }

    /// Ordered integration work item.
    pub const fn step(&self) -> StepWork {
        self.step
    }

    /// Dynamics atoms in stable-ID order.
    pub fn atoms(&self) -> &[BackendDynamicsAtom] {
        &self.atoms
    }

    /// Authoritative total electron count.
    pub const fn total_electron_count(&self) -> u64 {
        self.total_electron_count
    }

    /// Total spin multiplicity M=2S+1.
    pub const fn multiplicity(&self) -> u32 {
        self.multiplicity
    }

    /// Number of unpaired electrons / PySCF `spin` value, M-1.
    ///
    /// Returns `None` for invalid multiplicity zero instead of underflowing or
    /// silently normalizing the invalid input to a singlet.
    pub const fn unpaired_electrons(&self) -> Option<u32> {
        self.multiplicity.checked_sub(1)
    }

    /// Total charge in units of elementary charge.
    pub const fn total_charge_e(&self) -> i32 {
        self.total_charge_e
    }

    /// Authoritative solvation environment captured in the snapshot.
    pub const fn solvation_environment(&self) -> SolvationEnvironment {
        self.solvation_environment
    }

    /// Initial single-point request for this snapshot.
    ///
    /// The request preserves the snapshot's exact solvation environment;
    /// geometry integration must never reset authoritative chemistry input to
    /// gas phase.
    pub fn initial_single_point_request(&self) -> SinglePointRequest {
        SinglePointRequest::new_with_solvation(
            self.atoms
                .iter()
                .map(|atom| atom.geometry().clone())
                .collect(),
            self.total_charge_e,
            self.multiplicity,
            self.solvation_environment,
        )
    }
}

/// Immutable single-point input shared by both backend adapters.
///
/// `PartialEq` and request identity include the exact solvation environment:
/// a gas-phase calculation is never the same input as an implicit-solvent
/// calculation merely because their nuclear geometry and electronic state
/// match.
#[derive(Clone, Debug, PartialEq)]
pub struct SinglePointRequest {
    atoms: Vec<BackendGeometryAtom>,
    total_charge_e: i32,
    multiplicity: u32,
    solvation_environment: SolvationEnvironment,
}

impl SinglePointRequest {
    /// Constructs an explicitly gas-phase request.
    ///
    /// This convenience constructor exists for compatibility with explicit
    /// gas-phase test/harness call sites. It is not a solvent fallback: use
    /// [`Self::new_with_solvation`] whenever a scene, snapshot or existing
    /// request supplies authoritative solvation input.
    pub fn new(atoms: Vec<BackendGeometryAtom>, total_charge_e: i32, multiplicity: u32) -> Self {
        Self::new_with_solvation(
            atoms,
            total_charge_e,
            multiplicity,
            SolvationEnvironment::GasPhase,
        )
    }

    /// Constructs a request with exact authoritative solvation input.
    ///
    /// Position/vector validity is already enforced by the domain unit types;
    /// backend adapters perform method/version-specific support validation.
    pub fn new_with_solvation(
        atoms: Vec<BackendGeometryAtom>,
        total_charge_e: i32,
        multiplicity: u32,
        solvation_environment: SolvationEnvironment,
    ) -> Self {
        Self {
            atoms,
            total_charge_e,
            multiplicity,
            solvation_environment,
        }
    }

    /// Geometry atoms in stable input order.
    pub fn atoms(&self) -> &[BackendGeometryAtom] {
        &self.atoms
    }

    /// Total charge in units of elementary charge.
    pub const fn total_charge_e(&self) -> i32 {
        self.total_charge_e
    }

    /// Total spin multiplicity M=2S+1.
    pub const fn multiplicity(&self) -> u32 {
        self.multiplicity
    }

    /// Exact solvation environment for this calculation input.
    pub const fn solvation_environment(&self) -> SolvationEnvironment {
        self.solvation_environment
    }

    /// Number of unpaired electrons, M-1.
    ///
    /// Returns `None` for invalid multiplicity zero instead of underflowing or
    /// silently normalizing the invalid input to a singlet.
    pub const fn unpaired_electrons(&self) -> Option<u32> {
        self.multiplicity.checked_sub(1)
    }
}

/// One explicitly printed sparse bond-order pair.
///
/// Indices are zero-based positions in [`SinglePointRequest::atoms`] order and
/// are strict upper-triangular (`first_index < second_index`). The value is the
/// backend's exact signed numeric output for this pair; no conversion layer may
/// clamp or otherwise rewrite it.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SparseBondOrderEntry {
    first_index: usize,
    second_index: usize,
    value: f64,
}

impl SparseBondOrderEntry {
    /// Constructs one strict upper-triangular sparse pair.
    pub fn new(first_index: usize, second_index: usize, value: f64) -> Result<Self, BackendError> {
        if first_index >= second_index {
            return Err(BackendError::InvalidOutput(format!(
                "sparse bond-order indices ({first_index}, {second_index}) are not strict upper-triangular"
            )));
        }
        if !value.is_finite() {
            return Err(BackendError::InvalidOutput(format!(
                "sparse bond-order value at indices ({first_index}, {second_index}) is not finite"
            )));
        }
        Ok(Self {
            first_index,
            second_index,
            value,
        })
    }

    /// Zero-based first atom index in request order.
    pub const fn first_index(self) -> usize {
        self.first_index
    }

    /// Zero-based second atom index in request order.
    pub const fn second_index(self) -> usize {
        self.second_index
    }

    /// Exact signed backend bond-order value.
    pub const fn value(self) -> f64 {
        self.value
    }
}

/// Sparse upper-triangular bond-order evidence exactly as reported by a backend.
///
/// `omission_upper_bound` is a **signed upper bound**, not a magnitude bound:
/// every omitted off-diagonal pair is known only to have bond order less than or
/// equal to this value. In particular, omitted values may be negative and are
/// never fabricated as zero. For native xTB 6.8.0 this bound is 0.1 because its
/// `wbo` file prints only values strictly greater than 0.1.
///
/// Explicitly printed entries are exact observations. This generic representation
/// does not require them to exceed the omission bound: another backend format may
/// print every pair or use a printing rule unrelated to a threshold. A pinned
/// backend adapter may nevertheless impose a stricter output-contract check before
/// constructing this type. Native xTB 6.8.0 does exactly that for `wbo` values at
/// or below 0.1 because its pinned executable cannot legitimately print such a row;
/// that rejection is provenance/output-contract validation, not a claim that a low
/// bond-order value would be scientifically invalid if a format could report it.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseBondOrderReport {
    entries: Vec<SparseBondOrderEntry>,
    omission_upper_bound: f64,
}

impl SparseBondOrderReport {
    /// Constructs sparse evidence. Duplicate atom pairs and malformed entries
    /// are rejected at the representation boundary.
    pub fn new(
        entries: Vec<SparseBondOrderEntry>,
        omission_upper_bound: f64,
    ) -> Result<Self, BackendError> {
        if !omission_upper_bound.is_finite() || omission_upper_bound < 0.0 {
            return Err(BackendError::InvalidOutput(format!(
                "sparse bond-order omission upper bound {omission_upper_bound} is not a finite non-negative value"
            )));
        }
        let mut seen = std::collections::BTreeSet::new();
        for entry in &entries {
            if !seen.insert((entry.first_index(), entry.second_index())) {
                return Err(BackendError::InvalidOutput(format!(
                    "sparse bond-order pair ({}, {}) is duplicated",
                    entry.first_index(),
                    entry.second_index()
                )));
            }
        }
        Ok(Self {
            entries,
            omission_upper_bound,
        })
    }

    /// Explicitly printed strict upper-triangular entries in backend report order.
    pub fn entries(&self) -> &[SparseBondOrderEntry] {
        &self.entries
    }

    /// Signed upper bound applicable to omitted off-diagonal pairs.
    pub const fn omission_upper_bound(&self) -> f64 {
        self.omission_upper_bound
    }
}

/// Bond-order evidence reported by a backend.
///
/// A dense matrix is complete per-pair evidence (including diagonal entries in
/// the backend's own representation). Sparse evidence contains only explicitly
/// printed strict upper-triangular pairs plus the signed upper bound applicable
/// to omitted pairs; absence from the sparse report is not evidence of zero.
#[derive(Clone, Debug, PartialEq)]
pub enum BondOrderEvidence {
    /// Complete square matrix aligned with input atom order. Validation requires
    /// exact off-diagonal symmetry; adapters must not average asymmetric values or
    /// silently choose one triangle.
    DenseMatrix(Vec<Vec<f64>>),
    /// Sparse exact observations with an explicit omission bound.
    SparseUpperTriangle(SparseBondOrderReport),
}

impl BondOrderEvidence {
    /// Dense matrix representation, when this evidence is dense.
    pub fn as_dense_matrix(&self) -> Option<&[Vec<f64>]> {
        match self {
            Self::DenseMatrix(matrix) => Some(matrix),
            Self::SparseUpperTriangle(_) => None,
        }
    }

    /// Sparse report representation, when this evidence is sparse.
    pub fn as_sparse_report(&self) -> Option<&SparseBondOrderReport> {
        match self {
            Self::DenseMatrix(_) => None,
            Self::SparseUpperTriangle(report) => Some(report),
        }
    }
}

/// Backend output for one single-point calculation.
///
/// All vector and atom-indexed data are aligned with
/// [`SinglePointRequest::atoms`] order. Bond-order evidence is retained exactly
/// as numeric backend output (including zero or negative entries) so conversion
/// policy elsewhere does not silently rewrite scientific data. Connectivity
/// code decides which positive entries represent displayed approximate bonds and
/// must never treat absent sparse evidence as a zero observation.
#[derive(Clone, Debug, PartialEq)]
pub struct SinglePointOutput {
    energy_hartree: f64,
    gradient_hartree_per_bohr: Vec<[f64; 3]>,
    bond_order_evidence: Option<BondOrderEvidence>,
    converged: bool,
    backend_version: Option<String>,
    method_name: String,
    method_version: Option<String>,
    diagnostics: Vec<String>,
}

impl SinglePointOutput {
    /// Constructs a single-point output. Use [`Self::validate_for_atom_count`]
    /// before trusting any scientific value.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        energy_hartree: f64,
        gradient_hartree_per_bohr: Vec<[f64; 3]>,
        bond_order_evidence: Option<BondOrderEvidence>,
        converged: bool,
        backend_version: Option<String>,
        method_name: impl Into<String>,
        method_version: Option<String>,
        diagnostics: Vec<String>,
    ) -> Self {
        Self {
            energy_hartree,
            gradient_hartree_per_bohr,
            bond_order_evidence,
            converged,
            backend_version,
            method_name: method_name.into(),
            method_version,
            diagnostics,
        }
    }

    /// Total electronic energy in hartree.
    pub const fn energy_hartree(&self) -> f64 {
        self.energy_hartree
    }

    /// Nuclear gradient dE/dR in hartree/bohr, aligned with input atom order.
    pub fn gradient_hartree_per_bohr(&self) -> &[[f64; 3]] {
        &self.gradient_hartree_per_bohr
    }

    /// Optional typed bond-order evidence aligned with input atom order.
    pub fn bond_order_evidence(&self) -> Option<&BondOrderEvidence> {
        self.bond_order_evidence.as_ref()
    }

    /// Dense square bond-order matrix aligned with input atom order, present
    /// only when the typed evidence is dense. Sparse evidence deliberately does
    /// not materialize omitted pairs as zeros through this accessor.
    pub fn bond_order_matrix(&self) -> Option<&[Vec<f64>]> {
        self.bond_order_evidence
            .as_ref()
            .and_then(BondOrderEvidence::as_dense_matrix)
    }

    /// Whether the backend explicitly reported convergence.
    pub const fn converged(&self) -> bool {
        self.converged
    }

    /// Backend version reported by the worker/executable.
    pub fn backend_version(&self) -> Option<&str> {
        self.backend_version.as_deref()
    }

    /// Method/basis or parameter-set identifier.
    pub fn method_name(&self) -> &str {
        &self.method_name
    }

    /// Method implementation/parameter version when separately applicable.
    pub fn method_version(&self) -> Option<&str> {
        self.method_version.as_deref()
    }

    /// Non-authoritative backend diagnostics suitable for user-visible detail.
    pub fn diagnostics(&self) -> &[String] {
        &self.diagnostics
    }

    /// Validates dimensions, finite numeric values, and dense-matrix exact
    /// symmetry against the input atom count. This is numerical/shape validation
    /// only; it does not establish chemical accuracy.
    pub fn validate_for_atom_count(&self, atom_count: usize) -> Result<(), BackendError> {
        if !self.energy_hartree.is_finite() {
            return Err(BackendError::InvalidOutput(
                "backend energy is not finite".to_owned(),
            ));
        }
        if self.gradient_hartree_per_bohr.len() != atom_count {
            return Err(BackendError::InvalidOutput(format!(
                "backend gradient has {} rows for {atom_count} atoms",
                self.gradient_hartree_per_bohr.len()
            )));
        }
        if self
            .gradient_hartree_per_bohr
            .iter()
            .flatten()
            .any(|component| !component.is_finite())
        {
            return Err(BackendError::InvalidOutput(
                "backend gradient contains a non-finite component".to_owned(),
            ));
        }
        if let Some(evidence) = &self.bond_order_evidence {
            match evidence {
                BondOrderEvidence::DenseMatrix(matrix) => {
                    if matrix.len() != atom_count
                        || matrix.iter().any(|row| row.len() != atom_count)
                    {
                        return Err(BackendError::InvalidOutput(
                            "backend bond-order matrix is not square in the input atom count"
                                .to_owned(),
                        ));
                    }
                    if matrix
                        .iter()
                        .flatten()
                        .any(|component| !component.is_finite())
                    {
                        return Err(BackendError::InvalidOutput(
                            "backend bond-order matrix contains a non-finite value".to_owned(),
                        ));
                    }
                    for (first, row) in matrix.iter().enumerate() {
                        for (second, first_value) in row.iter().copied().enumerate().skip(first + 1)
                        {
                            let second_value = matrix[second][first];
                            if first_value != second_value {
                                return Err(BackendError::InvalidOutput(format!(
                                    "backend bond-order matrix is asymmetric at indices ({first}, {second}): {first_value} != {second_value}"
                                )));
                            }
                        }
                    }
                }
                BondOrderEvidence::SparseUpperTriangle(report) => {
                    if !report.omission_upper_bound().is_finite()
                        || report.omission_upper_bound() < 0.0
                    {
                        return Err(BackendError::InvalidOutput(
                            "sparse backend bond-order omission upper bound is not finite and non-negative"
                                .to_owned(),
                        ));
                    }
                    let mut seen = std::collections::BTreeSet::new();
                    for entry in report.entries() {
                        if entry.first_index() >= entry.second_index()
                            || entry.second_index() >= atom_count
                        {
                            return Err(BackendError::InvalidOutput(format!(
                                "sparse backend bond-order indices ({}, {}) are outside strict upper-triangular range for {atom_count} atoms",
                                entry.first_index(),
                                entry.second_index()
                            )));
                        }
                        if !entry.value().is_finite() {
                            return Err(BackendError::InvalidOutput(format!(
                                "sparse backend bond-order value at indices ({}, {}) is not finite",
                                entry.first_index(),
                                entry.second_index()
                            )));
                        }
                        if !seen.insert((entry.first_index(), entry.second_index())) {
                            return Err(BackendError::InvalidOutput(format!(
                                "sparse backend bond-order pair ({}, {}) is duplicated",
                                entry.first_index(),
                                entry.second_index()
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Errors produced by backend discovery, execution, or output validation.
#[derive(Debug, Eq, PartialEq)]
pub enum BackendError {
    /// The backend executable/interpreter or required package is unavailable.
    Unavailable(String),
    /// The backend cannot represent or support this input scene/state.
    UnsupportedScene(String),
    /// Spawning or communicating with the backend process failed.
    Process(String),
    /// The calculation exceeded the adapter's explicit wall-clock limit.
    Timeout(String),
    /// The calculation was cancelled because its authoritative input was superseded.
    Cancelled,
    /// The backend ran but did not converge.
    NonConverged(String),
    /// The backend returned malformed, inconsistent, non-finite or wrong-shaped output.
    InvalidOutput(String),
    /// The backend reported a non-convergence failure.
    BackendFailed(String),
    /// Adapter invariant violation.
    Adapter(String),
}
impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::Unavailable(detail) => tr_args(
                "backend-error-unavailable",
                &crate::i18n_args!("detail" => detail.as_str()),
            ),
            Self::UnsupportedScene(detail) => tr_args(
                "backend-error-unsupported-input",
                &crate::i18n_args!("detail" => detail.as_str()),
            ),
            Self::Process(detail) => tr_args(
                "backend-error-process",
                &crate::i18n_args!("detail" => detail.as_str()),
            ),
            Self::Timeout(detail) => tr_args(
                "backend-error-timeout",
                &crate::i18n_args!("detail" => detail.as_str()),
            ),
            Self::Cancelled => tr("backend-error-cancelled"),
            Self::NonConverged(detail) => tr_args(
                "backend-error-nonconverged",
                &crate::i18n_args!("detail" => detail.as_str()),
            ),
            Self::InvalidOutput(detail) => tr_args(
                "backend-error-invalid-output",
                &crate::i18n_args!("detail" => detail.as_str()),
            ),
            Self::BackendFailed(detail) => tr_args(
                "backend-error-backend-failed",
                &crate::i18n_args!("detail" => detail.as_str()),
            ),
            Self::Adapter(detail) => tr_args(
                "backend-error-adapter",
                &crate::i18n_args!("detail" => detail.as_str()),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for BackendError {}

impl Clone for BackendError {
    fn clone(&self) -> Self {
        match self {
            Self::Unavailable(message) => Self::Unavailable(message.clone()),
            Self::UnsupportedScene(message) => Self::UnsupportedScene(message.clone()),
            Self::Process(message) => Self::Process(message.clone()),
            Self::Timeout(message) => Self::Timeout(message.clone()),
            Self::Cancelled => Self::Cancelled,
            Self::NonConverged(message) => Self::NonConverged(message.clone()),
            Self::InvalidOutput(message) => Self::InvalidOutput(message.clone()),
            Self::BackendFailed(message) => Self::BackendFailed(message.clone()),
            Self::Adapter(message) => Self::Adapter(message.clone()),
        }
    }
}

/// Common interface implemented by each local quantum backend adapter.
///
/// Implementations must be safe to invoke from a worker thread. They perform
/// blocking local computation but must poll `cancel` at process/job boundaries
/// and return [`BackendError::Cancelled`] rather than committing work for a
/// superseded request where cancellation is possible.
pub trait QuantumBackend: Send + Sync {
    /// Backend family.
    fn kind(&self) -> BackendKind;

    /// Probes the exact local installation and reports method/provenance
    /// metadata. This must execute or inspect the real backend; returning a
    /// descriptor from a package listing alone is not availability evidence.
    fn probe(&self) -> Result<BackendDescriptor, BackendError>;

    /// Performs one blocking single-point energy/gradient calculation.
    ///
    /// The returned output must have exact input atom ordering, explicit
    /// convergence status and finite validated dimensions. A non-converged
    /// calculation is normally returned as [`BackendError::NonConverged`]
    /// rather than as usable output.
    fn calculate_single_point(
        &self,
        request: &SinglePointRequest,
        cancel: &AtomicBool,
    ) -> Result<SinglePointOutput, BackendError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{
        AtomSpec, ChemicalScene, DomainCommand, ElementSymbolLookup, IsotopeMassLookup, Position,
        Velocity,
    };
    use crate::simulation::StepWork;

    struct Lookup;

    impl ElementSymbolLookup for Lookup {
        fn element_symbol(&self, z: u16) -> Option<&str> {
            match z {
                1 => Some("H"),
                8 => Some("O"),
                _ => None,
            }
        }
    }

    impl IsotopeMassLookup for Lookup {
        fn isotope_mass_u(&self, z: u16, neutron_count: u16) -> Option<f64> {
            match (z, neutron_count) {
                (1, 0) => Some(1.0078250319),
                (8, 8) => Some(15.994914619),
                _ => None,
            }
        }
    }

    fn token_and_step() -> (CalculationToken, StepWork) {
        // CalculationToken and StepWork fields are private; use a controller to
        // mint the real paired values through the production lifecycle.
        let mut controller = crate::simulation::SimulationController::new();
        controller.pause();
        let step = controller.request_single_step().unwrap();
        let token = controller.begin_next_calculation().unwrap();
        (token, step)
    }

    #[test]
    fn localized_backend_error_wrappers_preserve_exact_default_english_wording() {
        let cases = [
            (
                BackendError::Unavailable("detail".to_owned()),
                "backend unavailable: detail",
            ),
            (
                BackendError::UnsupportedScene("detail".to_owned()),
                "unsupported backend input: detail",
            ),
            (
                BackendError::Process("detail".to_owned()),
                "backend process error: detail",
            ),
            (
                BackendError::Timeout("detail".to_owned()),
                "backend calculation timed out: detail",
            ),
            (BackendError::Cancelled, "backend calculation was cancelled"),
            (
                BackendError::NonConverged("detail".to_owned()),
                "backend calculation did not converge: detail",
            ),
            (
                BackendError::InvalidOutput("detail".to_owned()),
                "invalid backend output: detail",
            ),
            (
                BackendError::BackendFailed("detail".to_owned()),
                "backend failure: detail",
            ),
            (
                BackendError::Adapter("detail".to_owned()),
                "backend adapter error: detail",
            ),
        ];
        for (error, expected) in cases {
            assert_eq!(error.to_string(), expected);
        }
    }

    #[test]
    fn localized_snapshot_errors_preserve_exact_default_english_wording() {
        let atom_id = AtomId::new(1).expect("nonzero test atom id");
        assert_eq!(
            SnapshotError::EmptyScene.to_string(),
            "cannot construct a quantum calculation snapshot for an empty scene"
        );
        assert_eq!(
            SnapshotError::MissingReferenceData {
                atom_id,
                z: 1,
                neutron_count: 0,
                data_kind: "element symbol",
            }
            .to_string(),
            format!(
                "missing element symbol for atom {atom_id:?} (Z=1, N=0); no substitute was invented"
            )
        );
        assert_eq!(
            SnapshotError::InvalidMass {
                atom_id,
                mass_u: -1.0,
            }
            .to_string(),
            format!(
                "invalid isotope mass -1 u for atom {atom_id:?}; expected a finite positive mass"
            )
        );
        assert_eq!(
            SnapshotError::UnsupportedTotalCharge {
                total_charge_e: i128::MAX,
            }
            .to_string(),
            format!(
                "total charge {} elementary charges is outside the supported backend input range",
                i128::MAX
            )
        );
    }

    #[test]
    fn snapshot_computes_total_charge_and_preserves_inputs() {
        let mut scene = ChemicalScene::new();
        scene
            .apply_command(DomainCommand::add_atom(
                AtomSpec::neutral(
                    crate::domain::NuclearSpecies::new(1, 0).unwrap(),
                    Position::origin(),
                    Velocity::zero(),
                ),
                crate::domain::MultiplicitySelection::AutomaticLowestValid,
            ))
            .unwrap();
        scene
            .apply_command(DomainCommand::add_atom(
                AtomSpec::neutral(
                    crate::domain::NuclearSpecies::new(1, 0).unwrap(),
                    Position::new(0.0, 0.0, 0.74).unwrap(),
                    Velocity::zero(),
                ),
                crate::domain::MultiplicitySelection::AutomaticLowestValid,
            ))
            .unwrap();

        let (token, step) = token_and_step();
        let snapshot =
            CalculationSnapshot::from_scene(&scene, token, step, &Lookup).expect("snapshot");
        assert_eq!(snapshot.schema_version(), CALCULATION_SNAPSHOT_VERSION);
        assert_eq!(snapshot.total_electron_count(), 2);
        assert_eq!(snapshot.multiplicity(), 1);
        assert_eq!(snapshot.total_charge_e(), 0);
        assert_eq!(snapshot.atoms().len(), 2);
        assert_eq!(snapshot.atoms()[0].mass_u(), 1.0078250319);
        assert_eq!(snapshot.initial_single_point_request().atoms().len(), 2);
    }

    fn geometry_atom(id: u64, x: f64) -> BackendGeometryAtom {
        BackendGeometryAtom::new(
            AtomId::new(id).expect("nonzero test atom id"),
            1,
            "H",
            Position::new(x, 0.0, 0.0).expect("finite test position"),
        )
    }

    #[test]
    fn exact_coincidence_is_detected_in_input_order_without_a_nearby_threshold() {
        let atoms = vec![
            geometry_atom(1, 0.0),
            geometry_atom(2, 1.0e-12),
            geometry_atom(3, 0.0),
        ];

        let pair = exact_coincident_atom_pair(&atoms).expect("exact duplicate coordinates");

        assert_eq!(pair.0, 0);
        assert_eq!(pair.1, 2);
        let error = validate_no_exactly_coincident_nuclei(&atoms)
            .expect_err("exact coincidence is unsupported");
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(error.to_string().contains("exactly coincident nuclei"));
        assert!(
            error
                .to_string()
                .contains("no nonzero minimum-separation rule")
        );
    }

    #[test]
    fn near_but_not_exact_positions_and_large_finite_separation_are_accepted() {
        for second_x in [1.0e-12, 1.0e150] {
            let atoms = vec![geometry_atom(1, 0.0), geometry_atom(2, second_x)];
            assert!(
                validate_no_exactly_coincident_nuclei(&atoms).is_ok(),
                "only exact coordinate equality is singular; {second_x} must not hit an invented threshold"
            );
        }
    }

    #[test]
    fn backend_kind_parse_is_exact() {
        assert_eq!(BackendKind::parse("pyscf"), Some(BackendKind::Pyscf));
        assert_eq!(BackendKind::parse("xtb"), Some(BackendKind::Xtb));
        assert_eq!(BackendKind::parse("PySCF"), None);
        assert_eq!(BackendKind::parse(""), None);
    }

    #[test]
    fn output_validation_rejects_wrong_gradient_shape_and_nonfinite_matrix() {
        let output = SinglePointOutput::new(
            -1.0,
            vec![[0.0, 0.0, 0.0]],
            None,
            true,
            None,
            "test",
            None,
            Vec::new(),
        );
        assert!(output.validate_for_atom_count(1).is_ok());
        assert!(output.validate_for_atom_count(2).is_err());

        let bad = SinglePointOutput::new(
            -1.0,
            vec![[0.0, 0.0, 0.0]],
            Some(BondOrderEvidence::DenseMatrix(vec![vec![f64::NAN]])),
            true,
            None,
            "test",
            None,
            Vec::new(),
        );
        assert!(bad.validate_for_atom_count(1).is_err());
    }

    #[test]
    fn dense_output_validation_requires_exact_off_diagonal_symmetry() {
        let symmetric = SinglePointOutput::new(
            -1.0,
            vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            Some(BondOrderEvidence::DenseMatrix(vec![
                vec![0.0, -0.25],
                vec![-0.25, 0.0],
            ])),
            true,
            None,
            "test",
            None,
            Vec::new(),
        );
        assert!(symmetric.validate_for_atom_count(2).is_ok());

        for matrix in [
            vec![vec![0.0, 0.5], vec![0.4, 0.0]],
            vec![vec![0.0, 0.5], vec![0.5 + f64::EPSILON, 0.0]],
        ] {
            let output = SinglePointOutput::new(
                -1.0,
                vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                Some(BondOrderEvidence::DenseMatrix(matrix)),
                true,
                None,
                "test",
                None,
                Vec::new(),
            );
            let error = output
                .validate_for_atom_count(2)
                .expect_err("even a tiny exact asymmetric difference is invalid backend output");
            assert!(matches!(error, BackendError::InvalidOutput(_)));
            assert!(error.to_string().contains("asymmetric at indices (0, 1)"));
        }
    }

    #[test]
    fn sparse_bond_order_representation_rejects_malformed_entries_and_duplicates() {
        assert!(SparseBondOrderEntry::new(1, 1, 0.5).is_err());
        assert!(SparseBondOrderEntry::new(2, 1, 0.5).is_err());
        assert!(SparseBondOrderEntry::new(0, 1, f64::NAN).is_err());

        let entry = SparseBondOrderEntry::new(0, 1, 0.5).expect("valid sparse entry");
        assert!(SparseBondOrderReport::new(vec![entry, entry], 0.1).is_err());
        assert!(SparseBondOrderReport::new(vec![entry], -0.1).is_err());
        assert!(SparseBondOrderReport::new(vec![entry], f64::NAN).is_err());
    }

    #[test]
    fn sparse_output_validates_request_range_without_materializing_dense_zeros() {
        let entry = SparseBondOrderEntry::new(0, 1, 0.5).expect("valid sparse entry");
        let report = SparseBondOrderReport::new(vec![entry], 0.1).expect("valid sparse report");
        let output = SinglePointOutput::new(
            -1.0,
            vec![[0.0, 0.0, 0.0]],
            Some(BondOrderEvidence::SparseUpperTriangle(report)),
            true,
            None,
            "test",
            None,
            Vec::new(),
        );

        assert!(output.bond_order_matrix().is_none());
        assert!(output.bond_order_evidence().is_some());
        let error = output
            .validate_for_atom_count(1)
            .expect_err("sparse pair index 1 is outside a one-atom request");
        assert!(
            error
                .to_string()
                .contains("outside strict upper-triangular")
        );
    }

    #[test]
    fn generic_sparse_output_may_contain_printed_values_below_the_omission_bound() {
        for value in [-0.25, 0.0, 0.1] {
            let entry = SparseBondOrderEntry::new(0, 1, value).expect("valid sparse entry");
            let report = SparseBondOrderReport::new(vec![entry], 0.1).expect("valid sparse report");
            let output = SinglePointOutput::new(
                -1.0,
                vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                Some(BondOrderEvidence::SparseUpperTriangle(report)),
                true,
                None,
                "test",
                None,
                Vec::new(),
            );

            assert!(
                output.validate_for_atom_count(2).is_ok(),
                "the generic sparse contract keeps explicitly printed signed values; pinned backend-specific parsers may impose stricter provenance checks"
            );
        }
    }

    #[test]
    fn single_point_request_solvation_is_explicit_and_part_of_identity() {
        let atoms = vec![geometry_atom(1, 0.0), geometry_atom(2, 0.74)];
        let gas = SinglePointRequest::new(atoms.clone(), 0, 1);
        assert_eq!(gas.solvation_environment(), SolvationEnvironment::GasPhase);

        let solvation =
            SolvationEnvironment::implicit(ImplicitSolvationModel::Alpb, CanonicalSolvent::Water);
        let implicit = SinglePointRequest::new_with_solvation(atoms, 0, 1, solvation);
        assert_eq!(implicit.solvation_environment(), solvation);
        assert_eq!(implicit.clone(), implicit);
        assert_ne!(
            gas, implicit,
            "identical geometry/charge/spin in different environments are different calculation inputs"
        );
    }

    #[test]
    fn scene_snapshot_and_initial_request_preserve_exact_solvation_environment() {
        let mut scene = ChemicalScene::new();
        scene
            .apply_command(DomainCommand::add_atom(
                AtomSpec::neutral(
                    crate::domain::NuclearSpecies::new(1, 0).unwrap(),
                    Position::origin(),
                    Velocity::zero(),
                ),
                crate::domain::MultiplicitySelection::AutomaticLowestValid,
            ))
            .unwrap();
        let gas_scene = scene.clone();
        let solvation =
            SolvationEnvironment::implicit(ImplicitSolvationModel::Gbsa, CanonicalSolvent::Toluene);
        scene
            .apply_command(DomainCommand::set_solvation_environment(solvation))
            .unwrap();

        let request = single_point_request_from_scene(&scene, &Lookup).unwrap();
        assert_eq!(request.solvation_environment(), solvation);

        let (token, step) = token_and_step();
        let snapshot = CalculationSnapshot::from_scene(&scene, token, step, &Lookup).unwrap();
        let gas_snapshot =
            CalculationSnapshot::from_scene(&gas_scene, token, step, &Lookup).unwrap();
        assert_eq!(snapshot.solvation_environment(), solvation);
        assert_ne!(
            snapshot, gas_snapshot,
            "snapshot identity includes solvation even for the same token/step/geometry"
        );
        assert_eq!(
            snapshot
                .initial_single_point_request()
                .solvation_environment(),
            solvation
        );
    }

    #[test]
    fn xtb_family_gfn2_support_matrix_is_closed_and_exact() {
        for solvent in CanonicalSolvent::ALL {
            assert!(
                canonical_solvent_is_gfn2_alpb_parameterized(solvent),
                "the pinned GFN2/ALPB matrix covers canonical solvent {}",
                solvent.identifier()
            );
        }

        let supported_gbsa = [
            CanonicalSolvent::Acetone,
            CanonicalSolvent::Acetonitrile,
            CanonicalSolvent::Benzene,
            CanonicalSolvent::Dichloromethane,
            CanonicalSolvent::Chloroform,
            CanonicalSolvent::CarbonDisulfide,
            CanonicalSolvent::Dimethylformamide,
            CanonicalSolvent::Dimethylsulfoxide,
            CanonicalSolvent::DiethylEther,
            CanonicalSolvent::Hexane,
            CanonicalSolvent::Methanol,
            CanonicalSolvent::Tetrahydrofuran,
            CanonicalSolvent::Toluene,
            CanonicalSolvent::Water,
        ];
        assert_eq!(supported_gbsa.len(), 14);
        for solvent in CanonicalSolvent::ALL {
            assert_eq!(
                canonical_solvent_is_gfn2_gbsa_parameterized(solvent),
                supported_gbsa.contains(&solvent),
                "unexpected GBSA support classification for {}",
                solvent.identifier()
            );
        }
    }

    #[test]
    fn unsupported_xtb_family_solvation_is_a_deterministic_input_error() {
        let supported =
            SolvationEnvironment::implicit(ImplicitSolvationModel::Alpb, CanonicalSolvent::Ethanol);
        assert_eq!(
            validated_xtb_family_gfn2_solvation(supported, "test backend")
                .unwrap()
                .unwrap()
                .solvent(),
            CanonicalSolvent::Ethanol
        );

        let unsupported =
            SolvationEnvironment::implicit(ImplicitSolvationModel::Gbsa, CanonicalSolvent::Ethanol);
        let error = validated_xtb_family_gfn2_solvation(unsupported, "test backend").unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        let message = error.to_string();
        assert!(message.contains("test backend GFN2-xTB does not support gbsa"));
        assert!(message.contains("canonical solvent `ethanol`"));
        assert!(message.contains("GBSA only for acetone, acetonitrile, benzene"));
        assert!(message.contains("No gas-phase, substitute-solvent"));
    }

    #[test]
    fn invalid_zero_multiplicity_has_no_unpaired_electron_count() {
        let request = SinglePointRequest::new(Vec::new(), 0, 0);
        assert_eq!(request.unpaired_electrons(), None);
        let valid = SinglePointRequest::new(Vec::new(), 0, 1);
        assert_eq!(valid.unpaired_electrons(), Some(0));
    }
}
