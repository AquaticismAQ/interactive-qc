//! Non-shipped experimental reference architecture for asynchronous backend
//! runtime and two-phase velocity-Verlet orchestration.
//!
//! **This file is intentionally not declared in `src/backend/mod.rs` and is not
//! compiled or used by the application.** It is retained only as design
//! reference material. The shipped implementation is the whole-step worker in
//! `src/backend/verlet.rs` plus the generation/structure-revision staleness and
//! authority-boundary integration in `src/app.rs` and `src/session`. Do not
//! re-export or instantiate this parallel runtime without a deliberate migration
//! that preserves the shipped worker-join, timing, provenance, cancellation,
//! and stale-result guarantees.
//!
//! This module is deliberately UI-independent. It can be polled from a Bevy
//! system, another event loop, or a plain test harness. It owns only transient
//! backend execution and step-orchestration state. In particular it does **not**
//!
//! * mutate [`crate::domain::ChemicalScene`];
//! * call [`crate::simulation::SimulationController::finish_calculation_with_validated_forces`];
//! * call [`crate::simulation::SimulationController::commit_integrated_step`];
//! * mint controller calculation nonces or authoritative-state generations; or
//! * interpret bond-order matrices as connectivity.
//!
//! Those authority transitions are session/app integration tasks. The runtime
//! consumes the exact [`CalculationToken`] and [`StepWork`] minted by the
//! controller and treats that token as representing one complete logical
//! velocity-Verlet step. Internally the step consists of two phase-scoped
//! backend evaluations: an initial evaluation of `F0` at `x0` and a final
//! evaluation of `F1` at the deterministic displaced positions `x1`. Both jobs
//! carry the same controller token; their phases and monotonically increasing
//! runtime job IDs are distinct.
//!
//! No zero energies, zero forces, convergence flags, or bond orders are
//! fabricated. A zero-atom step is exact bookkeeping and produces no backend
//! output at all; optional output/provenance accessors therefore return `None`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread;

use crate::backend::{
    BackendDynamicsAtom, BackendError, BackendGeometryAtom, CALCULATION_SNAPSHOT_VERSION,
    CalculationSnapshot, QuantumBackend, SinglePointOutput, SinglePointRequest, SnapshotError,
};
use crate::domain::{
    AtomId, ChemicalScene, DomainError, ElementSymbolLookup, IsotopeMassLookup, Multiplicity,
    Position, SolvationEnvironment, validate_multiplicity,
};
use crate::simulation::{
    AuthoritativeEditInvalidation, CalculationFailureKind, CalculationToken, ForceValidationError,
    GradientConversionError, IntegratedAtomState, IntegratedPosition, IntegrationError,
    IntegratorAtomInput, KeyedForce, KeyedGradient, StepWork, ValidatedForceBatch,
    keyed_gradients_hartree_per_bohr_to_forces_ev_per_angstrom, velocity_verlet_finish,
    velocity_verlet_positions,
};

/// Which geometry a backend single-point evaluation belongs to.
///
/// Both phases belong to the same controller-level calculation token. The
/// phase is nevertheless part of every runtime job identity so an initial-force
/// result can never be accepted as an end-of-step force or vice versa.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum EvaluationPhase {
    /// `F0`, evaluated at the authoritative initial positions `x0`.
    Initial,
    /// `F1`, evaluated at the deterministic displaced positions `x1` produced
    /// by the velocity-Verlet position phase.
    Final,
}

impl EvaluationPhase {
    /// Stable lowercase diagnostic identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Initial => "initial",
            Self::Final => "final",
        }
    }
}

impl std::fmt::Display for EvaluationPhase {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Monotonically increasing runtime job identifier.
///
/// Job IDs are runtime-local process diagnostics, not persistent identity and
/// not a replacement for the controller calculation token. The first job
/// minted by a runtime is ID 1.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct BackendJobId(u64);

impl BackendJobId {
    pub(crate) const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Raw monotonically increasing integer.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Controller/generation/step/phase identity of one phase-scoped evaluation.
///
/// The generation and step sequence duplicate values already present inside
/// [`CalculationToken`] deliberately. Keeping them as separate fields makes
/// stale-result diagnostics explicit and avoids weakening the comparison to a
/// whole-token equality check alone.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EvaluationMetadata {
    token: CalculationToken,
    authoritative_generation: u64,
    step_sequence: u64,
    phase: EvaluationPhase,
}

impl EvaluationMetadata {
    /// Constructs phase-scoped metadata from an exact controller token.
    pub fn new(token: CalculationToken, phase: EvaluationPhase) -> Self {
        Self {
            token,
            authoritative_generation: token.authoritative_generation(),
            step_sequence: token.step_sequence(),
            phase,
        }
    }

    /// Exact controller calculation token.
    pub const fn token(self) -> CalculationToken {
        self.token
    }

    /// Authoritative-state generation captured by the token.
    pub const fn authoritative_generation(self) -> u64 {
        self.authoritative_generation
    }

    /// Controller step sequence captured by the token.
    pub const fn step_sequence(self) -> u64 {
        self.step_sequence
    }

    /// Initial or displaced-position evaluation phase.
    pub const fn phase(self) -> EvaluationPhase {
        self.phase
    }
}

/// Exact identity of one asynchronous backend worker job.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BackendJobIdentity {
    job_id: BackendJobId,
    evaluation: EvaluationMetadata,
}

impl BackendJobIdentity {
    pub(crate) fn new(
        job_id: BackendJobId,
        token: CalculationToken,
        phase: EvaluationPhase,
    ) -> Self {
        Self {
            job_id,
            evaluation: EvaluationMetadata::new(token, phase),
        }
    }

    /// Runtime-local monotonically increasing job ID.
    pub const fn job_id(self) -> BackendJobId {
        self.job_id
    }

    /// Phase/token/generation/step identity without the job ID.
    pub const fn evaluation(self) -> EvaluationMetadata {
        self.evaluation
    }

    /// Exact controller calculation token.
    pub const fn token(self) -> CalculationToken {
        self.evaluation.token()
    }

    /// Authoritative-state generation captured by the token.
    pub const fn authoritative_generation(self) -> u64 {
        self.evaluation.authoritative_generation()
    }

    /// Controller step sequence captured by the token.
    pub const fn step_sequence(self) -> u64 {
        self.evaluation.step_sequence()
    }

    /// Initial or displaced-position evaluation phase.
    pub const fn phase(self) -> EvaluationPhase {
        self.evaluation.phase()
    }
}

/// Cloneable cooperative cancellation signal passed to a backend worker.
///
/// Setting this flag does not claim that an already running subprocess can be
/// stopped instantaneously. It does, however, make the completion unacceptable
/// to the runtime even if the worker later returns apparently valid output.
#[derive(Clone, Debug, Default)]
pub struct CancellationSignal {
    cancelled: Arc<AtomicBool>,
}

impl CancellationSignal {
    /// Creates an unset cancellation signal.
    pub fn new() -> Self {
        Self::default()
    }

    /// Requests cooperative cancellation.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// Whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Atomic flag in the form required by [`QuantumBackend`].
    pub fn atomic(&self) -> &AtomicBool {
        &self.cancelled
    }
}

/// Completion message sent by a backend worker.
///
/// Workers send this message even when cancellation was observed. The runtime,
/// not the worker, decides whether the completion is current, stale, cancelled,
/// or a real calculation failure.
#[derive(Clone, Debug)]
pub struct BackendJobCompletion {
    identity: BackendJobIdentity,
    cancellation_observed: bool,
    result: Result<SinglePointOutput, BackendError>,
}

impl BackendJobCompletion {
    /// Constructs a completion for the exact job identity.
    pub fn new(
        identity: BackendJobIdentity,
        cancellation_observed: bool,
        result: Result<SinglePointOutput, BackendError>,
    ) -> Self {
        Self {
            identity,
            cancellation_observed,
            result,
        }
    }

    /// Exact job identity supplied when the job was started.
    pub const fn identity(&self) -> BackendJobIdentity {
        self.identity
    }

    /// Whether the worker observed a set cancellation flag before reporting.
    pub const fn cancellation_observed(&self) -> bool {
        self.cancellation_observed
    }

    /// Backend output or calculation error.
    pub const fn result(&self) -> &Result<SinglePointOutput, BackendError> {
        &self.result
    }

    pub(crate) fn into_parts(
        self,
    ) -> (
        BackendJobIdentity,
        bool,
        Result<SinglePointOutput, BackendError>,
    ) {
        (self.identity, self.cancellation_observed, self.result)
    }
}

/// One executable job handed to a [`BackendJobExecutor`].
#[derive(Debug)]
pub struct BackendJobExecution {
    identity: BackendJobIdentity,
    request: SinglePointRequest,
    cancellation: CancellationSignal,
    completion_sender: Sender<BackendJobCompletion>,
}

impl BackendJobExecution {
    pub(crate) fn new(
        identity: BackendJobIdentity,
        request: SinglePointRequest,
        cancellation: CancellationSignal,
        completion_sender: Sender<BackendJobCompletion>,
    ) -> Self {
        Self {
            identity,
            request,
            cancellation,
            completion_sender,
        }
    }

    /// Exact job identity.
    pub const fn identity(&self) -> BackendJobIdentity {
        self.identity
    }

    /// Immutable single-point input for this phase.
    pub const fn request(&self) -> &SinglePointRequest {
        &self.request
    }

    /// Cooperative cancellation flag.
    pub const fn cancellation(&self) -> &CancellationSignal {
        &self.cancellation
    }

    /// Completion channel clone suitable for a custom executor.
    pub fn completion_sender(&self) -> Sender<BackendJobCompletion> {
        self.completion_sender.clone()
    }

    /// Decomposes the job into owned parts for an executor implementation.
    pub fn into_parts(
        self,
    ) -> (
        BackendJobIdentity,
        SinglePointRequest,
        CancellationSignal,
        Sender<BackendJobCompletion>,
    ) {
        (
            self.identity,
            self.request,
            self.cancellation,
            self.completion_sender,
        )
    }
}

/// Failure to create or schedule a backend worker.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("could not start backend worker job: {message}")]
pub struct BackendJobSpawnError {
    message: String,
}

impl BackendJobSpawnError {
    /// Constructs a spawn/scheduling error with a plain-language diagnostic.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Plain-language diagnostic.
    pub fn message(&self) -> &str {
        &self.message
    }
}

/// Object-safe execution boundary used by the runtime.
///
/// The production implementation is [`ThreadedQuantumBackendExecutor`]. Tests
/// can implement this trait to script exact completion ordering without
/// changing the pure orchestrator. Implementations must preserve the exact job
/// identity in the completion they eventually send.
pub trait BackendJobExecutor: Send + Sync {
    /// Starts or schedules one blocking backend calculation.
    ///
    /// Implementations normally return immediately. They may execute the job
    /// synchronously and enqueue its completion before returning, provided the
    /// exact identity and cancellation signal are preserved.
    fn start_job(&self, execution: BackendJobExecution) -> Result<(), BackendJobSpawnError>;
}

/// Thread-per-job executor for an object-safe [`QuantumBackend`].
///
/// The existing backend trait is already `Send + Sync` and object-safe, so the
/// production adapter is simply `Arc<dyn QuantumBackend>`. A separate executor
/// trait remains useful for deterministic tests and for future job scheduling.
/// Worker threads are detached after their [`std::thread::JoinHandle`] is
/// dropped; cancellation is cooperative and stale results are rejected by the
/// runtime even if a subprocess cannot stop instantly.
pub struct ThreadedQuantumBackendExecutor {
    backend: Arc<dyn QuantumBackend>,
}

impl ThreadedQuantumBackendExecutor {
    /// Creates a thread-per-job executor for one probed or configured backend.
    pub fn new(backend: Arc<dyn QuantumBackend>) -> Self {
        Self { backend }
    }

    /// Backend object used by workers.
    pub fn backend(&self) -> &Arc<dyn QuantumBackend> {
        &self.backend
    }
}

impl BackendJobExecutor for ThreadedQuantumBackendExecutor {
    fn start_job(&self, execution: BackendJobExecution) -> Result<(), BackendJobSpawnError> {
        let backend = Arc::clone(&self.backend);
        let (identity, request, cancellation, completion_sender) = execution.into_parts();
        let thread_name = format!("interactive-qc-backend-job-{}", identity.job_id().get());

        thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                // A backend panic is converted into an honest calculation
                // failure rather than silently leaving the logical controller
                // token pending forever. The panic hook still receives the
                // original panic diagnostic before unwinding reaches this point.
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    backend.calculate_single_point(&request, cancellation.atomic())
                }))
                .unwrap_or_else(|_| {
                    Err(BackendError::BackendFailed(
                        "backend worker panicked during single-point calculation".to_owned(),
                    ))
                });
                let completion =
                    BackendJobCompletion::new(identity, cancellation.is_cancelled(), result);
                // If the runtime has been dropped there is no listener left;
                // failure to send is then expected and harmless.
                let _ = completion_sender.send(completion);
            })
            .map(|_join_handle| ())
            .map_err(|error| BackendJobSpawnError::new(format!("OS thread spawn failed: {error}")))
    }
}

/// Input validation failure for a velocity-Verlet step calculation.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum StepInputError {
    /// The controller token and step object do not describe the same sequence.
    #[error(
        "calculation token step sequence {token_step_sequence} does not match step work sequence {step_sequence}"
    )]
    TokenStepMismatch {
        /// Sequence inside the token.
        token_step_sequence: u64,
        /// Sequence inside the step work item.
        step_sequence: u64,
    },
    /// The atom list contained a duplicate stable atom ID.
    #[error("step input contains duplicate atom ID {atom_id}")]
    DuplicateAtomId {
        /// Duplicated atom ID.
        atom_id: AtomId,
    },
    /// A mass was not positive and finite.
    #[error("invalid isotope mass {mass_u} u for atom {atom_id}; expected finite positive")]
    InvalidMass {
        /// Stable atom affected.
        atom_id: AtomId,
        /// Rejected mass in unified atomic mass units.
        mass_u: f64,
    },
    /// The total electronic state is not a mathematically valid input.
    #[error("invalid total electronic state for step input: {0}")]
    InvalidElectronicState(DomainError),
    /// Atom species, total electron count, and total charge are inconsistent.
    #[error(
        "inconsistent charge bookkeeping: nuclear charge {nuclear_charge_e}e, total electrons {total_electron_count}, supplied total charge {total_charge_e}e"
    )]
    InconsistentTotalCharge {
        /// Sum of atomic numbers in units of elementary charge.
        nuclear_charge_e: i128,
        /// Supplied total electron count.
        total_electron_count: u64,
        /// Supplied total charge in units of elementary charge.
        total_charge_e: i32,
    },
    /// A snapshot had an unexpected in-process schema version.
    #[error("calculation snapshot schema {actual} is unsupported; expected {expected}")]
    UnsupportedSnapshotSchema {
        /// Supported schema version.
        expected: u32,
        /// Supplied schema version.
        actual: u32,
    },
    /// Error while constructing the underlying immutable scene snapshot.
    #[error("could not construct backend calculation snapshot: {0}")]
    Snapshot(#[from] SnapshotError),
}

/// Immutable canonical input for one logical velocity-Verlet step.
///
/// Construction sorts atoms by stable [`AtomId`]. Consequently an input vector
/// supplied in a different order cannot change backend request ordering,
/// integrator input ordering, or final output ordering. Positions/velocities
/// are already validated finite domain values; masses, atom IDs, timestep
/// association, charge bookkeeping, and electronic-state validity are checked
/// here as well.
#[derive(Clone, Debug, PartialEq)]
pub struct VelocityVerletStepInput {
    schema_version: u32,
    token: CalculationToken,
    step: StepWork,
    atoms: Vec<BackendDynamicsAtom>,
    total_electron_count: u64,
    multiplicity: u32,
    total_charge_e: i32,
    solvation_environment: SolvationEnvironment,
}

impl VelocityVerletStepInput {
    /// Constructs a canonical step input.
    ///
    /// `atoms` may be in any order; the stored canonical order is ascending
    /// stable atom ID. `multiplicity` is the positive total multiplicity
    /// `M = 2S + 1` used by the backend input, not a per-fragment input value.
    pub fn new(
        token: CalculationToken,
        step: StepWork,
        atoms: Vec<BackendDynamicsAtom>,
        total_electron_count: u64,
        multiplicity: u32,
        total_charge_e: i32,
    ) -> Result<Self, StepInputError> {
        Self::new_with_solvation(
            token,
            step,
            atoms,
            total_electron_count,
            multiplicity,
            total_charge_e,
            SolvationEnvironment::GasPhase,
        )
    }

    /// Constructs a canonical step input with exact authoritative solvation.
    ///
    /// This reference runtime must never reset a solvated snapshot to gas
    /// phase merely because integration displaces only nuclear positions.
    pub fn new_with_solvation(
        token: CalculationToken,
        step: StepWork,
        atoms: Vec<BackendDynamicsAtom>,
        total_electron_count: u64,
        multiplicity: u32,
        total_charge_e: i32,
        solvation_environment: SolvationEnvironment,
    ) -> Result<Self, StepInputError> {
        if token.step_sequence() != step.sequence() {
            return Err(StepInputError::TokenStepMismatch {
                token_step_sequence: token.step_sequence(),
                step_sequence: step.sequence(),
            });
        }

        let multiplicity_value =
            Multiplicity::new(multiplicity).map_err(StepInputError::InvalidElectronicState)?;
        validate_multiplicity(total_electron_count, multiplicity_value)
            .map_err(StepInputError::InvalidElectronicState)?;

        let mut atoms = atoms;
        atoms.sort_by_key(BackendDynamicsAtom::atom_id);
        for pair in atoms.windows(2) {
            if pair[0].atom_id() == pair[1].atom_id() {
                return Err(StepInputError::DuplicateAtomId {
                    atom_id: pair[0].atom_id(),
                });
            }
        }
        for atom in &atoms {
            if !atom.mass_u().is_finite() || atom.mass_u() <= 0.0 {
                return Err(StepInputError::InvalidMass {
                    atom_id: atom.atom_id(),
                    mass_u: atom.mass_u(),
                });
            }
        }

        let nuclear_charge_e: i128 = atoms
            .iter()
            .map(|atom| i128::from(atom.atomic_number()))
            .sum();
        let implied_charge_e = nuclear_charge_e - i128::from(total_electron_count);
        if implied_charge_e != i128::from(total_charge_e) {
            return Err(StepInputError::InconsistentTotalCharge {
                nuclear_charge_e,
                total_electron_count,
                total_charge_e,
            });
        }

        Ok(Self {
            schema_version: CALCULATION_SNAPSHOT_VERSION,
            token,
            step,
            atoms,
            total_electron_count,
            multiplicity,
            total_charge_e,
            solvation_environment,
        })
    }

    /// Exact zero-atom bookkeeping input.
    ///
    /// No backend call is needed or made for this input. The electronic values
    /// are the only valid values for an authoritative empty scene and do not
    /// represent an electronic-structure prediction.
    pub fn empty(token: CalculationToken, step: StepWork) -> Result<Self, StepInputError> {
        Self::empty_with_solvation(token, step, SolvationEnvironment::GasPhase)
    }

    /// Exact zero-atom bookkeeping input preserving the scene's environment.
    pub fn empty_with_solvation(
        token: CalculationToken,
        step: StepWork,
        solvation_environment: SolvationEnvironment,
    ) -> Result<Self, StepInputError> {
        Self::new_with_solvation(token, step, Vec::new(), 0, 1, 0, solvation_environment)
    }

    /// Clones a versioned backend snapshot into runtime orchestration input.
    pub fn from_snapshot(snapshot: &CalculationSnapshot) -> Result<Self, StepInputError> {
        if snapshot.schema_version() != CALCULATION_SNAPSHOT_VERSION {
            return Err(StepInputError::UnsupportedSnapshotSchema {
                expected: CALCULATION_SNAPSHOT_VERSION,
                actual: snapshot.schema_version(),
            });
        }
        Self::new_with_solvation(
            snapshot.token(),
            snapshot.step(),
            snapshot.atoms().to_vec(),
            snapshot.total_electron_count(),
            snapshot.multiplicity(),
            snapshot.total_charge_e(),
            snapshot.solvation_environment(),
        )
    }

    /// Constructs runtime input from the authoritative scene and reference data.
    ///
    /// Unlike [`CalculationSnapshot::from_scene`], an empty scene is not an
    /// error here because zero-atom time bookkeeping does not require a
    /// quantum chemistry calculation.
    pub fn from_scene<L>(
        scene: &ChemicalScene,
        token: CalculationToken,
        step: StepWork,
        lookup: &L,
    ) -> Result<Self, StepInputError>
    where
        L: ElementSymbolLookup + IsotopeMassLookup,
    {
        if scene.atom_count() == 0 {
            return Self::empty_with_solvation(token, step, scene.solvation_environment());
        }
        let snapshot = CalculationSnapshot::from_scene(scene, token, step, lookup)?;
        Self::from_snapshot(&snapshot)
    }

    /// In-process snapshot schema version captured by this input.
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// Exact controller calculation token for the complete logical step.
    pub const fn token(&self) -> CalculationToken {
        self.token
    }

    /// Ordered fixed-step work item.
    pub const fn step(&self) -> StepWork {
        self.step
    }

    /// Authoritative generation captured by the token.
    pub const fn authoritative_generation(&self) -> u64 {
        self.token.authoritative_generation()
    }

    /// Canonical atoms in ascending stable atom ID order.
    pub fn atoms(&self) -> &[BackendDynamicsAtom] {
        &self.atoms
    }

    /// Number of atoms in the step input.
    pub fn atom_count(&self) -> usize {
        self.atoms.len()
    }

    /// Whether this is exact zero-atom bookkeeping.
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    /// Total electron count in the immutable input.
    pub const fn total_electron_count(&self) -> u64 {
        self.total_electron_count
    }

    /// Total spin multiplicity `M = 2S + 1`.
    pub const fn multiplicity(&self) -> u32 {
        self.multiplicity
    }

    /// Total charge in units of elementary charge.
    pub const fn total_charge_e(&self) -> i32 {
        self.total_charge_e
    }

    /// Exact solvation environment captured for both phase evaluations.
    pub const fn solvation_environment(&self) -> SolvationEnvironment {
        self.solvation_environment
    }

    /// Canonical stable atom IDs in deterministic output order.
    pub fn atom_ids(&self) -> Vec<AtomId> {
        self.atoms
            .iter()
            .map(BackendDynamicsAtom::atom_id)
            .collect()
    }

    /// Canonical integrator inputs in deterministic atom-ID order.
    pub fn integrator_inputs(&self) -> Vec<IntegratorAtomInput> {
        self.atoms
            .iter()
            .map(|atom| {
                IntegratorAtomInput::from_raw_parts(
                    atom.atom_id(),
                    atom.position(),
                    atom.velocity(),
                    atom.mass_u(),
                )
            })
            .collect()
    }

    fn geometry_atom_for_position(
        atom: &BackendDynamicsAtom,
        position: Position,
    ) -> BackendGeometryAtom {
        BackendGeometryAtom::new(
            atom.atom_id(),
            atom.atomic_number(),
            atom.geometry().element_symbol().to_owned(),
            position,
        )
    }

    fn initial_evaluation_request(&self) -> EvaluationRequest {
        let atoms = self
            .atoms
            .iter()
            .map(|atom| Self::geometry_atom_for_position(atom, atom.position()))
            .collect();
        EvaluationRequest::new(
            EvaluationMetadata::new(self.token, EvaluationPhase::Initial),
            self.step,
            SinglePointRequest::new_with_solvation(
                atoms,
                self.total_charge_e,
                self.multiplicity,
                self.solvation_environment,
            ),
        )
    }

    fn displaced_evaluation_request(
        &self,
        end_positions: &[IntegratedPosition],
    ) -> EvaluationRequest {
        let positions_by_atom: BTreeMap<AtomId, Position> = end_positions
            .iter()
            .map(|position| (position.atom_id(), position.position()))
            .collect();
        let atoms =
            self.atoms
                .iter()
                .map(|atom| {
                    let displaced = positions_by_atom.get(&atom.atom_id()).copied().expect(
                        "velocity_verlet_positions validated a complete keyed position batch",
                    );
                    Self::geometry_atom_for_position(atom, displaced)
                })
                .collect();
        EvaluationRequest::new(
            EvaluationMetadata::new(self.token, EvaluationPhase::Final),
            self.step,
            SinglePointRequest::new_with_solvation(
                atoms,
                self.total_charge_e,
                self.multiplicity,
                self.solvation_environment,
            ),
        )
    }
}

/// One deterministic backend evaluation required by the orchestrator.
#[derive(Clone, Debug, PartialEq)]
pub struct EvaluationRequest {
    metadata: EvaluationMetadata,
    step: StepWork,
    request: SinglePointRequest,
}

impl EvaluationRequest {
    fn new(metadata: EvaluationMetadata, step: StepWork, request: SinglePointRequest) -> Self {
        Self {
            metadata,
            step,
            request,
        }
    }

    /// Token/generation/step/phase metadata.
    pub const fn metadata(&self) -> EvaluationMetadata {
        self.metadata
    }

    /// Exact controller token.
    pub const fn token(&self) -> CalculationToken {
        self.metadata.token()
    }

    /// Step work being calculated.
    pub const fn step(&self) -> StepWork {
        self.step
    }

    /// Evaluation phase.
    pub const fn phase(&self) -> EvaluationPhase {
        self.metadata.phase()
    }

    /// Immutable backend input at the required positions.
    pub const fn request(&self) -> &SinglePointRequest {
        &self.request
    }
}

/// Summary of a validated and accepted phase output.
#[derive(Clone, Debug, PartialEq)]
pub struct AcceptedEvaluation {
    metadata: EvaluationMetadata,
    energy_hartree: f64,
    converged: bool,
    backend_version: Option<String>,
    method_name: String,
    method_version: Option<String>,
    force_count: usize,
}

impl AcceptedEvaluation {
    fn from_output(
        metadata: EvaluationMetadata,
        output: &SinglePointOutput,
        force_count: usize,
    ) -> Self {
        Self {
            metadata,
            energy_hartree: output.energy_hartree(),
            converged: output.converged(),
            backend_version: output.backend_version().map(str::to_owned),
            method_name: output.method_name().to_owned(),
            method_version: output.method_version().map(str::to_owned),
            force_count,
        }
    }

    /// Token/generation/step/phase metadata.
    pub const fn metadata(&self) -> EvaluationMetadata {
        self.metadata
    }

    /// Backend energy in hartree.
    pub const fn energy_hartree(&self) -> f64 {
        self.energy_hartree
    }

    /// Explicit backend convergence flag.
    pub const fn converged(&self) -> bool {
        self.converged
    }

    /// Backend version when supplied by the real backend.
    pub fn backend_version(&self) -> Option<&str> {
        self.backend_version.as_deref()
    }

    /// Method/provenance identifier.
    pub fn method_name(&self) -> &str {
        &self.method_name
    }

    /// Method implementation/parameter version when supplied.
    pub fn method_version(&self) -> Option<&str> {
        self.method_version.as_deref()
    }

    /// Number of keyed force vectors converted from the validated gradient.
    pub const fn force_count(&self) -> usize {
        self.force_count
    }
}

/// Publicly inspectable state of the pure orchestrator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OrchestratorStatus {
    /// No active or completed-uncommitted step is held.
    Idle,
    /// Waiting for `F0` at initial positions.
    AwaitingInitial {
        /// Exact controller token.
        token: CalculationToken,
        /// Step being calculated.
        step: StepWork,
        /// Authoritative-state generation.
        authoritative_generation: u64,
    },
    /// Waiting for `F1` at displaced positions.
    AwaitingFinal {
        /// Exact controller token.
        token: CalculationToken,
        /// Step being calculated.
        step: StepWork,
        /// Authoritative-state generation.
        authoritative_generation: u64,
    },
    /// Complete velocity-Verlet output is ready to be taken by integration.
    ReadyToCommit {
        /// Exact controller token.
        token: CalculationToken,
        /// Step being calculated.
        step: StepWork,
        /// Authoritative-state generation.
        authoritative_generation: u64,
    },
}

/// Result of starting a logical velocity-Verlet step in the pure orchestrator.
#[derive(Clone, Debug, PartialEq)]
pub enum BeginStepOutcome {
    /// A backend evaluation at initial positions is required.
    StartInitialEvaluation(EvaluationRequest),
    /// The input is exact zero-atom bookkeeping; no backend evaluation exists.
    ZeroAtomStepReady,
}

/// Result of accepting a valid current backend output.
#[derive(Clone, Debug, PartialEq)]
pub enum AcceptOutputOutcome {
    /// Initial output was accepted and a displaced-position evaluation is required.
    InitialAccepted {
        /// Summary of the accepted initial result.
        acceptance: AcceptedEvaluation,
        /// Final evaluation request at deterministic velocity-Verlet positions.
        final_evaluation: EvaluationRequest,
    },
    /// Final output was accepted and the complete logical step is ready.
    FinalAccepted {
        /// Summary of the accepted final result.
        acceptance: AcceptedEvaluation,
    },
}

/// Why a completion does not belong to the currently active evaluation.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum StaleCompletionKind {
    /// The orchestrator is idle.
    #[error("no active evaluation is waiting for a result")]
    NoActiveEvaluation,
    /// The logical step already finished and is waiting for commit handoff.
    #[error("step token {ready_token:?} is already ready; further backend output is stale")]
    StepAlreadyReady {
        /// Token of the ready step.
        ready_token: CalculationToken,
    },
    /// Generation mismatch. This is checked independently before whole-token comparison.
    #[error("authoritative generation mismatch: expected {expected}, supplied {supplied}")]
    GenerationMismatch {
        /// Generation expected by the active evaluation.
        expected: u64,
        /// Generation supplied by the completion.
        supplied: u64,
    },
    /// Step sequence mismatch.
    #[error("step sequence mismatch: expected {expected}, supplied {supplied}")]
    StepSequenceMismatch {
        /// Step sequence expected by the active evaluation.
        expected: u64,
        /// Step sequence supplied by the completion.
        supplied: u64,
    },
    /// Exact token mismatch, normally an old retry nonce.
    #[error("calculation token mismatch: expected {expected:?}, supplied {supplied:?}")]
    TokenMismatch {
        /// Token expected by the active evaluation.
        expected: CalculationToken,
        /// Token supplied by the completion.
        supplied: CalculationToken,
    },
    /// Correct token but wrong velocity-Verlet phase.
    #[error("evaluation phase mismatch: expected {expected}, supplied {supplied}")]
    PhaseMismatch {
        /// Phase expected by the orchestrator.
        expected: EvaluationPhase,
        /// Phase supplied by the completion.
        supplied: EvaluationPhase,
    },
}

/// Structured stale-result rejection.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("stale backend completion rejected: {kind}")]
pub struct StaleRejection {
    /// Metadata expected by the active step, when one exists.
    expected: Option<EvaluationMetadata>,
    /// Metadata supplied with the completion.
    supplied: EvaluationMetadata,
    /// Exact mismatch category.
    kind: StaleCompletionKind,
}

impl StaleRejection {
    fn new(
        expected: Option<EvaluationMetadata>,
        supplied: EvaluationMetadata,
        kind: StaleCompletionKind,
    ) -> Self {
        Self {
            expected,
            supplied,
            kind,
        }
    }

    /// Metadata expected by the active step, when one exists.
    pub const fn expected(&self) -> Option<EvaluationMetadata> {
        self.expected
    }

    /// Metadata supplied with the rejected completion.
    pub const fn supplied(&self) -> EvaluationMetadata {
        self.supplied
    }

    /// Exact stale category.
    pub const fn kind(&self) -> &StaleCompletionKind {
        &self.kind
    }
}

/// Failure category for one logical velocity-Verlet step.
#[derive(Clone, Debug, thiserror::Error)]
pub enum StepFailureKind {
    /// The backend calculation itself returned a non-cancellation error.
    #[error("backend calculation error: {0}")]
    Backend(BackendError),
    /// The backend returned malformed, inconsistent, wrongly shaped, or non-finite output.
    #[error("invalid backend output: {0}")]
    InvalidOutput(BackendError),
    /// The backend returned output explicitly marked as not converged.
    #[error(
        "backend output was explicitly marked non-converged; energy {energy_hartree} hartree was not used"
    )]
    NonConvergedOutput {
        /// Reported energy retained only for diagnostics; it is not integrated.
        energy_hartree: f64,
    },
    /// Conversion from Hartree/Bohr gradients to eV/Å forces failed.
    #[error("gradient-to-force conversion failed: {0}")]
    GradientConversion(GradientConversionError),
    /// Numerical-stability force validation failed.
    #[error("force validation failed: {0}")]
    ForceValidation(ForceValidationError),
    /// Velocity-Verlet validation or arithmetic failed.
    #[error("velocity-Verlet integration failed: {0}")]
    Integration(IntegrationError),
}

/// Complete structured failure of the active logical step.
#[derive(Clone, Debug, thiserror::Error)]
#[error(
    "velocity-Verlet step {} failed during {phase} evaluation for token {token:?}: {kind}",
    step.sequence()
)]
pub struct StepFailure {
    token: CalculationToken,
    step: StepWork,
    authoritative_generation: u64,
    phase: EvaluationPhase,
    #[source]
    kind: StepFailureKind,
}

impl StepFailure {
    fn new(input: &VelocityVerletStepInput, phase: EvaluationPhase, kind: StepFailureKind) -> Self {
        Self {
            token: input.token(),
            step: input.step(),
            authoritative_generation: input.authoritative_generation(),
            phase,
            kind,
        }
    }

    /// Exact controller token whose complete logical step failed.
    pub const fn token(&self) -> CalculationToken {
        self.token
    }

    /// Step work held by the controller for retry/recovery.
    pub const fn step(&self) -> StepWork {
        self.step
    }

    /// Authoritative generation of the failed attempt.
    pub const fn authoritative_generation(&self) -> u64 {
        self.authoritative_generation
    }

    /// Phase in which the failure occurred.
    pub const fn phase(&self) -> EvaluationPhase {
        self.phase
    }

    /// Detailed failure category.
    pub const fn kind(&self) -> &StepFailureKind {
        &self.kind
    }

    /// Best-effort mapping into the controller's backend-independent failure kind.
    ///
    /// This mapping is diagnostic only; the structured runtime failure remains
    /// more precise. Cancellation is deliberately absent because cancelled and
    /// stale results are not calculation failures.
    pub fn calculation_failure_kind(&self) -> CalculationFailureKind {
        match &self.kind {
            StepFailureKind::Backend(error) | StepFailureKind::InvalidOutput(error) => {
                match error {
                    BackendError::Unavailable(_) => CalculationFailureKind::BackendUnavailable,
                    BackendError::NonConverged(_) => CalculationFailureKind::ConvergenceFailed,
                    BackendError::InvalidOutput(_) => CalculationFailureKind::Other,
                    BackendError::Cancelled => CalculationFailureKind::Other,
                    BackendError::UnsupportedScene(_)
                    | BackendError::Process(_)
                    | BackendError::Timeout(_)
                    | BackendError::BackendFailed(_)
                    | BackendError::Adapter(_) => CalculationFailureKind::BackendFailed,
                }
            }
            StepFailureKind::NonConvergedOutput { .. } => CalculationFailureKind::ConvergenceFailed,
            StepFailureKind::GradientConversion(error) => match error {
                GradientConversionError::NonFiniteGradientComponent { .. }
                | GradientConversionError::NonFiniteConvertedForceComponent { .. } => {
                    CalculationFailureKind::NonFiniteForce
                }
                _ => CalculationFailureKind::ForceShapeMismatch,
            },
            StepFailureKind::ForceValidation(error) => match error {
                ForceValidationError::WrongLength { .. } => {
                    CalculationFailureKind::ForceShapeMismatch
                }
                ForceValidationError::NonFiniteComponent { .. } => {
                    CalculationFailureKind::NonFiniteForce
                }
            },
            StepFailureKind::Integration(_) => CalculationFailureKind::IntegrationUnstable,
        }
    }
}

/// Output acceptance failure, separating stale input from a real active-step failure.
#[derive(Clone, Debug, thiserror::Error)]
pub enum AcceptOutputError {
    /// The output did not match the active token/generation/step/phase.
    #[error(transparent)]
    Stale(StaleRejection),
    /// The output matched the active evaluation but could not be used.
    #[error(transparent)]
    Failed(StepFailure),
}

/// Errors when failing an active backend evaluation.
#[derive(Clone, Debug, thiserror::Error)]
pub enum FailEvaluationError {
    /// The failure did not match the active token/generation/step/phase.
    #[error(transparent)]
    Stale(StaleRejection),
    /// `BackendError::Cancelled` is lifecycle information, not a calculation failure.
    #[error(
        "cancelled backend results must be reported through cancellation handling, not failure handling"
    )]
    CancellationIsNotFailure,
}

/// Errors when explicitly cancelling active orchestration.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum CancelActiveStepError {
    /// There is no active initial/final evaluation to cancel.
    #[error("no active evaluation is waiting for cancellation")]
    NoActiveEvaluation,
    /// The step is already complete; use authoritative invalidation to discard ready work.
    #[error("the logical step is already ready and cannot be cancelled as backend work")]
    StepAlreadyReady,
}

/// Description of explicitly cancelled active backend work.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CancelledActiveStep {
    metadata: EvaluationMetadata,
    step: StepWork,
}

impl CancelledActiveStep {
    /// Metadata of the cancelled current evaluation.
    pub const fn metadata(&self) -> EvaluationMetadata {
        self.metadata
    }

    /// Logical step whose current evaluation was cancelled.
    pub const fn step(&self) -> StepWork {
        self.step
    }
}

/// Work discarded by an authoritative-edit invalidation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InvalidatedWork {
    /// No active or ready runtime work existed.
    None,
    /// A phase-scoped backend evaluation was active.
    ActiveEvaluation {
        /// Exact evaluation metadata.
        metadata: EvaluationMetadata,
        /// Logical step work.
        step: StepWork,
    },
    /// A fully integrated but not yet committed logical step was discarded.
    ReadyStep {
        /// Exact controller token.
        token: CalculationToken,
        /// Logical step work.
        step: StepWork,
        /// Generation captured by the ready work.
        authoritative_generation: u64,
    },
}

/// Pure orchestrator invalidation report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrchestratorInvalidation {
    new_authoritative_generation: u64,
    work: InvalidatedWork,
}

impl OrchestratorInvalidation {
    /// New authoritative generation supplied by controller/session invalidation.
    pub const fn new_authoritative_generation(&self) -> u64 {
        self.new_authoritative_generation
    }

    /// Work discarded by the invalidation.
    pub const fn work(&self) -> InvalidatedWork {
        self.work
    }
}

/// Errors when taking the one-shot completion handoff.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum TakeReadyStepError {
    /// No complete step is ready.
    #[error("no complete velocity-Verlet step is ready")]
    NotReady,
    /// The runtime/orchestrator is mirroring paused playback.
    #[error("result commit handoff is paused; the ready step is retained")]
    ResultCommitsPaused,
}

/// Error when beginning a step in the pure orchestrator.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum BeginStepError {
    /// Another logical step is active or a completed step has not been taken.
    #[error("cannot begin a velocity-Verlet step while orchestrator state is {status:?}")]
    AlreadyActive {
        /// Current orchestrator status.
        status: OrchestratorStatus,
    },
}

/// Complete immutable output of one logical velocity-Verlet step.
///
/// Backend outputs are retained exactly as validated runtime evidence. For a
/// nonzero-atom step both are `Some`; for exact zero-atom bookkeeping both are
/// `None`, because no backend ran. Accessors for energies/convergence/provenance
/// therefore return `Option` rather than inventing zero or success values.
#[derive(Clone, Debug, PartialEq)]
pub struct VelocityVerletCompletion {
    token: CalculationToken,
    step: StepWork,
    authoritative_generation: u64,
    atom_ids: Vec<AtomId>,
    states: BTreeMap<AtomId, IntegratedAtomState>,
    end_positions: Vec<IntegratedPosition>,
    initial_forces: Vec<KeyedForce>,
    final_forces: Vec<KeyedForce>,
    initial_validated_forces: ValidatedForceBatch,
    final_validated_forces: ValidatedForceBatch,
    initial_output: Option<SinglePointOutput>,
    final_output: Option<SinglePointOutput>,
}

impl VelocityVerletCompletion {
    #[allow(clippy::too_many_arguments)]
    fn new(
        token: CalculationToken,
        step: StepWork,
        authoritative_generation: u64,
        atom_ids: Vec<AtomId>,
        states: BTreeMap<AtomId, IntegratedAtomState>,
        end_positions: Vec<IntegratedPosition>,
        initial_forces: Vec<KeyedForce>,
        final_forces: Vec<KeyedForce>,
        initial_validated_forces: ValidatedForceBatch,
        final_validated_forces: ValidatedForceBatch,
        initial_output: Option<SinglePointOutput>,
        final_output: Option<SinglePointOutput>,
    ) -> Self {
        Self {
            token,
            step,
            authoritative_generation,
            atom_ids,
            states,
            end_positions,
            initial_forces,
            final_forces,
            initial_validated_forces,
            final_validated_forces,
            initial_output,
            final_output,
        }
    }

    /// Exact controller token for this complete logical step.
    pub const fn token(&self) -> CalculationToken {
        self.token
    }

    /// Ordered fixed-step work item.
    pub const fn step(&self) -> StepWork {
        self.step
    }

    /// Authoritative generation captured by the token.
    pub const fn authoritative_generation(&self) -> u64 {
        self.authoritative_generation
    }

    /// Canonical atom IDs in ascending stable-ID order.
    pub fn atom_ids(&self) -> &[AtomId] {
        &self.atom_ids
    }

    /// AtomID-keyed final integrator states in deterministic ascending-ID order.
    ///
    /// The value retains the integrator's own output type so session integration
    /// can consume the exact validated states without reconstructing or
    /// fabricating them through a public raw kinematic-state constructor.
    pub fn kinematic_states(&self) -> &BTreeMap<AtomId, IntegratedAtomState> {
        &self.states
    }

    /// Final integrator states copied in ascending stable atom ID order.
    pub fn kinematic_states_in_atom_id_order(&self) -> Vec<IntegratedAtomState> {
        self.states.values().copied().collect()
    }

    /// Consumes the completion and returns final integrator states in ascending stable atom ID order.
    pub fn into_kinematic_states_in_atom_id_order(self) -> Vec<IntegratedAtomState> {
        self.states.into_values().collect()
    }

    /// End positions `x1` produced by the genuine velocity-Verlet position phase.
    pub fn end_positions(&self) -> &[IntegratedPosition] {
        &self.end_positions
    }

    /// Initial keyed forces `F0` in canonical atom-ID order.
    pub fn initial_forces(&self) -> &[KeyedForce] {
        &self.initial_forces
    }

    /// Final keyed forces `F1` in canonical atom-ID order.
    pub fn final_forces(&self) -> &[KeyedForce] {
        &self.final_forces
    }

    /// Initial force rows as an immutable validated batch, canonical atom-ID order.
    pub const fn initial_validated_forces(&self) -> &ValidatedForceBatch {
        &self.initial_validated_forces
    }

    /// Final force rows as an immutable validated batch, canonical atom-ID order.
    pub const fn final_validated_forces(&self) -> &ValidatedForceBatch {
        &self.final_validated_forces
    }

    /// Raw validated initial backend output, or `None` for zero atoms.
    pub fn initial_output(&self) -> Option<&SinglePointOutput> {
        self.initial_output.as_ref()
    }

    /// Raw validated final backend output, or `None` for zero atoms.
    pub fn final_output(&self) -> Option<&SinglePointOutput> {
        self.final_output.as_ref()
    }

    /// Raw validated output for a phase, or `None` for zero atoms.
    pub fn output_for_phase(&self, phase: EvaluationPhase) -> Option<&SinglePointOutput> {
        match phase {
            EvaluationPhase::Initial => self.initial_output(),
            EvaluationPhase::Final => self.final_output(),
        }
    }

    /// Energy for a phase in hartree, or `None` when no backend ran.
    pub fn energy_hartree(&self, phase: EvaluationPhase) -> Option<f64> {
        self.output_for_phase(phase)
            .map(SinglePointOutput::energy_hartree)
    }

    /// Explicit convergence evidence for a phase, or `None` when no backend ran.
    pub fn converged(&self, phase: EvaluationPhase) -> Option<bool> {
        self.output_for_phase(phase)
            .map(SinglePointOutput::converged)
    }
}

#[derive(Clone, Debug)]
struct CompletedPhase {
    output: SinglePointOutput,
    forces: Vec<KeyedForce>,
    validated_forces: ValidatedForceBatch,
}

#[derive(Clone, Debug)]
struct AwaitingInitialState {
    input: VelocityVerletStepInput,
    metadata: EvaluationMetadata,
}

#[derive(Clone, Debug)]
struct AwaitingFinalState {
    input: VelocityVerletStepInput,
    metadata: EvaluationMetadata,
    initial: CompletedPhase,
    end_positions: Vec<IntegratedPosition>,
}

#[derive(Clone, Debug)]
enum OrchestratorState {
    Idle,
    AwaitingInitial(AwaitingInitialState),
    AwaitingFinal(AwaitingFinalState),
    Ready(Box<VelocityVerletCompletion>),
}

/// Pure deterministic state machine for one logical two-phase velocity-Verlet step.
///
/// This type performs no threads, channels, scene mutation, controller
/// mutation, or time bookkeeping. It can therefore be tested exhaustively and
/// reused by non-threaded drivers. `result_commits_paused` is only a defensive
/// handoff gate mirroring controller playback; it does not replace the
/// controller's own authoritative pause/commit rules.
#[derive(Clone, Debug)]
pub struct VelocityVerletOrchestrator {
    state: OrchestratorState,
    result_commits_paused: bool,
}

impl Default for VelocityVerletOrchestrator {
    fn default() -> Self {
        Self::new()
    }
}

impl VelocityVerletOrchestrator {
    /// Creates an idle orchestrator with result handoff unpaused.
    pub fn new() -> Self {
        Self {
            state: OrchestratorState::Idle,
            result_commits_paused: false,
        }
    }

    /// Current publicly inspectable state.
    pub fn status(&self) -> OrchestratorStatus {
        match &self.state {
            OrchestratorState::Idle => OrchestratorStatus::Idle,
            OrchestratorState::AwaitingInitial(state) => OrchestratorStatus::AwaitingInitial {
                token: state.input.token(),
                step: state.input.step(),
                authoritative_generation: state.input.authoritative_generation(),
            },
            OrchestratorState::AwaitingFinal(state) => OrchestratorStatus::AwaitingFinal {
                token: state.input.token(),
                step: state.input.step(),
                authoritative_generation: state.input.authoritative_generation(),
            },
            OrchestratorState::Ready(completion) => OrchestratorStatus::ReadyToCommit {
                token: completion.token(),
                step: completion.step(),
                authoritative_generation: completion.authoritative_generation(),
            },
        }
    }

    /// Whether taking a ready completion is currently paused.
    ///
    /// This gate mirrors playback and is intentionally not authoritative
    /// playback state. Integration should set it paused exactly while the
    /// controller is in `PlaybackState::Paused`, and unpaused for `Running` or
    /// `SingleStep` so single stepping remains possible.
    pub const fn result_commits_paused(&self) -> bool {
        self.result_commits_paused
    }

    /// Sets the defensive ready-step handoff gate.
    pub fn set_result_commits_paused(&mut self, paused: bool) {
        self.result_commits_paused = paused;
    }

    /// Pauses only the one-shot ready-step handoff, not backend execution.
    pub fn pause_result_commits(&mut self) {
        self.set_result_commits_paused(true);
    }

    /// Resumes the one-shot ready-step handoff.
    pub fn resume_result_commits(&mut self) {
        self.set_result_commits_paused(false);
    }

    /// Begins one logical velocity-Verlet step.
    ///
    /// A nonzero input produces the initial-position backend request. An empty
    /// input is integrated exactly as an empty batch, uses no backend, and
    /// becomes ready without energy/convergence/provenance fabrication.
    pub fn begin_step(
        &mut self,
        input: VelocityVerletStepInput,
    ) -> Result<BeginStepOutcome, BeginStepError> {
        if !matches!(self.state, OrchestratorState::Idle) {
            return Err(BeginStepError::AlreadyActive {
                status: self.status(),
            });
        }

        if input.is_empty() {
            let completion = Self::empty_completion(&input);
            self.state = OrchestratorState::Ready(Box::new(completion));
            return Ok(BeginStepOutcome::ZeroAtomStepReady);
        }

        let request = input.initial_evaluation_request();
        self.state = OrchestratorState::AwaitingInitial(AwaitingInitialState {
            input,
            metadata: request.metadata(),
        });
        Ok(BeginStepOutcome::StartInitialEvaluation(request))
    }

    fn empty_completion(input: &VelocityVerletStepInput) -> VelocityVerletCompletion {
        let atoms = input.integrator_inputs();
        let empty_forces: Vec<KeyedForce> = Vec::new();
        let end_positions = velocity_verlet_positions(
            &atoms,
            input.step().timestep().as_femtoseconds(),
            &empty_forces,
        )
        .expect("the integrator explicitly defines empty atom/force batches as valid");
        let integrated = velocity_verlet_finish(
            &atoms,
            input.step().timestep().as_femtoseconds(),
            &empty_forces,
            &end_positions,
            &empty_forces,
        )
        .expect("the integrator explicitly defines empty atom/force batches as valid");
        debug_assert!(integrated.is_empty());
        let validated = ValidatedForceBatch::from_cartesian_components(&[], 0)
            .expect("an empty force batch is valid for zero atoms");

        VelocityVerletCompletion::new(
            input.token(),
            input.step(),
            input.authoritative_generation(),
            input.atom_ids(),
            BTreeMap::new(),
            end_positions,
            Vec::new(),
            Vec::new(),
            validated.clone(),
            validated,
            None,
            None,
        )
    }

    /// Immutable ready completion, if one is currently held.
    ///
    /// This is an inspection accessor. Integration must use
    /// [`Self::take_ready_step`] exactly once for the authoritative handoff.
    pub fn ready_step(&self) -> Option<&VelocityVerletCompletion> {
        match &self.state {
            OrchestratorState::Ready(completion) => Some(completion),
            _ => None,
        }
    }

    /// Takes the ready completion as a one-shot integration handoff.
    ///
    /// If the defensive pause gate is set, the completion remains stored and
    /// [`TakeReadyStepError::ResultCommitsPaused`] is returned. This mirrors
    /// the controller rule that paused playback retains ready work but does not
    /// commit it. Authoritative invalidation discards the held completion.
    pub fn take_ready_step(&mut self) -> Result<VelocityVerletCompletion, TakeReadyStepError> {
        if !matches!(self.state, OrchestratorState::Ready(_)) {
            return Err(TakeReadyStepError::NotReady);
        }
        if self.result_commits_paused {
            return Err(TakeReadyStepError::ResultCommitsPaused);
        }
        match std::mem::replace(&mut self.state, OrchestratorState::Idle) {
            OrchestratorState::Ready(completion) => Ok(*completion),
            other => {
                self.state = other;
                Err(TakeReadyStepError::NotReady)
            }
        }
    }

    fn expected_evaluation(&self) -> Option<EvaluationMetadata> {
        match &self.state {
            OrchestratorState::AwaitingInitial(state) => Some(state.metadata),
            OrchestratorState::AwaitingFinal(state) => Some(state.metadata),
            _ => None,
        }
    }

    fn validate_supplied_metadata(
        &self,
        supplied: EvaluationMetadata,
    ) -> Result<(), StaleRejection> {
        let expected = match (&self.state, self.expected_evaluation()) {
            (OrchestratorState::Idle, _) => {
                return Err(StaleRejection::new(
                    None,
                    supplied,
                    StaleCompletionKind::NoActiveEvaluation,
                ));
            }
            (OrchestratorState::Ready(completion), _) => {
                return Err(StaleRejection::new(
                    None,
                    supplied,
                    StaleCompletionKind::StepAlreadyReady {
                        ready_token: completion.token(),
                    },
                ));
            }
            (_, Some(expected)) => expected,
            (_, None) => {
                return Err(StaleRejection::new(
                    None,
                    supplied,
                    StaleCompletionKind::NoActiveEvaluation,
                ));
            }
        };

        if supplied.authoritative_generation() != expected.authoritative_generation() {
            return Err(StaleRejection::new(
                Some(expected),
                supplied,
                StaleCompletionKind::GenerationMismatch {
                    expected: expected.authoritative_generation(),
                    supplied: supplied.authoritative_generation(),
                },
            ));
        }
        if supplied.step_sequence() != expected.step_sequence() {
            return Err(StaleRejection::new(
                Some(expected),
                supplied,
                StaleCompletionKind::StepSequenceMismatch {
                    expected: expected.step_sequence(),
                    supplied: supplied.step_sequence(),
                },
            ));
        }
        if supplied.token() != expected.token() {
            return Err(StaleRejection::new(
                Some(expected),
                supplied,
                StaleCompletionKind::TokenMismatch {
                    expected: expected.token(),
                    supplied: supplied.token(),
                },
            ));
        }
        if supplied.phase() != expected.phase() {
            return Err(StaleRejection::new(
                Some(expected),
                supplied,
                StaleCompletionKind::PhaseMismatch {
                    expected: expected.phase(),
                    supplied: supplied.phase(),
                },
            ));
        }
        Ok(())
    }

    fn validate_and_convert_output(
        input: &VelocityVerletStepInput,
        phase: EvaluationPhase,
        output: &SinglePointOutput,
    ) -> Result<CompletedPhase, StepFailureKind> {
        output
            .validate_for_atom_count(input.atom_count())
            .map_err(StepFailureKind::InvalidOutput)?;
        if !output.converged() {
            return Err(StepFailureKind::NonConvergedOutput {
                energy_hartree: output.energy_hartree(),
            });
        }

        // Backend output rows are positional with respect to the exact request
        // constructed by this orchestrator. Keying each row by its request atom
        // is therefore not an ordering guess; it is the documented backend
        // boundary. The keyed converter then treats the canonical expected-ID
        // list as authoritative for output order, independent of any keyed
        // batch ordering used internally or by tests.
        let keyed_gradients: Vec<KeyedGradient> = input
            .atoms()
            .iter()
            .zip(output.gradient_hartree_per_bohr().iter())
            .map(|(atom, gradient)| KeyedGradient::new(atom.atom_id(), *gradient))
            .collect();
        let expected_atom_ids = input.atom_ids();
        let forces = keyed_gradients_hartree_per_bohr_to_forces_ev_per_angstrom(
            &expected_atom_ids,
            &keyed_gradients,
        )
        .map_err(StepFailureKind::GradientConversion)?;
        let force_rows: Vec<[f64; 3]> = forces
            .iter()
            .map(|force| force.force_ev_per_angstrom())
            .collect();
        let validated_forces =
            ValidatedForceBatch::from_cartesian_components(&force_rows, input.atom_count())
                .map_err(StepFailureKind::ForceValidation)?;

        debug_assert_eq!(
            forces.len(),
            input.atom_count(),
            "phase {phase} force count"
        );
        Ok(CompletedPhase {
            output: output.clone(),
            forces,
            validated_forces,
        })
    }

    fn process_initial_output(
        active: AwaitingInitialState,
        output: &SinglePointOutput,
    ) -> Result<(AwaitingFinalState, EvaluationRequest, AcceptedEvaluation), StepFailure> {
        let metadata = active.metadata;
        let input = active.input;
        let initial = Self::validate_and_convert_output(&input, EvaluationPhase::Initial, output)
            .map_err(|kind| StepFailure::new(&input, EvaluationPhase::Initial, kind))?;
        let acceptance = AcceptedEvaluation::from_output(metadata, output, initial.forces.len());
        let integrator_atoms = input.integrator_inputs();
        let end_positions = velocity_verlet_positions(
            &integrator_atoms,
            input.step().timestep().as_femtoseconds(),
            &initial.forces,
        )
        .map_err(|error| {
            StepFailure::new(
                &input,
                EvaluationPhase::Initial,
                StepFailureKind::Integration(error),
            )
        })?;
        let final_evaluation = input.displaced_evaluation_request(&end_positions);
        let final_metadata = final_evaluation.metadata();

        Ok((
            AwaitingFinalState {
                input,
                metadata: final_metadata,
                initial,
                end_positions,
            },
            final_evaluation,
            acceptance,
        ))
    }

    fn process_final_output(
        active: AwaitingFinalState,
        output: &SinglePointOutput,
    ) -> Result<(VelocityVerletCompletion, AcceptedEvaluation), StepFailure> {
        let metadata = active.metadata;
        let input = active.input;
        let final_phase = Self::validate_and_convert_output(&input, EvaluationPhase::Final, output)
            .map_err(|kind| StepFailure::new(&input, EvaluationPhase::Final, kind))?;
        let acceptance =
            AcceptedEvaluation::from_output(metadata, output, final_phase.forces.len());
        let integrator_atoms = input.integrator_inputs();
        let integrated = velocity_verlet_finish(
            &integrator_atoms,
            input.step().timestep().as_femtoseconds(),
            &active.initial.forces,
            &active.end_positions,
            &final_phase.forces,
        )
        .map_err(|error| {
            StepFailure::new(
                &input,
                EvaluationPhase::Final,
                StepFailureKind::Integration(error),
            )
        })?;

        let mut states = BTreeMap::new();
        for state in integrated {
            states.insert(state.atom_id(), state);
        }
        debug_assert_eq!(
            states.len(),
            input.atom_count(),
            "integrator validates complete unique atom IDs"
        );

        let completion = VelocityVerletCompletion::new(
            input.token(),
            input.step(),
            input.authoritative_generation(),
            input.atom_ids(),
            states,
            active.end_positions,
            active.initial.forces.clone(),
            final_phase.forces.clone(),
            active.initial.validated_forces.clone(),
            final_phase.validated_forces.clone(),
            Some(active.initial.output),
            Some(final_phase.output),
        );
        Ok((completion, acceptance))
    }

    /// Accepts a validated-shape candidate output for the current phase.
    ///
    /// The method first checks exact generation, step sequence, token, and
    /// phase. A mismatch is [`AcceptOutputError::Stale`] and never changes the
    /// active state. A matching but unusable output is
    /// [`AcceptOutputError::Failed`] and clears the orchestrator to idle so a
    /// controller-mediated retry can mint a fresh nonce.
    pub fn accept_backend_output(
        &mut self,
        supplied: EvaluationMetadata,
        output: &SinglePointOutput,
    ) -> Result<AcceptOutputOutcome, AcceptOutputError> {
        self.validate_supplied_metadata(supplied)
            .map_err(AcceptOutputError::Stale)?;
        let state = std::mem::replace(&mut self.state, OrchestratorState::Idle);

        match (supplied.phase(), state) {
            (EvaluationPhase::Initial, OrchestratorState::AwaitingInitial(active)) => {
                match Self::process_initial_output(active, output) {
                    Ok((next_state, final_evaluation, acceptance)) => {
                        self.state = OrchestratorState::AwaitingFinal(next_state);
                        Ok(AcceptOutputOutcome::InitialAccepted {
                            acceptance,
                            final_evaluation,
                        })
                    }
                    Err(failure) => Err(AcceptOutputError::Failed(failure)),
                }
            }
            (EvaluationPhase::Final, OrchestratorState::AwaitingFinal(active)) => {
                match Self::process_final_output(active, output) {
                    Ok((completion, acceptance)) => {
                        self.state = OrchestratorState::Ready(Box::new(completion));
                        Ok(AcceptOutputOutcome::FinalAccepted { acceptance })
                    }
                    Err(failure) => Err(AcceptOutputError::Failed(failure)),
                }
            }
            (_, other) => {
                // validate_supplied_metadata establishes exact phase/state
                // agreement before the state is taken. Restoring makes this
                // impossible branch explicit without silently dropping work.
                self.state = other;
                unreachable!("validated evaluation metadata disagreed with orchestrator state")
            }
        }
    }

    /// Converts a current non-cancellation backend error into a structured step failure.
    ///
    /// A mismatch returns [`FailEvaluationError::Stale`]. Cancellation must be
    /// handled through cancellation/invalidation paths and is rejected here so
    /// lifecycle state cannot be misreported as a chemistry/backend failure.
    pub fn fail_backend_evaluation(
        &mut self,
        supplied: EvaluationMetadata,
        error: BackendError,
    ) -> Result<StepFailure, FailEvaluationError> {
        if matches!(error, BackendError::Cancelled) {
            return Err(FailEvaluationError::CancellationIsNotFailure);
        }
        self.validate_supplied_metadata(supplied)
            .map_err(FailEvaluationError::Stale)?;
        let state = std::mem::replace(&mut self.state, OrchestratorState::Idle);

        let input = match (supplied.phase(), state) {
            (EvaluationPhase::Initial, OrchestratorState::AwaitingInitial(active)) => active.input,
            (EvaluationPhase::Final, OrchestratorState::AwaitingFinal(active)) => active.input,
            (_, other) => {
                self.state = other;
                unreachable!("validated evaluation metadata disagreed with orchestrator state")
            }
        };
        Ok(StepFailure::new(
            &input,
            supplied.phase(),
            StepFailureKind::Backend(error),
        ))
    }

    /// Explicitly cancels the active phase-scoped evaluation.
    ///
    /// The logical step input is discarded by this orchestrator; the controller
    /// decides whether the same ordered step is retried. Retrying uses a newly
    /// minted controller nonce, so a late completion with the cancelled token
    /// is stale even when its step sequence is unchanged.
    pub fn cancel_active_step(&mut self) -> Result<CancelledActiveStep, CancelActiveStepError> {
        let state = std::mem::replace(&mut self.state, OrchestratorState::Idle);
        match state {
            OrchestratorState::AwaitingInitial(active) => Ok(CancelledActiveStep {
                metadata: active.metadata,
                step: active.input.step(),
            }),
            OrchestratorState::AwaitingFinal(active) => Ok(CancelledActiveStep {
                metadata: active.metadata,
                step: active.input.step(),
            }),
            OrchestratorState::Ready(completion) => {
                self.state = OrchestratorState::Ready(completion);
                Err(CancelActiveStepError::StepAlreadyReady)
            }
            OrchestratorState::Idle => Err(CancelActiveStepError::NoActiveEvaluation),
        }
    }

    /// Invalidates active or ready work after an authoritative edit.
    ///
    /// The runtime/orchestrator does not own generations and therefore does not
    /// increment them. `new_authoritative_generation` must come from the
    /// controller/session invalidation report. Calling this method always
    /// clears runtime work, even if the supplied generation is accidentally the
    /// same as the old one; exact generation ownership remains the controller's
    /// responsibility.
    pub fn invalidate_for_authoritative_edit(
        &mut self,
        new_authoritative_generation: u64,
    ) -> OrchestratorInvalidation {
        let state = std::mem::replace(&mut self.state, OrchestratorState::Idle);
        let work = match state {
            OrchestratorState::Idle => InvalidatedWork::None,
            OrchestratorState::AwaitingInitial(active) => InvalidatedWork::ActiveEvaluation {
                metadata: active.metadata,
                step: active.input.step(),
            },
            OrchestratorState::AwaitingFinal(active) => InvalidatedWork::ActiveEvaluation {
                metadata: active.metadata,
                step: active.input.step(),
            },
            OrchestratorState::Ready(completion) => InvalidatedWork::ReadyStep {
                token: completion.token(),
                step: completion.step(),
                authoritative_generation: completion.authoritative_generation(),
            },
        };
        OrchestratorInvalidation {
            new_authoritative_generation,
            work,
        }
    }

    /// Applies the generation supplied by an authoritative controller invalidation report.
    pub fn apply_authoritative_edit_invalidation(
        &mut self,
        invalidation: &AuthoritativeEditInvalidation,
    ) -> OrchestratorInvalidation {
        self.invalidate_for_authoritative_edit(invalidation.new_authoritative_generation())
    }
}

/// Why a job was explicitly cancellation-signalled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CancellationCause {
    /// The logical active step was explicitly cancelled, normally for controller retry/cancel.
    ExplicitCancellation,
    /// Authoritative inputs changed and the generation advanced.
    AuthoritativeEdit {
        /// New generation supplied by the controller/session report.
        new_authoritative_generation: u64,
    },
    /// A cancellation flag was set outside the runtime's normal methods.
    ExternalSignal,
}

/// Runtime-level reason for discarding a completion without accepting it.
#[derive(Clone, Debug)]
pub enum StaleCompletionReason {
    /// No outstanding worker record exists for this job ID.
    UnknownJob,
    /// The job ID exists, but the completion's token/generation/step/phase differs
    /// from the record created at job start.
    JobIdentityMismatch {
        /// Identity recorded when the job was started.
        recorded: BackendJobIdentity,
    },
    /// The pure orchestrator rejected token/generation/step/phase identity.
    OrchestratorRejected(StaleRejection),
}

/// Runtime invalidation report emitted inside [`RuntimeEvent`].
#[derive(Clone, Debug)]
pub struct RuntimeInvalidationReport {
    orchestrator: OrchestratorInvalidation,
    signalled_jobs: Vec<BackendJobIdentity>,
}

impl RuntimeInvalidationReport {
    /// Pure orchestrator invalidation detail.
    pub const fn orchestrator(&self) -> OrchestratorInvalidation {
        self.orchestrator
    }

    /// Outstanding worker jobs whose cancellation flags were newly set.
    pub fn signalled_jobs(&self) -> &[BackendJobIdentity] {
        &self.signalled_jobs
    }
}

/// Events emitted by runtime entry points and polling.
///
/// `StepReady` carries an immutable copy for diagnostics/provenance. The
/// authoritative one-shot handoff must still be performed with
/// [`BackendRuntime::take_ready_step`]; session mutation and controller commit
/// are deliberately outside this module.
#[derive(Clone, Debug)]
pub enum RuntimeEvent {
    /// A backend job was successfully scheduled.
    JobStarted {
        /// Exact runtime job identity.
        identity: BackendJobIdentity,
        /// Exact immutable request handed to the backend worker.
        request: SinglePointRequest,
    },
    /// Initial output was validated, converted, and used for the position phase.
    InitialEvaluationAccepted {
        /// Identity of the completed initial job.
        identity: BackendJobIdentity,
        /// Summary of the accepted output.
        acceptance: AcceptedEvaluation,
        /// Exact validated backend output/provenance.
        output: SinglePointOutput,
    },
    /// Final output was accepted and velocity-Verlet integration is complete.
    StepReady {
        /// Complete immutable step output, including final integrated states.
        completion: VelocityVerletCompletion,
        /// Whether the defensive commit handoff gate was paused when this event was produced.
        result_commits_paused: bool,
    },
    /// A current calculation or integration operation failed.
    StepFailed {
        /// Structured failure detail. Cancelled/stale results never use this variant.
        failure: StepFailure,
    },
    /// Cancellation was explicitly signalled to an outstanding worker.
    CancellationSignalled {
        /// Job being asked to stop cooperatively.
        identity: BackendJobIdentity,
        /// Why cancellation was requested.
        cause: CancellationCause,
    },
    /// A cancellation-signalled worker completion arrived and was discarded.
    CancelledCompletionDiscarded {
        /// Job completion that was not accepted.
        identity: BackendJobIdentity,
        /// Why cancellation was requested.
        cause: CancellationCause,
    },
    /// A worker reported `BackendError::Cancelled` even though the runtime had
    /// not signalled cancellation. The output is not accepted and this is not
    /// misreported as a backend calculation failure. Integration should treat
    /// this as an adapter contract problem and explicitly recover/cancel the
    /// controller-level attempt.
    BackendReportedCancellation {
        /// Job that reported cancellation.
        identity: BackendJobIdentity,
    },
    /// A stale or otherwise non-current completion was discarded.
    StaleCompletionDiscarded {
        /// Identity carried by the completion.
        identity: BackendJobIdentity,
        /// Structured reason it was not accepted.
        reason: StaleCompletionReason,
    },
    /// Authoritative input invalidation discarded runtime work.
    AuthoritativeEditInvalidated {
        /// Runtime invalidation detail.
        report: RuntimeInvalidationReport,
    },
}

/// Errors returned when starting a step in the asynchronous runtime.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum StartStepError {
    /// The pure orchestrator cannot accept another step yet.
    #[error(transparent)]
    Orchestrator(#[from] BeginStepError),
}

#[derive(Debug)]
struct JobRecord {
    identity: BackendJobIdentity,
    cancellation: CancellationSignal,
    cancellation_cause: Option<CancellationCause>,
}

/// Asynchronous runtime combining worker execution with the pure orchestrator.
///
/// Polling is nonblocking and UI-independent. The runtime accepts at most one
/// logical controller step at a time, matching the controller's oldest-step
/// lifecycle. Internally that logical step can have two sequential backend jobs.
/// Cancelled old workers may overlap with a retry, but their exact job IDs,
/// phases, tokens, generations, and cancellation flags prevent acceptance.
pub struct BackendRuntime {
    executor: Arc<dyn BackendJobExecutor>,
    orchestrator: VelocityVerletOrchestrator,
    completion_sender: Sender<BackendJobCompletion>,
    completion_receiver: Mutex<Receiver<BackendJobCompletion>>,
    next_job_id: u64,
    jobs: BTreeMap<BackendJobId, JobRecord>,
}

impl BackendRuntime {
    /// Creates a runtime using thread-per-job execution of an object-safe quantum backend.
    pub fn new(backend: Arc<dyn QuantumBackend>) -> Self {
        Self::with_executor(Arc::new(ThreadedQuantumBackendExecutor::new(backend)))
    }

    /// Creates a runtime using a custom object-safe executor.
    pub fn with_executor(executor: Arc<dyn BackendJobExecutor>) -> Self {
        let (completion_sender, completion_receiver) = channel();
        Self {
            executor,
            orchestrator: VelocityVerletOrchestrator::new(),
            completion_sender,
            completion_receiver: Mutex::new(completion_receiver),
            next_job_id: 1,
            jobs: BTreeMap::new(),
        }
    }

    /// Immutable pure orchestrator for status inspection.
    pub const fn orchestrator(&self) -> &VelocityVerletOrchestrator {
        &self.orchestrator
    }

    /// Current pure orchestrator status.
    pub fn orchestrator_status(&self) -> OrchestratorStatus {
        self.orchestrator.status()
    }

    /// Number of worker jobs whose completions have not yet been processed.
    /// Cancellation-signalled workers are included until their late completion arrives.
    pub fn outstanding_job_count(&self) -> usize {
        self.jobs.len()
    }

    /// Exact identities of outstanding worker jobs in ascending job-ID order.
    pub fn outstanding_job_identities(&self) -> Vec<BackendJobIdentity> {
        self.jobs.values().map(|job| job.identity).collect()
    }

    /// Clone of the cooperative cancellation signal for an outstanding job.
    ///
    /// Normal integration should use [`Self::cancel_active_step`] or
    /// [`Self::invalidate_for_authoritative_edit`] rather than cancelling this
    /// handle directly. The handle is exposed for executor diagnostics and
    /// controlled shutdown. Once it is set, any later completion carrying that
    /// job identity is discarded even if the worker cannot stop instantly.
    pub fn cancellation_signal_for_job(&self, job_id: BackendJobId) -> Option<CancellationSignal> {
        self.jobs.get(&job_id).map(|job| job.cancellation.clone())
    }

    /// Starts one logical velocity-Verlet step.
    ///
    /// For nonzero input this schedules the initial evaluation. For zero atoms
    /// it emits `StepReady` immediately without any backend job or fabricated
    /// scientific output.
    pub fn start_step(
        &mut self,
        input: VelocityVerletStepInput,
    ) -> Result<Vec<RuntimeEvent>, StartStepError> {
        let outcome = self.orchestrator.begin_step(input)?;
        let mut events = Vec::new();
        match outcome {
            BeginStepOutcome::StartInitialEvaluation(evaluation) => {
                self.start_evaluation(evaluation, &mut events);
            }
            BeginStepOutcome::ZeroAtomStepReady => {
                let completion = self
                    .orchestrator
                    .ready_step()
                    .expect("zero-atom begin installs a ready completion")
                    .clone();
                events.push(RuntimeEvent::StepReady {
                    completion,
                    result_commits_paused: self.orchestrator.result_commits_paused(),
                });
            }
        }
        Ok(events)
    }

    /// Drains all currently available worker completions without blocking.
    ///
    /// This is the intended Bevy/frame-loop integration point.
    pub fn poll(&mut self) -> Vec<RuntimeEvent> {
        let mut completions = Vec::new();
        {
            let receiver = self
                .completion_receiver
                .lock()
                .expect("backend completion receiver mutex is not poisoned");
            while let Ok(completion) = receiver.try_recv() {
                completions.push(completion);
            }
        }

        let mut events = Vec::new();
        for completion in completions {
            self.process_completion(completion, &mut events);
        }
        events
    }

    /// Explicitly cancels the active phase-scoped evaluation.
    ///
    /// The worker may continue briefly, but its cancellation flag is set before
    /// this method returns and any later result is discarded. The controller
    /// remains responsible for retrying and minting a fresh nonce.
    pub fn cancel_active_step(&mut self) -> Result<Vec<RuntimeEvent>, CancelActiveStepError> {
        let cancelled = self.orchestrator.cancel_active_step()?;
        let metadata = cancelled.metadata();
        let mut events = Vec::new();
        for job in self.jobs.values_mut() {
            if job.cancellation_cause.is_none()
                && job.identity.token() == metadata.token()
                && job.identity.phase() == metadata.phase()
            {
                job.cancellation.cancel();
                job.cancellation_cause = Some(CancellationCause::ExplicitCancellation);
                events.push(RuntimeEvent::CancellationSignalled {
                    identity: job.identity,
                    cause: CancellationCause::ExplicitCancellation,
                });
            }
        }
        Ok(events)
    }

    /// Invalidates active or ready runtime work after authoritative inputs changed.
    pub fn invalidate_for_authoritative_edit(
        &mut self,
        new_authoritative_generation: u64,
    ) -> Vec<RuntimeEvent> {
        let orchestrator_invalidation = self
            .orchestrator
            .invalidate_for_authoritative_edit(new_authoritative_generation);
        let cause = CancellationCause::AuthoritativeEdit {
            new_authoritative_generation,
        };
        let mut signalled_jobs = Vec::new();
        let mut events = Vec::new();
        for job in self.jobs.values_mut() {
            if job.cancellation_cause.is_none() {
                job.cancellation.cancel();
                job.cancellation_cause = Some(cause);
                signalled_jobs.push(job.identity);
                events.push(RuntimeEvent::CancellationSignalled {
                    identity: job.identity,
                    cause,
                });
            }
        }
        events.push(RuntimeEvent::AuthoritativeEditInvalidated {
            report: RuntimeInvalidationReport {
                orchestrator: orchestrator_invalidation,
                signalled_jobs,
            },
        });
        events
    }

    /// Applies the generation from a controller/session authoritative-edit report.
    pub fn apply_authoritative_edit_invalidation(
        &mut self,
        invalidation: &AuthoritativeEditInvalidation,
    ) -> Vec<RuntimeEvent> {
        self.invalidate_for_authoritative_edit(invalidation.new_authoritative_generation())
    }

    /// Sets the defensive ready-step handoff gate.
    ///
    /// Integration should mirror `PlaybackState::Paused` here. This does not
    /// stop backend work already running and does not replace controller pause.
    pub fn set_result_commits_paused(&mut self, paused: bool) {
        self.orchestrator.set_result_commits_paused(paused);
    }

    /// Pauses only the one-shot ready-step handoff.
    pub fn pause_result_commits(&mut self) {
        self.orchestrator.pause_result_commits();
    }

    /// Resumes the one-shot ready-step handoff.
    pub fn resume_result_commits(&mut self) {
        self.orchestrator.resume_result_commits();
    }

    /// Whether taking ready output is currently paused.
    pub const fn result_commits_paused(&self) -> bool {
        self.orchestrator.result_commits_paused()
    }

    /// Immutable ready completion inspection accessor.
    pub fn ready_step(&self) -> Option<&VelocityVerletCompletion> {
        self.orchestrator.ready_step()
    }

    /// Takes the one-shot completion handoff if not paused.
    pub fn take_ready_step(&mut self) -> Result<VelocityVerletCompletion, TakeReadyStepError> {
        self.orchestrator.take_ready_step()
    }

    fn mint_job_id(&mut self) -> BackendJobId {
        let id = BackendJobId::new(self.next_job_id);
        self.next_job_id = self
            .next_job_id
            .checked_add(1)
            .expect("backend job ID overflow");
        id
    }

    fn start_evaluation(&mut self, evaluation: EvaluationRequest, events: &mut Vec<RuntimeEvent>) {
        let job_id = self.mint_job_id();
        let identity = BackendJobIdentity::new(job_id, evaluation.token(), evaluation.phase());
        let cancellation = CancellationSignal::new();
        self.jobs.insert(
            job_id,
            JobRecord {
                identity,
                cancellation: cancellation.clone(),
                cancellation_cause: None,
            },
        );

        let execution = BackendJobExecution::new(
            identity,
            evaluation.request().clone(),
            cancellation,
            self.completion_sender.clone(),
        );
        match self.executor.start_job(execution) {
            Ok(()) => events.push(RuntimeEvent::JobStarted {
                identity,
                request: evaluation.request().clone(),
            }),
            Err(error) => {
                self.jobs.remove(&job_id);
                let backend_error = BackendError::Process(format!(
                    "could not start {} worker job {}: {}",
                    identity.phase(),
                    identity.job_id().get(),
                    error.message()
                ));
                match self
                    .orchestrator
                    .fail_backend_evaluation(evaluation.metadata(), backend_error)
                {
                    Ok(failure) => events.push(RuntimeEvent::StepFailed { failure }),
                    Err(_) => events.push(RuntimeEvent::StaleCompletionDiscarded {
                        identity,
                        reason: StaleCompletionReason::UnknownJob,
                    }),
                }
            }
        }
    }

    fn process_completion(
        &mut self,
        completion: BackendJobCompletion,
        events: &mut Vec<RuntimeEvent>,
    ) {
        let (identity, cancellation_observed, result) = completion.into_parts();
        let Some(job) = self.jobs.get(&identity.job_id()) else {
            events.push(RuntimeEvent::StaleCompletionDiscarded {
                identity,
                reason: StaleCompletionReason::UnknownJob,
            });
            return;
        };
        if job.identity != identity {
            events.push(RuntimeEvent::StaleCompletionDiscarded {
                identity,
                reason: StaleCompletionReason::JobIdentityMismatch {
                    recorded: job.identity,
                },
            });
            return;
        }

        let cancellation_cause = job.cancellation_cause.or(
            if cancellation_observed || job.cancellation.is_cancelled() {
                Some(CancellationCause::ExternalSignal)
            } else {
                None
            },
        );
        if let Some(cause) = cancellation_cause {
            self.jobs.remove(&identity.job_id());
            events.push(RuntimeEvent::CancelledCompletionDiscarded { identity, cause });
            return;
        }

        if matches!(result, Err(BackendError::Cancelled)) {
            self.jobs.remove(&identity.job_id());
            events.push(RuntimeEvent::BackendReportedCancellation { identity });
            return;
        }

        self.jobs.remove(&identity.job_id());
        match result {
            Err(error) => {
                match self
                    .orchestrator
                    .fail_backend_evaluation(identity.evaluation(), error)
                {
                    Ok(failure) => events.push(RuntimeEvent::StepFailed { failure }),
                    Err(FailEvaluationError::Stale(rejection)) => {
                        events.push(RuntimeEvent::StaleCompletionDiscarded {
                            identity,
                            reason: StaleCompletionReason::OrchestratorRejected(rejection),
                        });
                    }
                    Err(FailEvaluationError::CancellationIsNotFailure) => {
                        // The explicit Cancelled branch above is exhaustive in
                        // practice. Keep a defensive stale event rather than
                        // misclassifying cancellation as chemistry failure.
                        events.push(RuntimeEvent::BackendReportedCancellation { identity });
                    }
                }
            }
            Ok(output) => {
                match self
                    .orchestrator
                    .accept_backend_output(identity.evaluation(), &output)
                {
                    Ok(AcceptOutputOutcome::InitialAccepted {
                        acceptance,
                        final_evaluation,
                    }) => {
                        events.push(RuntimeEvent::InitialEvaluationAccepted {
                            identity,
                            acceptance,
                            output,
                        });
                        self.start_evaluation(final_evaluation, events);
                    }
                    Ok(AcceptOutputOutcome::FinalAccepted { acceptance: _ }) => {
                        let completion = self
                            .orchestrator
                            .ready_step()
                            .expect("accepting a final output installs a ready completion")
                            .clone();
                        events.push(RuntimeEvent::StepReady {
                            completion,
                            result_commits_paused: self.orchestrator.result_commits_paused(),
                        });
                    }
                    Err(AcceptOutputError::Stale(rejection)) => {
                        events.push(RuntimeEvent::StaleCompletionDiscarded {
                            identity,
                            reason: StaleCompletionReason::OrchestratorRejected(rejection),
                        });
                    }
                    Err(AcceptOutputError::Failed(failure)) => {
                        events.push(RuntimeEvent::StepFailed { failure });
                    }
                }
            }
        }
    }
}

impl Drop for BackendRuntime {
    fn drop(&mut self) {
        for job in self.jobs.values() {
            job.cancellation.cancel();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{BackendDescriptor, BackendKind};
    use crate::domain::{AtomSpec, DomainCommand, MultiplicitySelection, NuclearSpecies, Velocity};
    use crate::simulation::{IntegratedAtomState, SimulationController};
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    fn atom_id(raw: u64) -> AtomId {
        AtomId::new(raw).expect("test atom IDs are nonzero")
    }

    fn hydrogen_atom(
        raw_id: u64,
        position: [f64; 3],
        velocity: [f64; 3],
        mass_u: f64,
    ) -> BackendDynamicsAtom {
        let geometry = BackendGeometryAtom::new(
            atom_id(raw_id),
            1,
            "H",
            Position::new(position[0], position[1], position[2])
                .expect("test positions are finite"),
        );
        BackendDynamicsAtom::new(
            geometry,
            0,
            Velocity::new(velocity[0], velocity[1], velocity[2])
                .expect("test velocities are finite"),
            mass_u,
        )
    }

    fn two_hydrogen_atoms() -> Vec<BackendDynamicsAtom> {
        vec![
            hydrogen_atom(1, [0.0, 0.0, 0.0], [0.010, -0.020, 0.030], 1.0078250319),
            hydrogen_atom(2, [0.74, 0.10, -0.20], [-0.015, 0.005, 0.025], 1.0078250319),
        ]
    }

    fn mint_token_and_step() -> (SimulationController, CalculationToken, StepWork) {
        let mut controller = SimulationController::new();
        controller.pause();
        let step = controller
            .request_single_step()
            .expect("paused controller can mint one step");
        let token = controller
            .begin_next_calculation()
            .expect("single-step playback permits calculation");
        (controller, token, step)
    }

    fn input_for_atoms(
        token: CalculationToken,
        step: StepWork,
        atoms: Vec<BackendDynamicsAtom>,
    ) -> VelocityVerletStepInput {
        let electron_count = atoms.len() as u64;
        let multiplicity = if electron_count % 2 == 0 { 1 } else { 2 };
        VelocityVerletStepInput::new(token, step, atoms, electron_count, multiplicity, 0)
            .expect("neutral hydrogen test input is consistent")
    }

    fn two_atom_input(token: CalculationToken, step: StepWork) -> VelocityVerletStepInput {
        input_for_atoms(token, step, two_hydrogen_atoms())
    }

    fn output_with_convergence(
        energy_hartree: f64,
        gradients: Vec<[f64; 3]>,
        converged: bool,
    ) -> SinglePointOutput {
        SinglePointOutput::new(
            energy_hartree,
            gradients,
            None,
            converged,
            Some("scripted-backend-1".to_owned()),
            "scripted fake backend",
            Some("test-v1".to_owned()),
            vec!["scripted test output; not a production chemistry claim".to_owned()],
        )
    }

    fn output(energy_hartree: f64, gradients: Vec<[f64; 3]>) -> SinglePointOutput {
        output_with_convergence(energy_hartree, gradients, true)
    }

    fn initial_gradients() -> Vec<[f64; 3]> {
        vec![[0.010, -0.020, 0.030], [-0.040, 0.050, 0.010]]
    }

    fn final_gradients() -> Vec<[f64; 3]> {
        vec![[0.015, -0.025, 0.035], [-0.030, 0.040, 0.020]]
    }

    fn keyed_forces(input: &VelocityVerletStepInput, gradients: &[[f64; 3]]) -> Vec<KeyedForce> {
        let keyed_gradients: Vec<KeyedGradient> = input
            .atoms()
            .iter()
            .zip(gradients.iter())
            .map(|(atom, gradient)| KeyedGradient::new(atom.atom_id(), *gradient))
            .collect();
        keyed_gradients_hartree_per_bohr_to_forces_ev_per_angstrom(
            &input.atom_ids(),
            &keyed_gradients,
        )
        .expect("test gradients convert to finite forces")
    }

    fn begin_orchestrator(
        input: VelocityVerletStepInput,
    ) -> (VelocityVerletOrchestrator, EvaluationRequest) {
        let mut orchestrator = VelocityVerletOrchestrator::new();
        let evaluation = match orchestrator.begin_step(input).expect("step begins") {
            BeginStepOutcome::StartInitialEvaluation(evaluation) => evaluation,
            BeginStepOutcome::ZeroAtomStepReady => panic!("nonempty test input must use a backend"),
        };
        (orchestrator, evaluation)
    }

    fn accept_initial(
        orchestrator: &mut VelocityVerletOrchestrator,
        evaluation: &EvaluationRequest,
    ) -> EvaluationRequest {
        let initial_output = output(-1.10, initial_gradients());
        match orchestrator
            .accept_backend_output(evaluation.metadata(), &initial_output)
            .expect("initial output is accepted")
        {
            AcceptOutputOutcome::InitialAccepted {
                final_evaluation, ..
            } => final_evaluation,
            AcceptOutputOutcome::FinalAccepted { .. } => {
                panic!("initial output cannot complete velocity Verlet")
            }
        }
    }

    fn complete_orchestrator(
        input: VelocityVerletStepInput,
    ) -> (VelocityVerletOrchestrator, VelocityVerletCompletion) {
        let (mut orchestrator, initial_evaluation) = begin_orchestrator(input);
        let final_evaluation = accept_initial(&mut orchestrator, &initial_evaluation);
        let final_output = output(-1.20, final_gradients());
        match orchestrator
            .accept_backend_output(final_evaluation.metadata(), &final_output)
            .expect("final output is accepted")
        {
            AcceptOutputOutcome::FinalAccepted { .. } => {}
            AcceptOutputOutcome::InitialAccepted { .. } => {
                panic!("final output cannot produce another initial acceptance")
            }
        }
        let completion = orchestrator
            .take_ready_step()
            .expect("completed step can be taken while unpaused");
        (orchestrator, completion)
    }

    fn assert_same_integrated_state(actual: IntegratedAtomState, expected: IntegratedAtomState) {
        assert_eq!(actual, expected);
    }

    #[test]
    fn input_is_canonical_and_displaced_request_matches_position_phase() {
        let (_controller, token, step) = mint_token_and_step();
        let mut reversed = two_hydrogen_atoms();
        reversed.reverse();
        let input = input_for_atoms(token, step, reversed);
        assert_eq!(
            input
                .atoms()
                .iter()
                .map(BackendDynamicsAtom::atom_id)
                .collect::<Vec<_>>(),
            vec![atom_id(1), atom_id(2)],
            "runtime input canonicalizes atom ordering by stable ID"
        );

        let (mut orchestrator, initial_evaluation) = begin_orchestrator(input.clone());
        assert_eq!(initial_evaluation.phase(), EvaluationPhase::Initial);
        assert_eq!(initial_evaluation.token(), token);
        assert_eq!(
            initial_evaluation
                .request()
                .atoms()
                .iter()
                .map(BackendGeometryAtom::atom_id)
                .collect::<Vec<_>>(),
            vec![atom_id(1), atom_id(2)]
        );
        assert_eq!(
            initial_evaluation.request().atoms()[0].position(),
            input.atoms()[0].position()
        );
        assert_eq!(
            initial_evaluation.request().atoms()[1].position(),
            input.atoms()[1].position()
        );

        let final_evaluation = accept_initial(&mut orchestrator, &initial_evaluation);
        assert_eq!(final_evaluation.phase(), EvaluationPhase::Final);
        assert_eq!(final_evaluation.token(), token);

        let initial_forces = keyed_forces(&input, &initial_gradients());
        let expected_positions = velocity_verlet_positions(
            &input.integrator_inputs(),
            step.timestep().as_femtoseconds(),
            &initial_forces,
        )
        .expect("position phase succeeds");
        assert_eq!(final_evaluation.request().atoms().len(), 2);
        for (geometry, expected) in final_evaluation
            .request()
            .atoms()
            .iter()
            .zip(expected_positions.iter())
        {
            assert_eq!(geometry.atom_id(), expected.atom_id());
            assert_eq!(geometry.position(), expected.position());
            assert_ne!(
                geometry.position(),
                input
                    .atoms()
                    .iter()
                    .find(|atom| atom.atom_id() == geometry.atom_id())
                    .expect("same atom exists in input")
                    .position(),
                "final request must use displaced x1 positions, not x0"
            );
        }
    }

    #[test]
    fn final_acceptance_finishes_keyed_states_and_preserves_evidence() {
        let (_controller, token, step) = mint_token_and_step();
        let input = two_atom_input(token, step);
        let (_orchestrator, completion) = complete_orchestrator(input.clone());

        assert_eq!(completion.token(), token);
        assert_eq!(completion.step(), step);
        assert_eq!(completion.authoritative_generation(), 0);
        assert_eq!(completion.atom_ids(), &[atom_id(1), atom_id(2)]);
        assert_eq!(
            completion
                .kinematic_states()
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            vec![atom_id(1), atom_id(2)]
        );

        let initial_forces = keyed_forces(&input, &initial_gradients());
        let end_positions = velocity_verlet_positions(
            &input.integrator_inputs(),
            step.timestep().as_femtoseconds(),
            &initial_forces,
        )
        .unwrap();
        let final_forces = keyed_forces(&input, &final_gradients());
        let expected_states = velocity_verlet_finish(
            &input.integrator_inputs(),
            step.timestep().as_femtoseconds(),
            &initial_forces,
            &end_positions,
            &final_forces,
        )
        .unwrap();
        let actual_states = completion.kinematic_states_in_atom_id_order();
        assert_eq!(actual_states.len(), expected_states.len());
        for (actual, expected) in actual_states.iter().copied().zip(expected_states) {
            assert_same_integrated_state(actual, expected);
        }

        assert_eq!(
            completion.energy_hartree(EvaluationPhase::Initial),
            Some(-1.10)
        );
        assert_eq!(
            completion.energy_hartree(EvaluationPhase::Final),
            Some(-1.20)
        );
        assert_eq!(completion.converged(EvaluationPhase::Initial), Some(true));
        assert_eq!(completion.converged(EvaluationPhase::Final), Some(true));
        assert_eq!(
            completion
                .initial_output()
                .expect("initial output")
                .method_name(),
            "scripted fake backend"
        );
        assert_eq!(
            completion
                .final_output()
                .expect("final output")
                .backend_version(),
            Some("scripted-backend-1")
        );
        assert!(
            completion
                .initial_output()
                .unwrap()
                .bond_order_matrix()
                .is_none()
        );
        assert!(
            completion
                .final_output()
                .unwrap()
                .bond_order_matrix()
                .is_none()
        );
        assert_eq!(completion.initial_validated_forces().len(), 2);
        assert_eq!(completion.final_validated_forces().len(), 2);
        assert_eq!(
            completion
                .initial_forces()
                .iter()
                .map(|force| force.atom_id())
                .collect::<Vec<_>>(),
            vec![atom_id(1), atom_id(2)]
        );
        assert_eq!(
            completion
                .final_forces()
                .iter()
                .map(|force| force.atom_id())
                .collect::<Vec<_>>(),
            vec![atom_id(1), atom_id(2)]
        );
    }

    #[test]
    fn input_atom_order_does_not_affect_deterministic_output_order() {
        let (_controller, token, step) = mint_token_and_step();
        let forward_input = two_atom_input(token, step);
        let mut reversed_atoms = two_hydrogen_atoms();
        reversed_atoms.reverse();
        let reversed_input = input_for_atoms(token, step, reversed_atoms);

        let (_forward_orchestrator, forward_completion) = complete_orchestrator(forward_input);
        let (_reversed_orchestrator, reversed_completion) = complete_orchestrator(reversed_input);

        assert_eq!(
            forward_completion.kinematic_states_in_atom_id_order(),
            reversed_completion.kinematic_states_in_atom_id_order()
        );
        assert_eq!(
            forward_completion.atom_ids(),
            reversed_completion.atom_ids()
        );
        assert_eq!(
            forward_completion.final_forces(),
            reversed_completion.final_forces()
        );
    }

    #[test]
    fn retry_nonce_token_mismatch_is_stale_and_current_attempt_survives() {
        let (mut controller, first_token, step) = mint_token_and_step();
        controller
            .cancel_calculation(first_token)
            .expect("controller cancels first attempt");
        let second_token = controller
            .begin_next_calculation()
            .expect("controller mints a retry nonce");
        assert_eq!(second_token.step_sequence(), first_token.step_sequence());
        assert_ne!(second_token, first_token);
        assert_ne!(second_token.nonce(), first_token.nonce());

        let first_input = two_atom_input(first_token, step);
        let (mut orchestrator, first_evaluation) = begin_orchestrator(first_input);
        orchestrator
            .cancel_active_step()
            .expect("first runtime attempt can be cancelled");

        let second_input = two_atom_input(second_token, step);
        let second_outcome = orchestrator.begin_step(second_input).unwrap();
        assert!(matches!(
            second_outcome,
            BeginStepOutcome::StartInitialEvaluation(_)
        ));

        let stale_output = output(-1.0, initial_gradients());
        let error = orchestrator
            .accept_backend_output(first_evaluation.metadata(), &stale_output)
            .expect_err("old retry nonce must be stale");
        match error {
            AcceptOutputError::Stale(rejection) => {
                assert!(matches!(
                    rejection.kind(),
                    StaleCompletionKind::TokenMismatch { .. }
                ));
            }
            AcceptOutputError::Failed(failure) => {
                panic!("stale retry output must not become a step failure: {failure}")
            }
        }
        assert!(matches!(
            orchestrator.status(),
            OrchestratorStatus::AwaitingInitial { token, .. } if token == second_token
        ));
    }

    #[test]
    fn generation_mismatch_is_rejected_as_stale_before_acceptance() {
        let (mut controller, old_token, step) = mint_token_and_step();
        let invalidation = controller.invalidate_calculation_for_authoritative_edit();
        assert_eq!(invalidation.new_authoritative_generation(), 1);
        let new_token = controller
            .begin_next_calculation()
            .expect("new generation can mint a new calculation");
        assert_eq!(new_token.authoritative_generation(), 1);

        let input = two_atom_input(old_token, step);
        let (mut orchestrator, old_evaluation) = begin_orchestrator(input);
        assert_eq!(old_evaluation.metadata().authoritative_generation(), 0);

        let wrong_generation_metadata =
            EvaluationMetadata::new(new_token, EvaluationPhase::Initial);
        let error = orchestrator
            .accept_backend_output(
                wrong_generation_metadata,
                &output(-1.0, initial_gradients()),
            )
            .expect_err("wrong generation is stale");
        match error {
            AcceptOutputError::Stale(rejection) => {
                assert!(matches!(
                    rejection.kind(),
                    StaleCompletionKind::GenerationMismatch {
                        expected: 0,
                        supplied: 1
                    }
                ));
            }
            AcceptOutputError::Failed(failure) => {
                panic!("generation mismatch must not fail the active step: {failure}")
            }
        }
        assert!(matches!(
            orchestrator.status(),
            OrchestratorStatus::AwaitingInitial { token, .. } if token == old_token
        ));
    }

    #[test]
    fn cancellation_is_explicit_and_late_output_is_stale() {
        let (_controller, token, step) = mint_token_and_step();
        let input = two_atom_input(token, step);
        let (mut orchestrator, evaluation) = begin_orchestrator(input);
        let cancelled = orchestrator.cancel_active_step().unwrap();
        assert_eq!(cancelled.metadata(), evaluation.metadata());
        assert_eq!(orchestrator.status(), OrchestratorStatus::Idle);

        let error = orchestrator
            .accept_backend_output(evaluation.metadata(), &output(-1.0, initial_gradients()))
            .expect_err("cancelled output cannot be accepted");
        match error {
            AcceptOutputError::Stale(rejection) => {
                assert_eq!(rejection.kind(), &StaleCompletionKind::NoActiveEvaluation)
            }
            AcceptOutputError::Failed(failure) => {
                panic!("cancelled output must not become a backend failure: {failure}")
            }
        }
        assert!(orchestrator.ready_step().is_none());
    }

    #[test]
    fn pause_holds_completed_result_until_result_commits_resume() {
        let (_controller, token, step) = mint_token_and_step();
        let input = two_atom_input(token, step);
        let (mut orchestrator, initial_evaluation) = begin_orchestrator(input);
        orchestrator.pause_result_commits();
        let final_evaluation = accept_initial(&mut orchestrator, &initial_evaluation);
        let final_output = output(-1.2, final_gradients());
        orchestrator
            .accept_backend_output(final_evaluation.metadata(), &final_output)
            .expect("final output can be accepted while handoff is paused");

        assert!(orchestrator.ready_step().is_some());
        assert_eq!(
            orchestrator.take_ready_step(),
            Err(TakeReadyStepError::ResultCommitsPaused)
        );
        assert!(
            orchestrator.ready_step().is_some(),
            "paused take must retain the ready completion"
        );

        orchestrator.resume_result_commits();
        let completion = orchestrator.take_ready_step().unwrap();
        assert_eq!(completion.token(), token);
        assert_eq!(orchestrator.status(), OrchestratorStatus::Idle);
    }

    #[test]
    fn backend_failure_is_distinct_from_cancellation_and_stale_results() {
        let (_controller, token, step) = mint_token_and_step();
        let input = two_atom_input(token, step);
        let (mut orchestrator, evaluation) = begin_orchestrator(input);

        let cancelled_error =
            orchestrator.fail_backend_evaluation(evaluation.metadata(), BackendError::Cancelled);
        assert!(matches!(
            cancelled_error,
            Err(FailEvaluationError::CancellationIsNotFailure)
        ));
        assert!(matches!(
            orchestrator.status(),
            OrchestratorStatus::AwaitingInitial { .. }
        ));

        let failure = orchestrator
            .fail_backend_evaluation(
                evaluation.metadata(),
                BackendError::Process("scripted process failure".to_owned()),
            )
            .expect("current backend error becomes a calculation failure");
        assert_eq!(failure.phase(), EvaluationPhase::Initial);
        assert!(matches!(
            failure.kind(),
            StepFailureKind::Backend(BackendError::Process(_))
        ));
        assert_eq!(
            failure.calculation_failure_kind(),
            CalculationFailureKind::BackendFailed
        );
        assert_eq!(orchestrator.status(), OrchestratorStatus::Idle);

        let stale_failure = orchestrator.fail_backend_evaluation(
            evaluation.metadata(),
            BackendError::Process("late duplicate".to_owned()),
        );
        assert!(matches!(stale_failure, Err(FailEvaluationError::Stale(_))));
    }

    #[test]
    fn malformed_output_fails_active_step_without_partial_integration() {
        for malformed in [
            output(-1.0, vec![[0.1, 0.0, 0.0]]),
            output_with_convergence(f64::NAN, vec![[0.1, 0.0, 0.0], [0.1, 0.0, 0.0]], true),
            output(-1.0, vec![[0.1, f64::INFINITY, 0.0], [0.1, 0.0, 0.0]]),
            SinglePointOutput::new(
                -1.0,
                initial_gradients(),
                Some(vec![vec![0.0]]),
                true,
                None,
                "scripted fake backend",
                None,
                Vec::new(),
            ),
        ] {
            let (_controller, token, step) = mint_token_and_step();
            let input = two_atom_input(token, step);
            let (mut orchestrator, evaluation) = begin_orchestrator(input);
            let error = orchestrator
                .accept_backend_output(evaluation.metadata(), &malformed)
                .expect_err("malformed output fails the matching step");
            match error {
                AcceptOutputError::Failed(failure) => {
                    assert!(matches!(
                        failure.kind(),
                        StepFailureKind::InvalidOutput(BackendError::InvalidOutput(_))
                    ));
                    assert_eq!(orchestrator.status(), OrchestratorStatus::Idle);
                    assert!(orchestrator.ready_step().is_none());
                }
                AcceptOutputError::Stale(rejection) => {
                    panic!("matching malformed output is not stale: {rejection}")
                }
            }
        }
    }

    #[test]
    fn explicit_nonconverged_output_is_not_integrated() {
        let (_controller, token, step) = mint_token_and_step();
        let input = two_atom_input(token, step);
        let (mut orchestrator, evaluation) = begin_orchestrator(input);
        let nonconverged = output_with_convergence(-1.0, initial_gradients(), false);
        let error = orchestrator
            .accept_backend_output(evaluation.metadata(), &nonconverged)
            .expect_err("explicit nonconvergence is a failure");
        match error {
            AcceptOutputError::Failed(failure) => {
                assert!(matches!(
                    failure.kind(),
                    StepFailureKind::NonConvergedOutput { energy_hartree } if *energy_hartree == -1.0
                ));
                assert_eq!(
                    failure.calculation_failure_kind(),
                    CalculationFailureKind::ConvergenceFailed
                );
            }
            AcceptOutputError::Stale(rejection) => {
                panic!("matching nonconverged output is not stale: {rejection}")
            }
        }
        assert_eq!(orchestrator.status(), OrchestratorStatus::Idle);
    }

    #[test]
    fn invalidating_ready_step_discards_it() {
        let (_controller, token, step) = mint_token_and_step();
        let input = two_atom_input(token, step);
        let (mut orchestrator, initial_evaluation) = begin_orchestrator(input);
        let final_evaluation = accept_initial(&mut orchestrator, &initial_evaluation);
        let final_output = output(-1.2, final_gradients());
        orchestrator
            .accept_backend_output(final_evaluation.metadata(), &final_output)
            .expect("final output is accepted");
        assert!(orchestrator.ready_step().is_some());

        let report = orchestrator.invalidate_for_authoritative_edit(1);
        assert_eq!(report.new_authoritative_generation(), 1);
        assert!(matches!(
            report.work(),
            InvalidatedWork::ReadyStep {
                token: invalidated_token,
                ..
            } if invalidated_token == token
        ));
        assert!(orchestrator.ready_step().is_none());
        assert_eq!(
            orchestrator.take_ready_step(),
            Err(TakeReadyStepError::NotReady)
        );
    }

    #[test]
    fn zero_atom_step_is_exact_bookkeeping_without_backend_or_fabricated_output() {
        let (_controller, token, step) = mint_token_and_step();
        let input = VelocityVerletStepInput::empty(token, step).unwrap();
        let mut orchestrator = VelocityVerletOrchestrator::new();
        let outcome = orchestrator.begin_step(input).unwrap();
        assert_eq!(outcome, BeginStepOutcome::ZeroAtomStepReady);
        let completion = orchestrator.take_ready_step().unwrap();
        assert!(completion.kinematic_states().is_empty());
        assert!(completion.end_positions().is_empty());
        assert!(completion.initial_output().is_none());
        assert!(completion.final_output().is_none());
        assert_eq!(completion.energy_hartree(EvaluationPhase::Initial), None);
        assert_eq!(completion.energy_hartree(EvaluationPhase::Final), None);
        assert_eq!(completion.converged(EvaluationPhase::Initial), None);
        assert_eq!(completion.converged(EvaluationPhase::Final), None);
        assert!(completion.initial_validated_forces().is_empty());
        assert!(completion.final_validated_forces().is_empty());
    }

    struct Lookup;

    impl ElementSymbolLookup for Lookup {
        fn element_symbol(&self, z: u16) -> Option<&str> {
            (z == 1).then_some("H")
        }
    }

    impl IsotopeMassLookup for Lookup {
        fn isotope_mass_u(&self, z: u16, neutron_count: u16) -> Option<f64> {
            ((z, neutron_count) == (1, 0)).then_some(1.0078250319)
        }
    }

    #[test]
    fn input_from_scene_handles_empty_scene_and_clones_nonempty_snapshot() {
        let (_controller, token, step) = mint_token_and_step();
        let empty_scene = ChemicalScene::new();
        let empty =
            VelocityVerletStepInput::from_scene(&empty_scene, token, step, &Lookup).unwrap();
        assert!(empty.is_empty());

        let mut scene = ChemicalScene::new();
        scene
            .apply_command(DomainCommand::add_atom(
                AtomSpec::neutral(
                    NuclearSpecies::new(1, 0).unwrap(),
                    Position::origin(),
                    Velocity::zero(),
                ),
                MultiplicitySelection::AutomaticLowestValid,
            ))
            .unwrap();
        let input = VelocityVerletStepInput::from_scene(&scene, token, step, &Lookup).unwrap();
        assert_eq!(input.atom_count(), 1);
        assert_eq!(input.total_electron_count(), 1);
        assert_eq!(input.multiplicity(), 2);
        assert_eq!(input.total_charge_e(), 0);
        assert_eq!(input.atoms()[0].mass_u(), 1.0078250319);
    }

    struct RecordedJob {
        identity: BackendJobIdentity,
        request: SinglePointRequest,
        cancellation: CancellationSignal,
        sender: std::sync::mpsc::Sender<BackendJobCompletion>,
    }

    impl RecordedJob {
        fn complete(self, result: Result<SinglePointOutput, BackendError>) {
            let cancellation_observed = self.cancellation.is_cancelled();
            self.complete_with_observed(cancellation_observed, result);
        }

        fn complete_with_observed(
            self,
            cancellation_observed: bool,
            result: Result<SinglePointOutput, BackendError>,
        ) {
            self.sender
                .send(BackendJobCompletion::new(
                    self.identity,
                    cancellation_observed,
                    result,
                ))
                .expect("runtime completion channel is open");
        }
    }

    #[derive(Default)]
    struct ManualExecutor {
        jobs: Mutex<Vec<RecordedJob>>,
    }

    impl ManualExecutor {
        fn pop_job(&self) -> RecordedJob {
            let mut jobs = self
                .jobs
                .lock()
                .expect("manual executor mutex is not poisoned");
            assert!(!jobs.is_empty(), "expected a recorded backend job");
            jobs.remove(0)
        }

        fn job_count(&self) -> usize {
            self.jobs
                .lock()
                .expect("manual executor mutex is not poisoned")
                .len()
        }
    }

    impl BackendJobExecutor for ManualExecutor {
        fn start_job(&self, execution: BackendJobExecution) -> Result<(), BackendJobSpawnError> {
            let (identity, request, cancellation, sender) = execution.into_parts();
            self.jobs
                .lock()
                .expect("manual executor mutex is not poisoned")
                .push(RecordedJob {
                    identity,
                    request,
                    cancellation,
                    sender,
                });
            Ok(())
        }
    }

    fn manual_runtime() -> (Arc<ManualExecutor>, BackendRuntime) {
        let executor = Arc::new(ManualExecutor::default());
        let runtime = BackendRuntime::with_executor(executor.clone());
        (executor, runtime)
    }

    #[test]
    fn runtime_runs_initial_then_final_job_and_releases_completion() {
        let (executor, mut runtime) = manual_runtime();
        let (_controller, token, step) = mint_token_and_step();
        let input = two_atom_input(token, step);
        let start_events = runtime.start_step(input.clone()).unwrap();
        assert_eq!(start_events.len(), 1);
        assert!(matches!(
            &start_events[0],
            RuntimeEvent::JobStarted { identity, .. }
                if identity.job_id().get() == 1 && identity.phase() == EvaluationPhase::Initial
        ));

        let initial_job = executor.pop_job();
        assert_eq!(initial_job.identity.token(), token);
        assert_eq!(initial_job.identity.phase(), EvaluationPhase::Initial);
        assert_eq!(
            initial_job.request.atoms()[0].position(),
            input.atoms()[0].position()
        );
        initial_job.complete(Ok(output(-1.10, initial_gradients())));

        let events = runtime.poll();
        assert!(events.iter().any(|event| matches!(
            event,
            RuntimeEvent::InitialEvaluationAccepted { acceptance, output, .. }
                if acceptance.energy_hartree() == -1.10
                    && acceptance.converged()
                    && output.method_name() == "scripted fake backend"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            RuntimeEvent::JobStarted { identity, .. }
                if identity.job_id().get() == 2 && identity.phase() == EvaluationPhase::Final
        )));
        assert_eq!(executor.job_count(), 1);

        let final_job = executor.pop_job();
        assert_eq!(final_job.identity.token(), token);
        assert_eq!(final_job.identity.phase(), EvaluationPhase::Final);
        assert_eq!(final_job.identity.job_id().get(), 2);
        let initial_forces = keyed_forces(&input, &initial_gradients());
        let expected_positions = velocity_verlet_positions(
            &input.integrator_inputs(),
            step.timestep().as_femtoseconds(),
            &initial_forces,
        )
        .unwrap();
        for (geometry, expected) in final_job
            .request
            .atoms()
            .iter()
            .zip(expected_positions.iter())
        {
            assert_eq!(geometry.atom_id(), expected.atom_id());
            assert_eq!(geometry.position(), expected.position());
        }

        final_job.complete(Ok(output(-1.20, final_gradients())));
        let events = runtime.poll();
        let ready_from_event = events
            .iter()
            .find_map(|event| match event {
                RuntimeEvent::StepReady {
                    completion,
                    result_commits_paused,
                } => Some((completion.clone(), *result_commits_paused)),
                _ => None,
            })
            .expect("final completion emits StepReady");
        assert!(!ready_from_event.1);
        assert_eq!(runtime.outstanding_job_count(), 0);

        let completion = runtime.take_ready_step().unwrap();
        assert_eq!(completion, ready_from_event.0);
        assert_eq!(runtime.orchestrator_status(), OrchestratorStatus::Idle);
    }

    #[test]
    fn runtime_cancellation_signal_discards_even_successful_late_output() {
        let (executor, mut runtime) = manual_runtime();
        let (_controller, token, step) = mint_token_and_step();
        let input = two_atom_input(token, step);
        runtime.start_step(input).unwrap();
        let job = executor.pop_job();

        let cancel_events = runtime.cancel_active_step().unwrap();
        assert!(cancel_events.iter().any(|event| matches!(
            event,
            RuntimeEvent::CancellationSignalled { identity, cause }
                if *identity == job.identity && *cause == CancellationCause::ExplicitCancellation
        )));
        assert!(job.cancellation.is_cancelled());
        assert!(
            runtime
                .cancellation_signal_for_job(job.identity.job_id())
                .expect("outstanding job exposes its cancellation signal")
                .is_cancelled()
        );

        job.complete(Ok(output(-1.0, initial_gradients())));
        let events = runtime.poll();
        assert!(events.iter().any(|event| matches!(
            event,
            RuntimeEvent::CancelledCompletionDiscarded { cause, .. }
                if *cause == CancellationCause::ExplicitCancellation
        )));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, RuntimeEvent::StepReady { .. }))
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, RuntimeEvent::StepFailed { .. }))
        );
        assert_eq!(runtime.orchestrator_status(), OrchestratorStatus::Idle);
        assert_eq!(runtime.outstanding_job_count(), 0);
    }

    #[test]
    fn runtime_authoritative_invalidation_signals_and_discards_pending_work() {
        let (executor, mut runtime) = manual_runtime();
        let (_controller, token, step) = mint_token_and_step();
        let input = two_atom_input(token, step);
        runtime.start_step(input).unwrap();
        let job = executor.pop_job();

        let events = runtime.invalidate_for_authoritative_edit(1);
        assert!(job.cancellation.is_cancelled());
        assert!(events.iter().any(|event| matches!(
            event,
            RuntimeEvent::CancellationSignalled { cause, .. }
                if matches!(cause, CancellationCause::AuthoritativeEdit { new_authoritative_generation: 1 })
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            RuntimeEvent::AuthoritativeEditInvalidated { report }
                if matches!(report.orchestrator().work(), InvalidatedWork::ActiveEvaluation { .. })
                    && report.signalled_jobs() == [job.identity]
        )));

        job.complete(Ok(output(-1.0, initial_gradients())));
        let events = runtime.poll();
        assert!(events.iter().any(|event| matches!(
            event,
            RuntimeEvent::CancelledCompletionDiscarded { cause, .. }
                if matches!(cause, CancellationCause::AuthoritativeEdit { new_authoritative_generation: 1 })
        )));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, RuntimeEvent::StepFailed { .. }))
        );
        assert!(runtime.ready_step().is_none());
    }

    #[test]
    fn runtime_backend_error_is_step_failure_not_stale_or_cancelled() {
        let (executor, mut runtime) = manual_runtime();
        let (_controller, token, step) = mint_token_and_step();
        let input = two_atom_input(token, step);
        runtime.start_step(input).unwrap();
        let job = executor.pop_job();

        job.complete(Err(BackendError::Process(
            "scripted backend failure".to_owned(),
        )));
        let events = runtime.poll();
        assert!(events.iter().any(|event| matches!(
            event,
            RuntimeEvent::StepFailed { failure }
                if matches!(failure.kind(), StepFailureKind::Backend(BackendError::Process(_)))
                    && failure.phase() == EvaluationPhase::Initial
        )));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, RuntimeEvent::CancelledCompletionDiscarded { .. }))
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, RuntimeEvent::StaleCompletionDiscarded { .. }))
        );
        assert_eq!(runtime.orchestrator_status(), OrchestratorStatus::Idle);
    }

    #[test]
    fn runtime_unexpected_backend_cancellation_is_not_misclassified() {
        let (executor, mut runtime) = manual_runtime();
        let (_controller, token, step) = mint_token_and_step();
        let input = two_atom_input(token, step);
        runtime.start_step(input).unwrap();
        let job = executor.pop_job();

        let job_identity = job.identity;
        job.complete(Err(BackendError::Cancelled));
        let events = runtime.poll();
        assert!(events.iter().any(|event| matches!(
            event,
            RuntimeEvent::BackendReportedCancellation { identity } if *identity == job_identity
        )));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, RuntimeEvent::StepFailed { .. }))
        );
        // The runtime deliberately does not invent recovery for an adapter that
        // violated the cancellation contract; integration must explicitly
        // cancel/retry the controller-level attempt after this diagnostic.
        assert!(matches!(
            runtime.orchestrator_status(),
            OrchestratorStatus::AwaitingInitial { .. }
        ));
    }

    #[test]
    fn runtime_retry_uses_new_token_and_discards_old_worker_without_touching_new_attempt() {
        let (executor, mut runtime) = manual_runtime();
        let (mut controller, first_token, step) = mint_token_and_step();
        controller.cancel_calculation(first_token).unwrap();
        let second_token = controller.begin_next_calculation().unwrap();
        assert_eq!(first_token.step_sequence(), second_token.step_sequence());
        assert_ne!(first_token.nonce(), second_token.nonce());

        runtime
            .start_step(two_atom_input(first_token, step))
            .unwrap();
        let first_job = executor.pop_job();
        runtime.cancel_active_step().unwrap();
        runtime
            .start_step(two_atom_input(second_token, step))
            .unwrap();
        let second_job = executor.pop_job();

        assert!(second_job.identity.job_id().get() > first_job.identity.job_id().get());
        assert_eq!(
            first_job.identity.step_sequence(),
            second_job.identity.step_sequence()
        );
        assert_ne!(first_job.identity.token(), second_job.identity.token());

        let first_identity = first_job.identity;
        first_job.complete(Ok(output(-0.9, initial_gradients())));
        let stale_events = runtime.poll();
        assert!(stale_events.iter().any(|event| matches!(
            event,
            RuntimeEvent::CancelledCompletionDiscarded { identity, .. }
                if *identity == first_identity
        )));
        assert!(matches!(
            runtime.orchestrator_status(),
            OrchestratorStatus::AwaitingInitial { token, .. } if token == second_token
        ));

        let second_identity = second_job.identity;
        second_job.complete(Ok(output(-1.0, initial_gradients())));
        let retry_events = runtime.poll();
        assert!(retry_events.iter().any(|event| matches!(
            event,
            RuntimeEvent::InitialEvaluationAccepted { identity, .. }
                if *identity == second_identity
        )));
        assert!(
            !retry_events
                .iter()
                .any(|event| matches!(event, RuntimeEvent::StepFailed { .. }))
        );
        assert!(matches!(
            runtime.orchestrator_status(),
            OrchestratorStatus::AwaitingFinal { token, .. } if token == second_token
        ));
    }

    #[test]
    fn runtime_pause_gate_holds_completed_result_until_resumed() {
        let (executor, mut runtime) = manual_runtime();
        let (_controller, token, step) = mint_token_and_step();
        let input = two_atom_input(token, step);
        runtime.start_step(input).unwrap();
        let initial_job = executor.pop_job();
        initial_job.complete(Ok(output(-1.10, initial_gradients())));
        runtime.poll();
        let final_job = executor.pop_job();

        // Pause while the final backend job is still pending. Its successful
        // completion may be validated and held, but the one-shot integration
        // handoff remains unavailable until the gate is resumed.
        runtime.pause_result_commits();
        final_job.complete(Ok(output(-1.20, final_gradients())));
        let events = runtime.poll();
        assert!(events.iter().any(|event| matches!(
            event,
            RuntimeEvent::StepReady {
                result_commits_paused: true,
                ..
            }
        )));
        assert_eq!(
            runtime.take_ready_step(),
            Err(TakeReadyStepError::ResultCommitsPaused)
        );
        assert!(runtime.ready_step().is_some());

        runtime.resume_result_commits();
        let completion = runtime.take_ready_step().unwrap();
        assert_eq!(completion.token(), token);
        assert_eq!(runtime.orchestrator_status(), OrchestratorStatus::Idle);
    }

    #[test]
    fn runtime_zero_atom_step_never_schedules_a_backend_job() {
        let (executor, mut runtime) = manual_runtime();
        let (_controller, token, step) = mint_token_and_step();
        let input = VelocityVerletStepInput::empty(token, step).unwrap();
        let events = runtime.start_step(input).unwrap();
        assert_eq!(executor.job_count(), 0);
        assert!(events.iter().any(|event| matches!(
            event,
            RuntimeEvent::StepReady { completion, .. }
                if completion.initial_output().is_none()
                    && completion.final_output().is_none()
                    && completion.energy_hartree(EvaluationPhase::Initial).is_none()
                    && completion.kinematic_states().is_empty()
        )));
        let completion = runtime.take_ready_step().unwrap();
        assert!(completion.kinematic_states().is_empty());
    }

    struct ScriptedQuantumBackend {
        results: Mutex<VecDeque<Result<SinglePointOutput, BackendError>>>,
        requests: Mutex<Vec<SinglePointRequest>>,
    }

    impl ScriptedQuantumBackend {
        fn new(results: Vec<Result<SinglePointOutput, BackendError>>) -> Self {
            Self {
                results: Mutex::new(results.into()),
                requests: Mutex::new(Vec::new()),
            }
        }

        fn request_count(&self) -> usize {
            self.requests
                .lock()
                .expect("scripted backend mutex is not poisoned")
                .len()
        }

        fn requests(&self) -> Vec<SinglePointRequest> {
            self.requests
                .lock()
                .expect("scripted backend mutex is not poisoned")
                .clone()
        }
    }

    impl QuantumBackend for ScriptedQuantumBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Pyscf
        }

        fn probe(&self) -> Result<BackendDescriptor, BackendError> {
            Ok(BackendDescriptor::new(
                BackendKind::Pyscf,
                Some("scripted-backend-1".to_owned()),
                "scripted fake backend",
                Some("test-v1".to_owned()),
                None,
            ))
        }

        fn calculate_single_point(
            &self,
            request: &SinglePointRequest,
            _cancel: &AtomicBool,
        ) -> Result<SinglePointOutput, BackendError> {
            self.requests
                .lock()
                .expect("scripted backend mutex is not poisoned")
                .push(request.clone());
            self.results
                .lock()
                .expect("scripted backend mutex is not poisoned")
                .pop_front()
                .expect("scripted backend has a result for every request")
        }
    }

    #[test]
    fn threaded_quantum_backend_executor_completes_two_phase_step_asynchronously() {
        let backend = Arc::new(ScriptedQuantumBackend::new(vec![
            Ok(output(-1.10, initial_gradients())),
            Ok(output(-1.20, final_gradients())),
        ]));
        let backend_trait: Arc<dyn QuantumBackend> = backend.clone();
        let mut runtime = BackendRuntime::new(backend_trait);
        let (_controller, token, step) = mint_token_and_step();
        let input = two_atom_input(token, step);
        let start_events = runtime.start_step(input.clone()).unwrap();

        let mut polled_events = Vec::new();
        for _ in 0..500 {
            polled_events.extend(runtime.poll());
            if polled_events
                .iter()
                .any(|event| matches!(event, RuntimeEvent::StepReady { .. }))
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }

        assert!(
            polled_events
                .iter()
                .any(|event| matches!(event, RuntimeEvent::StepReady { .. })),
            "threaded fake backend did not complete the step; events: {polled_events:?}"
        );
        assert_eq!(backend.request_count(), 2);
        let requests = backend.requests();
        assert_ne!(
            requests[0]
                .atoms()
                .iter()
                .map(|atom| atom.position_array_angstrom())
                .collect::<Vec<_>>(),
            requests[1]
                .atoms()
                .iter()
                .map(|atom| atom.position_array_angstrom())
                .collect::<Vec<_>>(),
            "the second threaded request must be at displaced positions"
        );

        let mut all_events = start_events;
        all_events.extend(polled_events);
        let job_ids: Vec<u64> = all_events
            .iter()
            .filter_map(|event| match event {
                RuntimeEvent::JobStarted { identity, .. } => Some(identity.job_id().get()),
                _ => None,
            })
            .collect();
        assert_eq!(job_ids, vec![1, 2]);
        assert!(all_events.iter().any(|event| matches!(
            event,
            RuntimeEvent::InitialEvaluationAccepted { identity, .. }
                if identity.phase() == EvaluationPhase::Initial && identity.token() == token
        )));

        let completion = runtime.take_ready_step().unwrap();
        assert_eq!(completion.kinematic_states().len(), input.atom_count());
        assert_eq!(runtime.outstanding_job_count(), 0);
    }

    #[test]
    fn runtime_types_are_send_and_sync_for_event_loop_integration() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<BackendRuntime>();
        assert_send_sync::<VelocityVerletOrchestrator>();
        assert_send_sync::<VelocityVerletCompletion>();
    }
}
