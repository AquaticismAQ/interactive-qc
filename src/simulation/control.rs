//! Fixed-step simulation control, playback state, backlog and calculation
//! lifecycle.
//!
//! This module deliberately does not integrate atoms and does not evaluate or
//! fabricate quantum forces. It decides *when* fixed-size integration work is
//! due, keeps that work ordered and bounded, and makes the force-calculation
//! lifecycle explicit. A future backend/integrator adapter is expected to:
//!
//! 1. call [`SimulationController::advance_wall_clock`] once per UI/frame tick;
//! 2. start the oldest calculation with
//!    [`SimulationController::begin_next_calculation`];
//! 3. validate returned forces with the stability module before accepting the
//!    calculation;
//! 4. integrate exactly that step outside this control layer; and
//! 5. commit the bookkeeping with
//!    [`SimulationController::commit_integrated_step`].
//!
//! If the external integration or commit of a ready step fails, the adapter
//! reports the honest failure with
//! [`SimulationController::fail_ready_calculation`], which pauses playback and
//! holds the step for explicit recovery instead of skipping it or fabricating
//! a commit.
//!
//! When positions or electronic inputs are edited at a consistent boundary,
//! the adapter must call
//! [`SimulationController::invalidate_calculation_for_authoritative_edit`] so
//! stale force results cannot overwrite the edited state.
//!
//! The controller does not skip accepted integration work. When the bounded
//! backlog is full it rejects additional requested simulation time instead of
//! silently dropping already accepted steps or lowering integration accuracy.

use crate::i18n::{tr, tr_args};
use crate::simulation::stability::{ForceValidationError, ValidatedForceBatch};
use crate::simulation::units::{
    FEMTOSECONDS_PER_SECOND, Femtoseconds, QuantityError, SpeedRatio, wall_clock_to_simulation_fs,
};
use serde::Serialize;
use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Binding default fixed timestep: 0.5 femtoseconds.
pub const DEFAULT_TIMESTEP_FS: f64 = 0.5;

/// Implementation default requested speed: one unit of simulated time per
/// unit of wall-clock time. This is editable and independent of timestep; it
/// is not a performance or accuracy promise.
pub const DEFAULT_REQUESTED_SPEED_RATIO: f64 = 1.0;

/// Default maximum number of uncommitted step-equivalents represented by the
/// queue plus accumulator.
///
/// This is a memory/backpressure bound, not an accuracy target. It is small
/// enough to prevent unbounded work debt while allowing short latency spikes
/// to be absorbed. Existing work is never discarded merely because this value
/// is later reduced.
pub const DEFAULT_BACKLOG_CAPACITY: usize = 128;

/// Validation error for an editable fixed timestep.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TimestepValidationError {
    /// The timestep was NaN or infinite.
    NonFinite,
    /// The timestep was zero or negative.
    NonPositive,
}

impl fmt::Display for TimestepValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::NonFinite => tr("simulation-error-timestep-must-be-finite"),
            Self::NonPositive => tr_args(
                "simulation-error-timestep-must-be-greater-than-zero",
                &crate::i18n_args!("time-unit" => "femtoseconds"),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for TimestepValidationError {}

/// A positive finite integration timestep measured explicitly in femtoseconds.
///
/// Validation establishes only that the value is usable as a positive finite
/// step. It does **not** claim that every positive value is scientifically
/// accurate for a future integrator or chemical system.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct Timestep(f64);

impl Timestep {
    /// Constructs a timestep in femtoseconds.
    pub fn new(value_fs: f64) -> Result<Self, TimestepValidationError> {
        if !value_fs.is_finite() {
            return Err(TimestepValidationError::NonFinite);
        }
        if value_fs <= 0.0 {
            return Err(TimestepValidationError::NonPositive);
        }
        Ok(Self(value_fs))
    }

    /// Returns the timestep in femtoseconds.
    pub const fn as_femtoseconds(self) -> f64 {
        self.0
    }
}

impl Default for Timestep {
    fn default() -> Self {
        Self(DEFAULT_TIMESTEP_FS)
    }
}

impl TryFrom<f64> for Timestep {
    type Error = TimestepValidationError;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl<'de> serde::Deserialize<'de> for Timestep {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = <f64 as serde::Deserialize>::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

/// Validation error for a bounded backlog policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BacklogPolicyError {
    /// A zero capacity would make forward progress impossible.
    ZeroCapacity,
}

impl fmt::Display for BacklogPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::ZeroCapacity => tr("simulation-error-backlog-capacity-must-have-step"),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for BacklogPolicyError {}

/// Bounded backpressure policy for uncommitted integration work.
///
/// The bound counts queued, calculating, ready and held steps. The fractional
/// accumulator also counts toward the next step-equivalent when deciding how
/// much new continuous simulation time to accept. Rejected requested time is
/// reported explicitly; accepted steps are never skipped.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(transparent)]
pub struct BacklogPolicy(usize);

impl BacklogPolicy {
    /// Constructs a policy with a nonzero maximum number of uncommitted
    /// step-equivalents.
    pub fn new(max_uncommitted_steps: usize) -> Result<Self, BacklogPolicyError> {
        if max_uncommitted_steps == 0 {
            return Err(BacklogPolicyError::ZeroCapacity);
        }
        Ok(Self(max_uncommitted_steps))
    }

    /// Maximum number of uncommitted step-equivalents.
    pub const fn max_uncommitted_steps(self) -> usize {
        self.0
    }
}

impl Default for BacklogPolicy {
    fn default() -> Self {
        Self(DEFAULT_BACKLOG_CAPACITY)
    }
}

impl<'de> serde::Deserialize<'de> for BacklogPolicy {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = <usize as serde::Deserialize>::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

/// Playback mode of the simulation state machine.
///
/// The controller starts in [`PlaybackState::Running`] even when the scene has
/// zero atoms. Atom count is deliberately not part of this control invariant.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum PlaybackState {
    /// Continuously accumulate requested simulation time from wall-clock time.
    #[default]
    Running,
    /// Do not accumulate or commit integration work. Already pending work is
    /// retained rather than silently skipped.
    Paused,
    /// Commit exactly one ordered integration step, then transition to
    /// [`PlaybackState::Paused`].
    SingleStep,
}

/// Why an integration step was enqueued.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum StepOrigin {
    /// The fixed-step accumulator produced this step in continuous running mode.
    Continuous,
    /// The user explicitly requested one step while paused.
    SingleStep,
}

/// Ordered fixed-step integration work.
///
/// The work item intentionally contains no atomic positions, forces or method
/// data. A backend adapter must associate it with an authoritative snapshot at
/// the correct boundary. `sequence` is monotonically increasing and contiguous
/// for the lifetime of a controller.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StepWork {
    sequence: u64,
    timestep: Timestep,
    origin: StepOrigin,
}

impl StepWork {
    /// Contiguous step sequence number.
    pub const fn sequence(self) -> u64 {
        self.sequence
    }

    /// Timestep captured when this work item was enqueued.
    pub const fn timestep(self) -> Timestep {
        self.timestep
    }

    /// Whether this came from continuous accumulation or an explicit step.
    pub const fn origin(self) -> StepOrigin {
        self.origin
    }
}

/// Process-wide monotonically increasing calculation-attempt nonce allocator.
///
/// Calculation tokens are runtime-only identity: asynchronous backend workers
/// cannot survive process exit, so cross-process uniqueness is unnecessary.
/// Process-wide uniqueness *within* one process is required because loading a
/// scene replaces the session and controller — restarting step sequences at
/// zero while restoring the persisted authoritative generation exactly —
/// while the backend runtime, its in-flight workers and its stale-message
/// bookkeeping survive the replacement. A per-controller nonce counter could
/// then mint a post-load token exactly equal to a pre-load one, making a
/// stale worker's terminal message indistinguishable from the fresh attempt
/// or causing the fresh attempt's terminal message to be misdiscarded as
/// detached worker output.
///
/// The allocator is deliberately not controller state: it is never persisted,
/// never reset and never scientific input. Langevin noise and all other
/// reproducibility-relevant randomness is sampled from the session RNG rather
/// than derived from nonces, so nonce allocation order has no effect on
/// simulation results.
static PROCESS_CALCULATION_NONCE_ALLOCATOR: AtomicU64 = AtomicU64::new(0);

/// Mints the next process-unique calculation-attempt nonce.
///
/// Each successful call returns a value no other call in this process can
/// return, so two calculation attempts never share a nonce even when their
/// controllers, step sequences and authoritative generations match exactly.
/// Exhaustion panics rather than silently reusing a nonce, matching the
/// honest-overflow semantics of the step-sequence and generation counters; it
/// is unreachable in practice because every mint corresponds to one backend
/// calculation attempt.
fn mint_process_unique_calculation_nonce() -> u64 {
    PROCESS_CALCULATION_NONCE_ALLOCATOR
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            current.checked_add(1)
        })
        .expect("process-wide calculation nonce allocator exhausted")
}

/// Unique token for one force-calculation attempt.
///
/// The nonce is minted from a process-wide monotonically increasing allocator,
/// so no two calculation attempts in one process ever share a nonce — not even
/// across session/controller replacement, where step sequences restart at zero
/// and the persisted authoritative generation is restored exactly. Retrying
/// the same integration step after cancellation therefore always uses a fresh
/// nonce, and stale asynchronous completions can be rejected by exact token
/// comparison. Tokens are runtime-only identity and are never persisted.
/// The authoritative-state generation identifies which revision of positions
/// and electronic inputs the attempt belongs to.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CalculationToken {
    step_sequence: u64,
    nonce: u64,
    authoritative_generation: u64,
}

impl CalculationToken {
    /// Sequence number of the integration step being calculated.
    pub const fn step_sequence(self) -> u64 {
        self.step_sequence
    }

    /// Attempt nonce for this step.
    pub const fn nonce(self) -> u64 {
        self.nonce
    }

    /// Authoritative-state generation captured when the attempt started.
    pub const fn authoritative_generation(self) -> u64 {
        self.authoritative_generation
    }
}

/// Backend-independent categories of calculation failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum CalculationFailureKind {
    /// At least one force component was NaN or infinite.
    NonFiniteForce,
    /// The force result did not have the expected shape/vector count.
    ForceShapeMismatch,
    /// The electronic-structure calculation failed convergence.
    ConvergenceFailed,
    /// The backend failed for a non-convergence reason.
    BackendFailed,
    /// No validated backend is configured, so the calculation cannot honestly start.
    BackendUnavailable,
    /// Integration output itself became unstable or non-finite.
    IntegrationUnstable,
    /// A failure outside the categories above.
    Other,
}

/// Explanation of a failed step calculation.
///
/// The message is intended for user-visible diagnostics; it is not parsed by
/// the controller.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CalculationFailure {
    kind: CalculationFailureKind,
    message: String,
}

impl CalculationFailure {
    /// Creates a failure with a category and plain-language explanation.
    pub fn new(kind: CalculationFailureKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    /// Converts force validation failure into the corresponding control kind.
    pub fn from_force_validation_error(error: &ForceValidationError) -> Self {
        match error {
            ForceValidationError::WrongLength { .. } => Self::new(
                CalculationFailureKind::ForceShapeMismatch,
                error.to_string(),
            ),
            ForceValidationError::NonFiniteComponent { .. } => {
                Self::new(CalculationFailureKind::NonFiniteForce, error.to_string())
            }
        }
    }

    /// Failure category.
    pub const fn kind(&self) -> CalculationFailureKind {
        self.kind
    }

    /// User-visible explanation.
    pub fn message(&self) -> &str {
        &self.message
    }
}

/// Explicit lifecycle state for the oldest uncommitted calculation.
#[derive(Clone, Debug, PartialEq)]
pub enum CalculationStatus {
    /// No calculation attempt is active for the oldest step.
    Idle,
    /// A backend calculation has been started and no result has been accepted
    /// or rejected yet.
    Pending {
        /// Exact calculation attempt token.
        token: CalculationToken,
        /// Step being calculated.
        step: StepWork,
    },
    /// Finite, correctly shaped forces were accepted, but the integration step
    /// has not yet been committed by the external integrator.
    ReadyToIntegrate {
        /// Exact calculation attempt token.
        token: CalculationToken,
        /// Step being calculated.
        step: StepWork,
        /// Number of force vectors in the validated batch.
        force_count: usize,
    },
    /// The calculation failed. The step remains first in the work queue and
    /// playback is paused until an explicit retry decision.
    Held {
        /// Calculation attempt that failed.
        token: CalculationToken,
        /// Step being held.
        step: StepWork,
        /// Failure that caused the hold.
        failure: CalculationFailure,
    },
}

/// Report produced by one wall-clock advance.
///
/// All `*_simulation_fs` fields are femtoseconds of simulation time. Raw
/// scalars are used because extreme finite inputs can overflow to infinity;
/// normal values are finite. `enqueued_steps` is in exact integration order.
#[derive(Clone, Debug, PartialEq)]
pub struct TickReport {
    /// Wall-clock duration supplied by the caller.
    pub wall_clock_elapsed: Duration,
    /// Requested simulation time before backpressure.
    pub requested_simulation_fs: f64,
    /// Requested simulation time accepted into the fixed-step accumulator.
    pub accepted_simulation_fs: f64,
    /// Requested simulation time rejected because the bounded backlog was full.
    /// This time never became accepted integration work.
    pub rejected_simulation_fs: f64,
    /// Work items newly enqueued by this tick, oldest first.
    pub enqueued_steps: Vec<StepWork>,
    /// Whether the oldest work item currently needs a calculation to be started.
    pub calculation_needed: bool,
}

/// Cumulative achieved-speed measurement.
///
/// Wall-clock time is counted only while playback is `Running` or `SingleStep`;
/// paused wall time does not dilute the measurement. Simulated time is counted
/// only when an integration step is committed, not when work is merely
/// enqueued or a calculation finishes. The measurement is cumulative since the
/// last reset rather than a low-pass or windowed estimate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AchievedSpeedMeasurement {
    wall_clock_elapsed: Duration,
    simulated_time_fs: f64,
}

impl AchievedSpeedMeasurement {
    /// Non-paused wall-clock time included in the measurement.
    pub const fn wall_clock_elapsed(self) -> Duration {
        self.wall_clock_elapsed
    }

    /// Committed simulated time in femtoseconds.
    pub const fn simulated_time_fs(self) -> f64 {
        self.simulated_time_fs
    }

    /// Achieved simulated time divided by wall-clock time, or `None` before
    /// any non-paused wall-clock time has been observed.
    pub fn simulated_time_per_wall_time(self) -> Option<f64> {
        let wall_fs = self.wall_clock_elapsed.as_secs_f64() * FEMTOSECONDS_PER_SECOND;
        if wall_fs > 0.0 && wall_fs.is_finite() {
            Some(self.simulated_time_fs / wall_fs)
        } else {
            None
        }
    }

    fn observe_wall_clock(&mut self, elapsed: Duration) {
        self.wall_clock_elapsed = self.wall_clock_elapsed.saturating_add(elapsed);
    }

    fn record_committed_step(&mut self, timestep: Timestep) {
        self.simulated_time_fs += timestep.as_femtoseconds();
    }
}

/// Successful bookkeeping commit for one integrated step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepCommit {
    sequence: u64,
    origin: StepOrigin,
    timestep: Timestep,
    start_time: Femtoseconds,
    end_time: Femtoseconds,
}

impl StepCommit {
    /// Committed contiguous sequence number.
    pub const fn sequence(self) -> u64 {
        self.sequence
    }

    /// Origin of the original work item.
    pub const fn origin(self) -> StepOrigin {
        self.origin
    }

    /// Timestep used by this step.
    pub const fn timestep(self) -> Timestep {
        self.timestep
    }

    /// Simulation time before the step.
    pub const fn start_time(self) -> Femtoseconds {
        self.start_time
    }

    /// Simulation time after the step.
    pub const fn end_time(self) -> Femtoseconds {
        self.end_time
    }
}

/// Explicit report produced when an authoritative edit invalidates a pending
/// or ready calculation.
///
/// Unstarted integration work and the accumulator are reported as preserved:
/// they represent future fixed time increments rather than stale positions and
/// therefore are not silently skipped. The invalidated calculation must be
/// recomputed against the edited authoritative state.
#[derive(Clone, Debug, PartialEq)]
pub struct AuthoritativeEditInvalidation {
    new_authoritative_generation: u64,
    invalidated_calculation: Option<CalculationStatus>,
    preserved_uncommitted_step_count: usize,
}

impl AuthoritativeEditInvalidation {
    /// Generation assigned to the edited authoritative state.
    pub const fn new_authoritative_generation(&self) -> u64 {
        self.new_authoritative_generation
    }

    /// Lifecycle state that was invalidated, if a calculation attempt existed.
    pub fn invalidated_calculation(&self) -> Option<&CalculationStatus> {
        self.invalidated_calculation.as_ref()
    }

    /// Number of ordered integration steps preserved for recomputation.
    pub const fn preserved_uncommitted_step_count(&self) -> usize {
        self.preserved_uncommitted_step_count
    }
}

fn calculation_token_mismatch_text(
    expected: &CalculationToken,
    supplied: &CalculationToken,
) -> String {
    tr_args(
        "simulation-error-calculation-token-mismatch",
        &crate::i18n_args!(
            "expected-token-debug" => format!("{expected:?}"),
            "supplied-token-debug" => format!("{supplied:?}"),
        ),
    )
}

/// Errors when starting a force calculation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BeginCalculationError {
    /// There is no uncommitted integration work.
    NoWork,
    /// Playback is paused, so new calculation work must not start.
    PlaybackPaused,
    /// A calculation is already pending or ready.
    CalculationAlreadyActive,
    /// A failed step is being held for explicit recovery.
    StepHeld,
}

impl fmt::Display for BeginCalculationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::NoWork => tr("simulation-error-no-integration-step-waiting-for-calculation"),
            Self::PlaybackPaused => tr("simulation-error-playback-paused"),
            Self::CalculationAlreadyActive => {
                tr("simulation-error-calculation-already-pending-or-ready")
            }
            Self::StepHeld => tr("simulation-error-failed-calculation-held-retry-before-starting"),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for BeginCalculationError {}

/// Errors when finishing a pending calculation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FinishCalculationError {
    /// The current lifecycle state is not pending.
    NotPending,
    /// The supplied token does not identify the active attempt.
    TokenMismatch {
        /// Token of the active attempt.
        expected: CalculationToken,
        /// Token supplied by the caller.
        supplied: CalculationToken,
    },
}

impl fmt::Display for FinishCalculationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::NotPending => tr("simulation-error-no-matching-calculation-pending"),
            Self::TokenMismatch { expected, supplied } => {
                calculation_token_mismatch_text(expected, supplied)
            }
        };
        f.write_str(&text)
    }
}

impl std::error::Error for FinishCalculationError {}

/// Errors when holding a ready calculation after an external integration or
/// commit failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FailReadyCalculationError {
    /// The current lifecycle state is not ready-to-integrate.
    NotReady,
    /// The supplied token does not identify the ready attempt.
    TokenMismatch {
        /// Token of the ready attempt.
        expected: CalculationToken,
        /// Token supplied by the caller.
        supplied: CalculationToken,
    },
}

impl fmt::Display for FailReadyCalculationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::NotReady => tr("simulation-error-no-calculation-result-ready-to-integrate"),
            Self::TokenMismatch { expected, supplied } => {
                calculation_token_mismatch_text(expected, supplied)
            }
        };
        f.write_str(&text)
    }
}

impl std::error::Error for FailReadyCalculationError {}

/// Errors when cancelling a pending calculation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CancelCalculationError {
    /// The current lifecycle state is not pending.
    NotPending,
    /// The supplied token does not identify the active attempt.
    TokenMismatch {
        /// Token of the active attempt.
        expected: CalculationToken,
        /// Token supplied by the caller.
        supplied: CalculationToken,
    },
}

impl fmt::Display for CancelCalculationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::NotPending => tr("simulation-error-no-matching-calculation-pending"),
            Self::TokenMismatch { expected, supplied } => {
                calculation_token_mismatch_text(expected, supplied)
            }
        };
        f.write_str(&text)
    }
}

impl std::error::Error for CancelCalculationError {}

/// Errors when committing an integrated step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CommitStepError {
    /// No finite calculation result is ready to integrate.
    NotReady,
    /// The supplied token does not identify the ready attempt.
    TokenMismatch {
        /// Token of the ready attempt.
        expected: CalculationToken,
        /// Token supplied by the caller.
        supplied: CalculationToken,
    },
    /// Paused playback forbids advancing simulation time.
    PlaybackPaused,
    /// Adding the timestep would overflow the finite simulation-time coordinate.
    TimeOverflow,
}

impl fmt::Display for CommitStepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::NotReady => tr("simulation-error-no-calculation-result-ready-to-integrate"),
            Self::TokenMismatch { expected, supplied } => {
                calculation_token_mismatch_text(expected, supplied)
            }
            Self::PlaybackPaused => tr("simulation-error-playback-paused-ready-step-retained"),
            Self::TimeOverflow => tr("simulation-error-simulation-time-would-overflow"),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for CommitStepError {}

/// Errors when resuming playback.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResumeError {
    /// A failed calculation is held and must be explicitly released for retry.
    StepHeld,
}

impl fmt::Display for ResumeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::StepHeld => {
                tr("simulation-error-failed-calculation-held-release-before-resuming")
            }
        };
        f.write_str(&text)
    }
}

impl std::error::Error for ResumeError {}

/// Errors when requesting one explicit integration step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SingleStepError {
    /// Continuous playback must be paused before single-stepping.
    AlreadyRunning,
    /// A single-step request is already active.
    AlreadySingleStepping,
    /// A failed calculation is held and must be explicitly released for retry.
    StepHeld,
}

impl fmt::Display for SingleStepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::AlreadyRunning => {
                tr("simulation-error-pause-continuous-playback-before-single-step")
            }
            Self::AlreadySingleStepping => {
                tr("simulation-error-single-step-request-already-active")
            }
            Self::StepHeld => {
                tr("simulation-error-failed-calculation-held-release-before-stepping")
            }
        };
        f.write_str(&text)
    }
}

impl std::error::Error for SingleStepError {}

/// Errors when releasing a held calculation for retry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RetryHeldStepError {
    /// There is no held calculation.
    NoHeldStep,
}

impl fmt::Display for RetryHeldStepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::NoHeldStep => tr("simulation-error-no-failed-calculation-held"),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for RetryHeldStepError {}

/// Backend-independent fixed-step simulation controller.
///
/// The controller starts running even for an empty scene. It has no atom-count
/// invariant and contains no integrator or quantum backend. Time bookkeeping is
/// advanced only by [`SimulationController::commit_integrated_step`].
#[derive(Debug)]
pub struct SimulationController {
    playback: PlaybackState,
    timestep: Timestep,
    requested_speed: SpeedRatio,
    backlog_policy: BacklogPolicy,
    accumulator_remainder_fs: f64,
    work_queue: VecDeque<StepWork>,
    calculation: CalculationStatus,
    simulation_time_fs: f64,
    next_step_sequence: u64,
    authoritative_generation: u64,
    achieved_speed: AchievedSpeedMeasurement,
}

impl SimulationController {
    /// Creates a controller with the binding default timestep of 0.5 fs,
    /// requested speed 1.0, running playback and the default bounded backlog.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a controller with explicitly validated control settings.
    pub fn with_settings(
        timestep: Timestep,
        requested_speed: SpeedRatio,
        backlog_policy: BacklogPolicy,
    ) -> Self {
        Self {
            playback: PlaybackState::Running,
            timestep,
            requested_speed,
            backlog_policy,
            accumulator_remainder_fs: 0.0,
            work_queue: VecDeque::new(),
            calculation: CalculationStatus::Idle,
            simulation_time_fs: 0.0,
            next_step_sequence: 0,
            authoritative_generation: 0,
            achieved_speed: AchievedSpeedMeasurement::default(),
        }
    }

    /// Restores persisted control state in the paused state required for scene
    /// loads.
    ///
    /// In-flight calculations, queued work, accumulator remainders and measured
    /// achieved speed are runtime scheduling state and are not restored. The
    /// committed simulation clock and authoritative-state generation are
    /// authoritative reproducibility state, so they are restored exactly.
    ///
    /// Step sequences restart at zero here, so the first post-load calculation
    /// attempt has the same step sequence and authoritative generation a
    /// pre-load attempt could have had. Exact token reuse is nevertheless
    /// impossible because attempt nonces are minted from the process-wide
    /// allocator rather than controller state; see
    /// [`CalculationToken`].
    pub fn restored_paused(
        timestep: Timestep,
        requested_speed: SpeedRatio,
        backlog_policy: BacklogPolicy,
        simulation_time: Femtoseconds,
        authoritative_generation: u64,
    ) -> Self {
        let mut controller = Self::with_settings(timestep, requested_speed, backlog_policy);
        controller.playback = PlaybackState::Paused;
        controller.simulation_time_fs = simulation_time.as_f64();
        controller.authoritative_generation = authoritative_generation;
        controller
    }

    /// Current playback state.
    pub const fn playback_state(&self) -> PlaybackState {
        self.playback
    }

    /// Timestep used for newly enqueued work. Existing queued work retains the
    /// timestep with which it was created.
    pub const fn timestep(&self) -> Timestep {
        self.timestep
    }

    /// Requested simulated-time-per-wall-clock-time ratio.
    pub const fn requested_speed(&self) -> SpeedRatio {
        self.requested_speed
    }

    /// Current bounded backlog policy.
    pub const fn backlog_policy(&self) -> BacklogPolicy {
        self.backlog_policy
    }

    /// Committed simulation time in femtoseconds.
    pub fn simulation_time(&self) -> Femtoseconds {
        Femtoseconds::new(self.simulation_time_fs)
            .expect("controller simulation time is finite and non-negative by invariant")
    }

    /// Fractional unmaterialized accumulator remainder in femtoseconds.
    ///
    /// This is always less than one current timestep immediately after normal
    /// draining unless the queue is at capacity or the timestep has just been
    /// edited.
    pub fn accumulator_remainder(&self) -> Femtoseconds {
        Femtoseconds::new(self.accumulator_remainder_fs)
            .expect("accumulator remainder is finite and non-negative by invariant")
    }

    /// Number of uncommitted integration steps in the ordered work queue.
    /// Pending, ready and held steps are included because they remain
    /// uncommitted.
    pub fn uncommitted_step_count(&self) -> usize {
        self.work_queue.len()
    }

    /// Iterates over uncommitted integration work in exact integration order.
    pub fn queued_steps(&self) -> impl Iterator<Item = &StepWork> + '_ {
        self.work_queue.iter()
    }

    /// Explicit calculation lifecycle state for the oldest step.
    pub fn calculation_status(&self) -> CalculationStatus {
        self.calculation.clone()
    }

    /// Current authoritative-state generation used in new calculation tokens.
    ///
    /// The editing layer increments this generation through
    /// [`Self::invalidate_calculation_for_authoritative_edit`] whenever
    /// positions or electronic inputs change at a consistent boundary.
    pub const fn authoritative_generation(&self) -> u64 {
        self.authoritative_generation
    }

    /// Whether a calculation can currently be started for the oldest step.
    pub fn calculation_needed(&self) -> bool {
        !matches!(self.playback, PlaybackState::Paused)
            && matches!(self.calculation, CalculationStatus::Idle)
            && !self.work_queue.is_empty()
    }

    /// Cumulative achieved-speed measurement.
    pub const fn achieved_speed(&self) -> AchievedSpeedMeasurement {
        self.achieved_speed
    }

    /// Resets the cumulative achieved-speed measurement.
    pub fn reset_achieved_speed_measurement(&mut self) {
        self.achieved_speed = AchievedSpeedMeasurement::default();
    }

    /// Changes the timestep used for future work after validating the scalar.
    /// Already enqueued work keeps its original timestep.
    pub fn set_timestep_fs(&mut self, value_fs: f64) -> Result<(), TimestepValidationError> {
        self.timestep = Timestep::new(value_fs)?;
        Ok(())
    }

    /// Changes the timestep used for future work.
    /// Already enqueued work keeps its original timestep.
    pub fn set_timestep(&mut self, timestep: Timestep) {
        self.timestep = timestep;
    }

    /// Changes requested speed after validating the scalar. This affects only
    /// how much simulation time is requested per wall-clock time; it never
    /// changes the fixed timestep.
    pub fn set_requested_speed_ratio(&mut self, value: f64) -> Result<(), QuantityError> {
        self.requested_speed = SpeedRatio::new(value)?;
        Ok(())
    }

    /// Changes requested speed using an already validated value.
    pub fn set_requested_speed(&mut self, speed: SpeedRatio) {
        self.requested_speed = speed;
    }

    /// Changes the backlog capacity. Existing work is retained even if it
    /// temporarily exceeds the new capacity; new continuous input is rejected
    /// until enough work commits.
    pub fn set_backlog_policy(&mut self, policy: BacklogPolicy) {
        self.backlog_policy = policy;
    }

    /// Pauses accumulation and integration commits.
    ///
    /// Pending work and calculations are not discarded. A calculation that
    /// completes while paused can become ready, but committing it remains
    /// forbidden until playback resumes or a single-step mode permits it.
    pub fn pause(&mut self) {
        self.playback = PlaybackState::Paused;
    }

    /// Resumes continuous playback unless a failed calculation is held.
    pub fn resume(&mut self) -> Result<(), ResumeError> {
        if matches!(self.calculation, CalculationStatus::Held { .. }) {
            return Err(ResumeError::StepHeld);
        }
        self.playback = PlaybackState::Running;
        Ok(())
    }

    /// Requests exactly one ordered integration step while paused.
    ///
    /// If older continuous work is already queued, that oldest work is the
    /// single-step target so ordering is never bypassed. If no work is queued,
    /// one new step with the current timestep is enqueued. The state returns to
    /// paused immediately after that one step is committed.
    pub fn request_single_step(&mut self) -> Result<StepWork, SingleStepError> {
        if matches!(self.calculation, CalculationStatus::Held { .. }) {
            return Err(SingleStepError::StepHeld);
        }
        match self.playback {
            PlaybackState::Running => return Err(SingleStepError::AlreadyRunning),
            PlaybackState::SingleStep => return Err(SingleStepError::AlreadySingleStepping),
            PlaybackState::Paused => {}
        }

        let target = match self.work_queue.front().copied() {
            Some(step) => step,
            None => self.enqueue_step(StepOrigin::SingleStep),
        };
        self.playback = PlaybackState::SingleStep;
        Ok(target)
    }

    /// Advances wall-clock time and converts it into bounded fixed-step work.
    ///
    /// In `Running`, requested simulation time is
    /// `elapsed_wall_clock * requested_speed`, independent of the timestep.
    /// In `Paused` no time is requested. In `SingleStep` no continuous time is
    /// requested; only the explicit step target progresses.
    pub fn advance_wall_clock(&mut self, elapsed_wall_clock: Duration) -> TickReport {
        if !matches!(self.playback, PlaybackState::Paused) {
            self.achieved_speed.observe_wall_clock(elapsed_wall_clock);
        }

        let mut enqueued_steps = Vec::new();
        let mut requested_simulation_fs = 0.0;
        let mut accepted_simulation_fs = 0.0;
        let mut rejected_simulation_fs = 0.0;

        if matches!(self.playback, PlaybackState::Running) {
            // Continuous playback is the only mode that materializes
            // accumulated fractional time. Pausing therefore freezes both time
            // commitment and further continuous work generation, while
            // preserving the remainder for a later resume.
            self.drain_accumulator(&mut enqueued_steps);

            requested_simulation_fs =
                wall_clock_to_simulation_fs(elapsed_wall_clock, self.requested_speed);
            let capacity_fs = self.continuous_input_capacity_fs();
            if requested_simulation_fs.is_finite() {
                accepted_simulation_fs = requested_simulation_fs.min(capacity_fs);
            } else {
                accepted_simulation_fs = capacity_fs;
            }
            rejected_simulation_fs = requested_simulation_fs - accepted_simulation_fs;

            self.accumulator_remainder_fs += accepted_simulation_fs;
            self.drain_accumulator(&mut enqueued_steps);
        }

        TickReport {
            wall_clock_elapsed: elapsed_wall_clock,
            requested_simulation_fs,
            accepted_simulation_fs,
            rejected_simulation_fs,
            enqueued_steps,
            calculation_needed: self.calculation_needed(),
        }
    }

    /// Starts calculation of the oldest uncommitted step.
    ///
    /// The step remains in the queue until it is committed. The returned token
    /// must be presented exactly by the asynchronous calculation adapter.
    pub fn begin_next_calculation(&mut self) -> Result<CalculationToken, BeginCalculationError> {
        if matches!(self.calculation, CalculationStatus::Held { .. }) {
            return Err(BeginCalculationError::StepHeld);
        }
        if !matches!(self.calculation, CalculationStatus::Idle) {
            return Err(BeginCalculationError::CalculationAlreadyActive);
        }
        if matches!(self.playback, PlaybackState::Paused) {
            return Err(BeginCalculationError::PlaybackPaused);
        }
        let Some(step) = self.work_queue.front().copied() else {
            return Err(BeginCalculationError::NoWork);
        };

        let token = CalculationToken {
            step_sequence: step.sequence,
            nonce: mint_process_unique_calculation_nonce(),
            authoritative_generation: self.authoritative_generation,
        };
        self.calculation = CalculationStatus::Pending { token, step };
        Ok(token)
    }

    /// Marks a pending calculation as successfully finished with finite,
    /// correctly shaped forces.
    ///
    /// The controller requires a [`ValidatedForceBatch`] as proof that the
    /// backend adapter performed finiteness/shape validation. The batch itself
    /// is not stored here because this control layer does not integrate atoms.
    /// This transition does **not** advance simulation time; call
    /// [`Self::commit_integrated_step`] after the external integrator has
    /// applied exactly this step.
    pub fn finish_calculation_with_validated_forces(
        &mut self,
        token: CalculationToken,
        validated_forces: &ValidatedForceBatch,
    ) -> Result<(), FinishCalculationError> {
        let (expected, step) = match &self.calculation {
            CalculationStatus::Pending { token, step } => (*token, *step),
            _ => return Err(FinishCalculationError::NotPending),
        };
        if expected != token {
            return Err(FinishCalculationError::TokenMismatch {
                expected,
                supplied: token,
            });
        }

        self.calculation = CalculationStatus::ReadyToIntegrate {
            token,
            step,
            force_count: validated_forces.len(),
        };
        Ok(())
    }

    /// Marks a pending calculation as failed. Playback is paused and the step
    /// remains first in the ordered queue for explicit retry/recovery.
    pub fn fail_calculation(
        &mut self,
        token: CalculationToken,
        failure: CalculationFailure,
    ) -> Result<(), FinishCalculationError> {
        let (expected, step) = match &self.calculation {
            CalculationStatus::Pending { token, step } => (*token, *step),
            _ => return Err(FinishCalculationError::NotPending),
        };
        if expected != token {
            return Err(FinishCalculationError::TokenMismatch {
                expected,
                supplied: token,
            });
        }

        self.calculation = CalculationStatus::Held {
            token,
            step,
            failure,
        };
        self.playback = PlaybackState::Paused;
        Ok(())
    }

    /// Marks a ready-to-integrate calculation as failed because integrating or
    /// committing exactly that step failed outside this control layer.
    ///
    /// This is the commit-time failure recovery path. The backend calculation
    /// already produced finite, correctly shaped forces that were accepted, so
    /// the failure belongs to the integration/commit stage: for example a
    /// domain exact-set mismatch when applying atom states, non-finite or
    /// overflowing simulation time, or integration arithmetic discovered too
    /// late. It does **not** imply backend nonconvergence; callers must choose
    /// a [`CalculationFailure`] kind that honestly describes the
    /// integration/commit failure rather than
    /// [`CalculationFailureKind::ConvergenceFailed`].
    ///
    /// The step is not skipped: it remains first in the ordered queue and the
    /// lifecycle transitions to [`CalculationStatus::Held`] for the same step,
    /// so recovery follows the same explicit path as a failed pending
    /// calculation ([`Self::retry_held_step`] before playback can resume or
    /// single-step). Playback is paused exactly as in
    /// [`Self::fail_calculation`]. No simulation time is committed and no atom
    /// state is mutated here; this method performs control bookkeeping only.
    ///
    /// [`CommitStepError::PlaybackPaused`] is **not** a failure and must not be
    /// reported through this path: a commit attempt rejected because playback
    /// is paused leaves the ready result intact, and the retained ready work
    /// remains committable once playback resumes or single-step mode permits
    /// it.
    pub fn fail_ready_calculation(
        &mut self,
        token: CalculationToken,
        failure: CalculationFailure,
    ) -> Result<(), FailReadyCalculationError> {
        let (expected, step) = match &self.calculation {
            CalculationStatus::ReadyToIntegrate { token, step, .. } => (*token, *step),
            _ => return Err(FailReadyCalculationError::NotReady),
        };
        if expected != token {
            return Err(FailReadyCalculationError::TokenMismatch {
                expected,
                supplied: token,
            });
        }

        self.calculation = CalculationStatus::Held {
            token,
            step,
            failure,
        };
        self.playback = PlaybackState::Paused;
        Ok(())
    }

    /// Cancels a pending calculation without treating it as a failure.
    ///
    /// The integration step remains first in the queue and can be started
    /// again. The new attempt receives a different nonce, allowing stale async
    /// results carrying this token to be rejected.
    pub fn cancel_calculation(
        &mut self,
        token: CalculationToken,
    ) -> Result<(), CancelCalculationError> {
        let expected = match &self.calculation {
            CalculationStatus::Pending { token, .. } => *token,
            _ => return Err(CancelCalculationError::NotPending),
        };
        if expected != token {
            return Err(CancelCalculationError::TokenMismatch {
                expected,
                supplied: token,
            });
        }

        self.calculation = CalculationStatus::Idle;
        Ok(())
    }

    /// Invalidates any pending, ready or held calculation after the
    /// authoritative positions or electronic inputs changed at a consistent
    /// boundary.
    ///
    /// This method increments the authoritative-state generation and returns the
    /// lifecycle to idle. The caller must use the returned token/status to stop
    /// or disregard the corresponding backend job; even if that job later
    /// finishes, its old token can no longer be accepted. Ordered integration
    /// work, accumulator credit, playback state and committed simulation time
    /// are preserved. In particular, unstarted steps are not skipped: they will
    /// be calculated against the edited state when playback permits.
    ///
    /// Clearing a held failure is deliberate because that failure describes the
    /// pre-edit state. Playback is still not resumed implicitly.
    pub fn invalidate_calculation_for_authoritative_edit(
        &mut self,
    ) -> AuthoritativeEditInvalidation {
        self.authoritative_generation = self
            .authoritative_generation
            .checked_add(1)
            .expect("authoritative generation overflow");

        let invalidated_calculation = if matches!(self.calculation, CalculationStatus::Idle) {
            None
        } else {
            Some(self.calculation.clone())
        };
        self.calculation = CalculationStatus::Idle;

        AuthoritativeEditInvalidation {
            new_authoritative_generation: self.authoritative_generation,
            invalidated_calculation,
            preserved_uncommitted_step_count: self.work_queue.len(),
        }
    }

    /// Releases a failed held step so a fresh calculation can be started.
    ///
    /// The step is not skipped and playback is not automatically resumed; the
    /// caller chooses whether to resume continuous playback or single-step.
    pub fn retry_held_step(&mut self) -> Result<StepWork, RetryHeldStepError> {
        let step = match &self.calculation {
            CalculationStatus::Held { step, .. } => *step,
            _ => return Err(RetryHeldStepError::NoHeldStep),
        };

        self.calculation = CalculationStatus::Idle;
        Ok(step)
    }

    /// Commits simulation-time bookkeeping after an external integrator has
    /// integrated exactly the ready step.
    ///
    /// No positions or velocities are modified here. Committing is forbidden
    /// while paused, so a calculation that finishes after the pause request
    /// cannot advance time until playback resumes. In `SingleStep`, the first
    /// successful commit returns playback to paused.
    pub fn commit_integrated_step(
        &mut self,
        token: CalculationToken,
    ) -> Result<StepCommit, CommitStepError> {
        let (expected, step) = match &self.calculation {
            CalculationStatus::ReadyToIntegrate { token, step, .. } => (*token, *step),
            _ => return Err(CommitStepError::NotReady),
        };
        if expected != token {
            return Err(CommitStepError::TokenMismatch {
                expected,
                supplied: token,
            });
        }
        if matches!(self.playback, PlaybackState::Paused) {
            return Err(CommitStepError::PlaybackPaused);
        }

        let start_fs = self.simulation_time_fs;
        let end_fs = start_fs + step.timestep.as_femtoseconds();
        if !end_fs.is_finite() {
            return Err(CommitStepError::TimeOverflow);
        }

        let work = self
            .work_queue
            .pop_front()
            .expect("a ready calculation must correspond to the queue front");
        debug_assert_eq!(work.sequence, step.sequence);
        debug_assert_eq!(work.timestep, step.timestep);

        self.simulation_time_fs = end_fs;
        self.achieved_speed.record_committed_step(step.timestep);
        self.calculation = CalculationStatus::Idle;
        if matches!(self.playback, PlaybackState::SingleStep) {
            self.playback = PlaybackState::Paused;
        }

        Ok(StepCommit {
            sequence: step.sequence,
            origin: step.origin,
            timestep: step.timestep,
            start_time: Femtoseconds::new(start_fs)
                .expect("simulation start time is finite by invariant"),
            end_time: Femtoseconds::new(end_fs).expect("end time was checked finite"),
        })
    }

    fn enqueue_step(&mut self, origin: StepOrigin) -> StepWork {
        let work = StepWork {
            sequence: self.next_step_sequence,
            timestep: self.timestep,
            origin,
        };
        self.next_step_sequence = self
            .next_step_sequence
            .checked_add(1)
            .expect("step sequence overflow");
        self.work_queue.push_back(work);
        work
    }

    fn drain_accumulator(&mut self, enqueued_steps: &mut Vec<StepWork>) {
        let timestep_fs = self.timestep.as_femtoseconds();
        while self.accumulator_remainder_fs >= timestep_fs
            && self.work_queue.len() < self.backlog_policy.max_uncommitted_steps()
        {
            self.accumulator_remainder_fs -= timestep_fs;
            let work = self.enqueue_step(StepOrigin::Continuous);
            enqueued_steps.push(work);
        }
    }

    fn continuous_input_capacity_fs(&self) -> f64 {
        let timestep_fs = self.timestep.as_femtoseconds();
        let available_step_equivalents =
            self.backlog_policy.max_uncommitted_steps() as f64 - self.work_queue.len() as f64;
        (available_step_equivalents * timestep_fs - self.accumulator_remainder_fs).max(0.0)
    }
}

impl Default for SimulationController {
    fn default() -> Self {
        Self::with_settings(
            Timestep::default(),
            SpeedRatio::new(DEFAULT_REQUESTED_SPEED_RATIO).expect("default speed ratio is valid"),
            BacklogPolicy::default(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::stability::validate_cartesian_forces_electronvolt_per_angstrom;
    use std::time::Duration;

    fn tiny_speed_controller(timestep_fs: f64, capacity: usize) -> SimulationController {
        SimulationController::with_settings(
            Timestep::new(timestep_fs).unwrap(),
            SpeedRatio::new(1.0e-15).unwrap(),
            BacklogPolicy::new(capacity).unwrap(),
        )
    }

    fn empty_zero_atom_forces() -> ValidatedForceBatch {
        validate_cartesian_forces_electronvolt_per_angstrom(&[], 0)
            .expect("an empty force batch is valid for a zero-atom system")
    }

    fn complete_oldest_zero_atom_step(controller: &mut SimulationController) -> StepCommit {
        let token = controller
            .begin_next_calculation()
            .expect("test step should need a calculation");
        let forces = empty_zero_atom_forces();
        controller
            .finish_calculation_with_validated_forces(token, &forces)
            .expect("zero-atom calculation completion should be accepted");
        controller
            .commit_integrated_step(token)
            .expect("zero-atom step should commit")
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual {actual}, expected {expected}, tolerance {tolerance}"
        );
    }

    #[test]
    fn default_controller_is_running_at_half_fs_even_without_atoms() {
        let controller = SimulationController::default();

        assert_eq!(controller.playback_state(), PlaybackState::Running);
        assert_eq!(controller.timestep().as_femtoseconds(), DEFAULT_TIMESTEP_FS);
        assert_eq!(controller.uncommitted_step_count(), 0);
        assert_eq!(controller.simulation_time().as_f64(), 0.0);
    }

    #[test]
    fn timestep_validation_accepts_positive_finite_and_rejects_invalid_values() {
        assert_eq!(
            Timestep::new(0.0),
            Err(TimestepValidationError::NonPositive)
        );
        assert_eq!(
            Timestep::new(-0.1),
            Err(TimestepValidationError::NonPositive)
        );
        assert_eq!(
            Timestep::new(f64::NAN),
            Err(TimestepValidationError::NonFinite)
        );
        assert_eq!(
            Timestep::new(f64::INFINITY),
            Err(TimestepValidationError::NonFinite)
        );

        let mut controller = SimulationController::default();
        controller.set_timestep_fs(0.25).unwrap();
        assert_eq!(controller.timestep().as_femtoseconds(), 0.25);
        assert!(controller.set_timestep_fs(f64::NAN).is_err());
        assert_eq!(
            controller.timestep().as_femtoseconds(),
            0.25,
            "failed edits must not replace the valid timestep"
        );
    }

    #[test]
    fn requested_speed_edit_is_validated_without_changing_timestep() {
        let mut controller = SimulationController::default();
        let timestep_before = controller.timestep();

        assert!(controller.set_requested_speed_ratio(0.0).is_err());
        assert!(controller.set_requested_speed_ratio(f64::NAN).is_err());
        assert_eq!(
            controller.requested_speed().as_f64(),
            DEFAULT_REQUESTED_SPEED_RATIO
        );

        controller.set_requested_speed_ratio(1.0e-12).unwrap();
        assert_eq!(controller.requested_speed().as_f64(), 1.0e-12);
        assert_eq!(controller.timestep(), timestep_before);
    }

    #[test]
    fn timestep_serialization_is_validated() {
        let encoded = serde_json::to_string(&Timestep::default()).unwrap();
        assert_eq!(encoded, "0.5");
        let decoded: Timestep = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, Timestep::default());
        assert!(serde_json::from_str::<Timestep>("0.0").is_err());
        assert!(serde_json::from_str::<Timestep>("-0.5").is_err());
    }

    #[test]
    fn accumulator_emits_contiguous_steps_in_order_and_preserves_remainder() {
        let mut controller = tiny_speed_controller(0.5, 10);

        let first = controller.advance_wall_clock(Duration::from_millis(600));
        assert_close(first.requested_simulation_fs, 0.6, 1.0e-12);
        assert_close(first.accepted_simulation_fs, 0.6, 1.0e-12);
        assert_close(first.rejected_simulation_fs, 0.0, 1.0e-12);
        assert_eq!(
            first
                .enqueued_steps
                .iter()
                .map(|step| step.sequence())
                .collect::<Vec<_>>(),
            vec![0]
        );
        assert!(first.calculation_needed);
        assert_close(controller.accumulator_remainder().as_f64(), 0.1, 1.0e-12);

        let second = controller.advance_wall_clock(Duration::from_millis(600));
        assert_eq!(
            second
                .enqueued_steps
                .iter()
                .map(|step| step.sequence())
                .collect::<Vec<_>>(),
            vec![1]
        );
        assert_close(controller.accumulator_remainder().as_f64(), 0.2, 1.0e-12);
        assert_eq!(
            controller
                .queued_steps()
                .map(|step| step.sequence())
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
    }

    #[test]
    fn bounded_backlog_rejects_new_input_without_skipping_accepted_steps() {
        let mut controller = tiny_speed_controller(0.5, 3);

        let report = controller.advance_wall_clock(Duration::from_millis(1750));
        assert_close(report.requested_simulation_fs, 1.75, 1.0e-12);
        assert_close(report.accepted_simulation_fs, 1.5, 1.0e-12);
        assert_close(report.rejected_simulation_fs, 0.25, 1.0e-12);
        assert_eq!(
            report
                .enqueued_steps
                .iter()
                .map(|step| step.sequence())
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(controller.uncommitted_step_count(), 3);

        complete_oldest_zero_atom_step(&mut controller);
        assert_eq!(
            controller
                .queued_steps()
                .map(|step| step.sequence())
                .collect::<Vec<_>>(),
            vec![1, 2]
        );

        let refill = controller.advance_wall_clock(Duration::from_millis(500));
        assert_eq!(
            refill
                .enqueued_steps
                .iter()
                .map(|step| step.sequence())
                .collect::<Vec<_>>(),
            vec![3]
        );
        assert_eq!(
            controller
                .queued_steps()
                .map(|step| step.sequence())
                .collect::<Vec<_>>(),
            vec![1, 2, 3],
            "new work must remain behind previously accepted steps"
        );
    }

    #[test]
    fn zero_backlog_capacity_is_rejected() {
        assert_eq!(BacklogPolicy::new(0), Err(BacklogPolicyError::ZeroCapacity));
    }

    #[test]
    fn pause_blocks_accumulation_and_commit_but_retains_ready_work() {
        let mut controller = tiny_speed_controller(0.5, 4);
        let _ = controller.advance_wall_clock(Duration::from_millis(600));
        let token = controller.begin_next_calculation().unwrap();

        controller.pause();
        assert_eq!(
            controller.begin_next_calculation(),
            Err(BeginCalculationError::CalculationAlreadyActive)
        );

        let forces = empty_zero_atom_forces();
        controller
            .finish_calculation_with_validated_forces(token, &forces)
            .expect("an already pending calculation may finish while paused");
        assert!(matches!(
            controller.calculation_status(),
            CalculationStatus::ReadyToIntegrate { .. }
        ));
        assert_eq!(
            controller.commit_integrated_step(token),
            Err(CommitStepError::PlaybackPaused)
        );
        assert_eq!(controller.simulation_time().as_f64(), 0.0);

        let paused_report = controller.advance_wall_clock(Duration::from_secs(2));
        assert_eq!(paused_report.requested_simulation_fs, 0.0);
        assert!(paused_report.enqueued_steps.is_empty());
        assert_eq!(controller.uncommitted_step_count(), 1);

        controller.resume().unwrap();
        let commit = controller.commit_integrated_step(token).unwrap();
        assert_eq!(commit.sequence(), 0);
        assert_close(commit.end_time().as_f64(), 0.5, 1.0e-12);
    }

    #[test]
    fn paused_controller_does_not_start_new_calculation() {
        let mut controller = tiny_speed_controller(0.5, 4);
        let _ = controller.advance_wall_clock(Duration::from_millis(600));

        controller.pause();
        assert_eq!(
            controller.begin_next_calculation(),
            Err(BeginCalculationError::PlaybackPaused)
        );
        assert_eq!(controller.calculation_status(), CalculationStatus::Idle);
        assert_eq!(
            controller.uncommitted_step_count(),
            1,
            "pausing must retain rather than skip accepted work"
        );
    }

    #[test]
    fn single_step_uses_calculation_lifecycle_and_returns_to_paused() {
        let mut controller = tiny_speed_controller(0.5, 4);
        assert_eq!(
            controller.request_single_step(),
            Err(SingleStepError::AlreadyRunning)
        );

        controller.pause();
        let target = controller.request_single_step().unwrap();
        assert_eq!(target.sequence(), 0);
        assert_eq!(target.origin(), StepOrigin::SingleStep);
        assert_eq!(controller.playback_state(), PlaybackState::SingleStep);

        let report = controller.advance_wall_clock(Duration::from_secs(1));
        assert_eq!(report.requested_simulation_fs, 0.0);
        assert!(report.enqueued_steps.is_empty());
        assert_eq!(controller.uncommitted_step_count(), 1);

        let token = controller.begin_next_calculation().unwrap();
        assert!(matches!(
            controller.calculation_status(),
            CalculationStatus::Pending { .. }
        ));
        let forces = empty_zero_atom_forces();
        controller
            .finish_calculation_with_validated_forces(token, &forces)
            .unwrap();
        assert_eq!(
            controller.simulation_time().as_f64(),
            0.0,
            "accepting a calculation alone must not advance time"
        );

        let commit = controller.commit_integrated_step(token).unwrap();
        assert_eq!(commit.sequence(), 0);
        assert_close(commit.end_time().as_f64(), 0.5, 1.0e-12);
        assert_eq!(controller.playback_state(), PlaybackState::Paused);
    }

    #[test]
    fn single_step_uses_oldest_continuous_work_without_bypassing_order() {
        let mut controller = tiny_speed_controller(0.5, 4);
        let _ = controller.advance_wall_clock(Duration::from_millis(600));
        assert_eq!(
            controller
                .queued_steps()
                .map(|step| step.sequence())
                .collect::<Vec<_>>(),
            vec![0]
        );

        controller.pause();
        let target = controller.request_single_step().unwrap();
        assert_eq!(target.sequence(), 0);
        assert_eq!(
            target.origin(),
            StepOrigin::Continuous,
            "already accepted continuous work remains ahead of newer work"
        );

        let commit = complete_oldest_zero_atom_step(&mut controller);
        assert_eq!(commit.sequence(), 0);
        assert_eq!(controller.playback_state(), PlaybackState::Paused);
    }

    #[test]
    fn calculation_tokens_detect_stale_completions_and_cancellation_allows_retry() {
        let mut controller = tiny_speed_controller(0.5, 4);
        let _ = controller.advance_wall_clock(Duration::from_millis(600));

        let first = controller.begin_next_calculation().unwrap();
        controller.cancel_calculation(first).unwrap();
        assert_eq!(controller.calculation_status(), CalculationStatus::Idle);

        let forces = empty_zero_atom_forces();
        assert_eq!(
            controller.finish_calculation_with_validated_forces(first, &forces),
            Err(FinishCalculationError::NotPending)
        );

        let second = controller.begin_next_calculation().unwrap();
        assert_eq!(second.step_sequence(), first.step_sequence());
        assert_ne!(second, first);
        assert_eq!(
            controller.finish_calculation_with_validated_forces(first, &forces),
            Err(FinishCalculationError::TokenMismatch {
                expected: second,
                supplied: first
            })
        );

        controller
            .finish_calculation_with_validated_forces(second, &forces)
            .unwrap();
        assert!(matches!(
            controller.calculation_status(),
            CalculationStatus::ReadyToIntegrate { force_count: 0, .. }
        ));
    }

    #[test]
    fn calculation_tokens_are_process_unique_across_controller_replacement() {
        // Regression test for cross-controller token reuse. Loading a scene
        // replaces the controller: step sequences restart at zero while the
        // persisted authoritative generation is restored exactly, and the
        // backend runtime with its in-flight workers survives the replacement.
        // With a per-controller nonce counter, the first post-load attempt at
        // step zero exactly reproduced a pre-load token, so a stale worker's
        // terminal message could be misattributed to the fresh attempt or the
        // fresh attempt's terminal message misdiscarded as detached output.
        let mut pre_load = tiny_speed_controller(0.5, 4);
        let _ = pre_load.advance_wall_clock(Duration::from_millis(600));
        let pre_load_token = pre_load.begin_next_calculation().unwrap();
        assert_eq!(pre_load_token.step_sequence(), 0);
        assert_eq!(pre_load_token.authoritative_generation(), 0);

        let mut post_load = SimulationController::restored_paused(
            Timestep::new(0.5).unwrap(),
            SpeedRatio::new(1.0e-15).unwrap(),
            BacklogPolicy::new(4).unwrap(),
            Femtoseconds::new(0.0).unwrap(),
            pre_load_token.authoritative_generation(),
        );
        post_load
            .resume()
            .expect("a restored controller has no held step");
        let _ = post_load.advance_wall_clock(Duration::from_millis(600));
        let post_load_token = post_load.begin_next_calculation().unwrap();

        assert_eq!(
            post_load_token.step_sequence(),
            pre_load_token.step_sequence(),
            "the regression scenario requires identical step sequences"
        );
        assert_eq!(
            post_load_token.authoritative_generation(),
            pre_load_token.authoritative_generation(),
            "the regression scenario requires identical generations"
        );
        assert_ne!(
            post_load_token, pre_load_token,
            "process-wide nonce allocation must make exact token reuse impossible"
        );
        assert_ne!(post_load_token.nonce(), pre_load_token.nonce());
    }

    #[test]
    fn calculation_nonces_are_unique_across_interleaved_controllers_and_retries() {
        // Stronger uniqueness evidence: interleave attempts from several
        // controllers whose step sequences and generations are all identical,
        // cancelling each attempt so the next attempt is a retry of the same
        // step. Every minted token must still be distinct.
        let mut controllers: Vec<SimulationController> = (0..3)
            .map(|_| {
                let mut controller = tiny_speed_controller(0.5, 8);
                let _ = controller.advance_wall_clock(Duration::from_millis(600));
                controller
            })
            .collect();

        let mut tokens = Vec::new();
        for _round in 0..4 {
            for controller in &mut controllers {
                let token = controller.begin_next_calculation().unwrap();
                controller
                    .cancel_calculation(token)
                    .expect("the attempt just started must cancel");
                tokens.push(token);
            }
        }

        assert!(
            tokens.iter().all(|token| token.step_sequence() == 0),
            "the test requires identical step sequences across controllers"
        );
        assert!(
            tokens
                .iter()
                .all(|token| token.authoritative_generation() == 0),
            "the test requires identical generations across controllers"
        );
        for (index, token) in tokens.iter().enumerate() {
            assert!(
                !tokens[..index].contains(token),
                "token {token:?} was minted more than once"
            );
        }
        let nonces: Vec<u64> = tokens.iter().map(|token| token.nonce()).collect();
        assert!(
            nonces.windows(2).all(|pair| pair[0] < pair[1]),
            "nonces must strictly increase in mint order within one thread"
        );
    }

    #[test]
    fn authoritative_edit_invalidates_pending_calculation_without_skipping_work() {
        let mut controller = tiny_speed_controller(0.5, 4);
        let _ = controller.advance_wall_clock(Duration::from_millis(600));
        let token = controller.begin_next_calculation().unwrap();
        assert_eq!(token.authoritative_generation(), 0);
        let remainder_before = controller.accumulator_remainder().as_f64();

        let report = controller.invalidate_calculation_for_authoritative_edit();

        assert_eq!(report.new_authoritative_generation(), 1);
        assert_eq!(controller.authoritative_generation(), 1);
        assert!(matches!(
            report.invalidated_calculation(),
            Some(CalculationStatus::Pending { token: invalidated, .. })
                if *invalidated == token
        ));
        assert_eq!(report.preserved_uncommitted_step_count(), 1);
        assert_eq!(
            controller
                .queued_steps()
                .map(|step| step.sequence())
                .collect::<Vec<_>>(),
            vec![0],
            "authoritative edits must not skip unstarted integration work"
        );
        assert_close(
            controller.accumulator_remainder().as_f64(),
            remainder_before,
            1.0e-15,
        );
        assert_eq!(controller.calculation_status(), CalculationStatus::Idle);

        let forces = empty_zero_atom_forces();
        assert_eq!(
            controller.finish_calculation_with_validated_forces(token, &forces),
            Err(FinishCalculationError::NotPending),
            "stale pre-edit calculation results must be rejected"
        );

        let fresh = controller.begin_next_calculation().unwrap();
        assert_eq!(fresh.step_sequence(), token.step_sequence());
        assert_eq!(fresh.authoritative_generation(), 1);
        assert_ne!(fresh, token);
    }

    #[test]
    fn authoritative_edit_clears_failure_hold_without_resuming_playback() {
        let mut controller = tiny_speed_controller(0.5, 4);
        let _ = controller.advance_wall_clock(Duration::from_millis(600));
        let token = controller.begin_next_calculation().unwrap();
        controller
            .fail_calculation(
                token,
                CalculationFailure::new(
                    CalculationFailureKind::BackendFailed,
                    "deterministic test failure",
                ),
            )
            .unwrap();
        assert!(matches!(
            controller.calculation_status(),
            CalculationStatus::Held { .. }
        ));

        let report = controller.invalidate_calculation_for_authoritative_edit();

        assert!(matches!(
            report.invalidated_calculation(),
            Some(CalculationStatus::Held { token: invalidated, .. })
                if *invalidated == token
        ));
        assert_eq!(controller.calculation_status(), CalculationStatus::Idle);
        assert_eq!(controller.playback_state(), PlaybackState::Paused);
        assert_eq!(controller.uncommitted_step_count(), 1);
        controller
            .resume()
            .expect("edit invalidation clears the pre-edit failure hold");
    }

    #[test]
    fn failed_nonfinite_force_holds_step_pauses_and_requires_explicit_retry() {
        let mut controller = tiny_speed_controller(0.5, 4);
        let _ = controller.advance_wall_clock(Duration::from_millis(600));
        let token = controller.begin_next_calculation().unwrap();

        let validation_error =
            validate_cartesian_forces_electronvolt_per_angstrom(&[[0.0, f64::NAN, 0.0]], 1)
                .unwrap_err();
        let failure = CalculationFailure::from_force_validation_error(&validation_error);
        assert_eq!(failure.kind(), CalculationFailureKind::NonFiniteForce);

        controller.fail_calculation(token, failure).unwrap();
        assert_eq!(controller.playback_state(), PlaybackState::Paused);
        assert!(matches!(
            controller.calculation_status(),
            CalculationStatus::Held { .. }
        ));
        assert_eq!(controller.resume(), Err(ResumeError::StepHeld));
        assert_eq!(
            controller.begin_next_calculation(),
            Err(BeginCalculationError::StepHeld)
        );
        assert_eq!(controller.uncommitted_step_count(), 1);

        let held = controller.retry_held_step().unwrap();
        assert_eq!(held.sequence(), 0);
        assert_eq!(
            controller.playback_state(),
            PlaybackState::Paused,
            "releasing a hold must not implicitly resume playback"
        );
        controller.resume().unwrap();
        let retry_token = controller.begin_next_calculation().unwrap();
        assert_eq!(retry_token.step_sequence(), 0);
        assert_ne!(retry_token, token);
    }

    #[test]
    fn fail_ready_calculation_holds_same_step_pauses_and_preserves_queue() {
        let mut controller = tiny_speed_controller(0.5, 4);
        let _ = controller.advance_wall_clock(Duration::from_millis(1100));
        assert_eq!(
            controller
                .queued_steps()
                .map(|step| step.sequence())
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
        let remainder_before = controller.accumulator_remainder().as_f64();

        let token = controller.begin_next_calculation().unwrap();
        let forces = empty_zero_atom_forces();
        controller
            .finish_calculation_with_validated_forces(token, &forces)
            .unwrap();
        assert!(matches!(
            controller.calculation_status(),
            CalculationStatus::ReadyToIntegrate { .. }
        ));
        assert_eq!(controller.playback_state(), PlaybackState::Running);

        let failure = CalculationFailure::new(
            CalculationFailureKind::IntegrationUnstable,
            "integrated state overflowed during external commit",
        );
        controller
            .fail_ready_calculation(token, failure.clone())
            .expect("a ready calculation with the exact token can be held");

        assert_eq!(
            controller.playback_state(),
            PlaybackState::Paused,
            "playback is paused exactly as in fail_calculation"
        );
        match controller.calculation_status() {
            CalculationStatus::Held {
                token: held_token,
                step,
                failure: held_failure,
            } => {
                assert_eq!(held_token, token);
                assert_eq!(step.sequence(), 0);
                assert_eq!(step.timestep().as_femtoseconds(), 0.5);
                assert_eq!(step.origin(), StepOrigin::Continuous);
                assert_eq!(
                    held_failure, failure,
                    "the integration/commit failure is preserved for diagnostics"
                );
            }
            other => panic!("expected held calculation, got {other:?}"),
        }
        assert_eq!(
            controller
                .queued_steps()
                .map(|step| step.sequence())
                .collect::<Vec<_>>(),
            vec![0, 1],
            "holding a ready step must not skip or reorder queued work"
        );
        assert_eq!(controller.uncommitted_step_count(), 2);
        assert_close(
            controller.accumulator_remainder().as_f64(),
            remainder_before,
            1.0e-15,
        );
        assert_eq!(
            controller.simulation_time().as_f64(),
            0.0,
            "holding must not commit simulation time"
        );
    }

    #[test]
    fn fail_ready_calculation_rejects_exact_token_mismatch() {
        let mut controller = tiny_speed_controller(0.5, 4);
        let _ = controller.advance_wall_clock(Duration::from_millis(600));

        let stale = controller.begin_next_calculation().unwrap();
        controller.cancel_calculation(stale).unwrap();
        let active = controller.begin_next_calculation().unwrap();
        assert_ne!(stale, active);
        let forces = empty_zero_atom_forces();
        controller
            .finish_calculation_with_validated_forces(active, &forces)
            .unwrap();

        assert_eq!(
            controller.fail_ready_calculation(
                stale,
                CalculationFailure::new(
                    CalculationFailureKind::IntegrationUnstable,
                    "stale asynchronous commit failure report",
                ),
            ),
            Err(FailReadyCalculationError::TokenMismatch {
                expected: active,
                supplied: stale
            }),
            "a stale token must be rejected by exact comparison"
        );

        assert!(
            matches!(
                controller.calculation_status(),
                CalculationStatus::ReadyToIntegrate { token, .. } if token == active
            ),
            "a rejected failure report must not disturb the ready calculation"
        );
        assert_eq!(
            controller.playback_state(),
            PlaybackState::Running,
            "a rejected failure report must not pause playback"
        );
        assert_eq!(controller.simulation_time().as_f64(), 0.0);
    }

    #[test]
    fn fail_ready_calculation_rejects_non_ready_states() {
        let mut controller = tiny_speed_controller(0.5, 4);
        let _ = controller.advance_wall_clock(Duration::from_millis(600));
        let token = controller.begin_next_calculation().unwrap();
        controller.cancel_calculation(token).unwrap();

        let failure = || {
            CalculationFailure::new(
                CalculationFailureKind::IntegrationUnstable,
                "commit failure reported against the wrong lifecycle state",
            )
        };

        assert_eq!(controller.calculation_status(), CalculationStatus::Idle);
        assert_eq!(
            controller.fail_ready_calculation(token, failure()),
            Err(FailReadyCalculationError::NotReady),
            "idle state has no ready calculation to hold"
        );

        let pending = controller.begin_next_calculation().unwrap();
        assert_eq!(
            controller.fail_ready_calculation(pending, failure()),
            Err(FailReadyCalculationError::NotReady),
            "even the exact active token is rejected while the calculation is \
             only pending; fail_calculation is the pending-stage path"
        );
        assert!(matches!(
            controller.calculation_status(),
            CalculationStatus::Pending { .. }
        ));
        assert_eq!(
            controller.playback_state(),
            PlaybackState::Running,
            "rejected failure reports must not mutate playback"
        );

        controller
            .fail_calculation(
                pending,
                CalculationFailure::new(
                    CalculationFailureKind::BackendFailed,
                    "deterministic test failure",
                ),
            )
            .unwrap();
        assert_eq!(
            controller.fail_ready_calculation(pending, failure()),
            Err(FailReadyCalculationError::NotReady),
            "an already held step cannot be failed again through the ready path"
        );
        assert!(matches!(
            controller.calculation_status(),
            CalculationStatus::Held { .. }
        ));
    }

    #[test]
    fn held_ready_step_blocks_commit_until_explicit_retry_and_recalculation() {
        let mut controller = tiny_speed_controller(0.5, 4);
        let _ = controller.advance_wall_clock(Duration::from_millis(1100));
        let token = controller.begin_next_calculation().unwrap();
        let forces = empty_zero_atom_forces();
        controller
            .finish_calculation_with_validated_forces(token, &forces)
            .unwrap();
        controller
            .fail_ready_calculation(
                token,
                CalculationFailure::new(
                    CalculationFailureKind::Other,
                    "domain exact-set mismatch during external commit",
                ),
            )
            .unwrap();

        assert_eq!(
            controller.commit_integrated_step(token),
            Err(CommitStepError::NotReady),
            "a held step is no longer ready, so it cannot be committed"
        );
        assert_eq!(controller.resume(), Err(ResumeError::StepHeld));
        assert_eq!(
            controller.begin_next_calculation(),
            Err(BeginCalculationError::StepHeld)
        );
        assert_eq!(
            controller.simulation_time().as_f64(),
            0.0,
            "no time may be committed while the step is held"
        );

        let held = controller.retry_held_step().unwrap();
        assert_eq!(held.sequence(), 0);
        assert_eq!(controller.calculation_status(), CalculationStatus::Idle);
        assert_eq!(
            controller.playback_state(),
            PlaybackState::Paused,
            "releasing the hold must not implicitly resume playback"
        );

        controller.resume().unwrap();
        let retry_token = controller.begin_next_calculation().unwrap();
        assert_eq!(retry_token.step_sequence(), 0);
        assert_ne!(retry_token, token);
        controller
            .finish_calculation_with_validated_forces(retry_token, &forces)
            .unwrap();
        let commit = controller.commit_integrated_step(retry_token).unwrap();
        assert_eq!(commit.sequence(), 0);
        assert_close(commit.end_time().as_f64(), 0.5, 1.0e-12);
        assert_close(controller.simulation_time().as_f64(), 0.5, 1.0e-12);
        assert_eq!(
            controller
                .queued_steps()
                .map(|step| step.sequence())
                .collect::<Vec<_>>(),
            vec![1],
            "exactly the retried step is committed; later work stays ordered behind it"
        );
    }

    #[test]
    fn fail_ready_calculation_does_not_advance_simulation_time() {
        let mut controller = tiny_speed_controller(0.5, 4);
        let _ = controller.advance_wall_clock(Duration::from_millis(1100));

        let first_commit = complete_oldest_zero_atom_step(&mut controller);
        assert_eq!(first_commit.sequence(), 0);
        assert_close(controller.simulation_time().as_f64(), 0.5, 1.0e-12);
        let measured_before = controller.achieved_speed().simulated_time_fs();

        let token = controller.begin_next_calculation().unwrap();
        let forces = empty_zero_atom_forces();
        controller
            .finish_calculation_with_validated_forces(token, &forces)
            .unwrap();
        controller
            .fail_ready_calculation(
                token,
                CalculationFailure::new(
                    CalculationFailureKind::IntegrationUnstable,
                    "integration arithmetic discovered too late",
                ),
            )
            .unwrap();

        assert_eq!(
            controller.simulation_time().as_f64(),
            0.5,
            "holding a ready step must not commit or advance simulation time"
        );
        assert_eq!(
            controller.achieved_speed().simulated_time_fs(),
            measured_before,
            "held steps are not committed work and must not enter the measurement"
        );

        let paused_tick = controller.advance_wall_clock(Duration::from_secs(2));
        assert!(paused_tick.enqueued_steps.is_empty());
        assert_eq!(
            controller.simulation_time().as_f64(),
            0.5,
            "paused accumulation must not advance time while the step is held"
        );
        assert_eq!(controller.uncommitted_step_count(), 1);
    }

    #[test]
    fn fail_ready_calculation_error_is_copy_comparable_and_consistently_displayed() {
        let expected = CalculationToken {
            step_sequence: 7,
            nonce: 3,
            authoritative_generation: 2,
        };
        let supplied = CalculationToken {
            step_sequence: 7,
            nonce: 4,
            authoritative_generation: 2,
        };
        let mismatch = FailReadyCalculationError::TokenMismatch { expected, supplied };
        let copied = mismatch;
        assert_eq!(mismatch, copied);
        assert_eq!(mismatch.clone(), mismatch);
        assert!(
            mismatch.to_string().contains("calculation token mismatch"),
            "token-mismatch display is consistent with neighboring error types"
        );
        assert_eq!(
            FailReadyCalculationError::NotReady.to_string(),
            "no calculation result is ready to integrate"
        );
        assert_ne!(
            FailReadyCalculationError::NotReady,
            FailReadyCalculationError::TokenMismatch { expected, supplied }
        );
    }

    #[test]
    fn achieved_speed_counts_committed_time_not_merely_enqueued_work() {
        let mut controller = tiny_speed_controller(0.5, 4);
        let _ = controller.advance_wall_clock(Duration::from_millis(600));
        assert_eq!(
            controller.achieved_speed().simulated_time_per_wall_time(),
            Some(0.0)
        );

        complete_oldest_zero_atom_step(&mut controller);
        let ratio = controller
            .achieved_speed()
            .simulated_time_per_wall_time()
            .unwrap();
        assert_close(ratio / 1.0e-15, 0.5 / 0.6, 1.0e-9);

        let wall_before_pause = controller.achieved_speed().wall_clock_elapsed();
        controller.pause();
        let _ = controller.advance_wall_clock(Duration::from_secs(10));
        assert_eq!(
            controller.achieved_speed().wall_clock_elapsed(),
            wall_before_pause,
            "paused wall time is excluded from achieved-speed denominator"
        );
    }

    #[test]
    fn requested_speed_is_independent_of_timestep_when_work_completes() {
        fn run(timestep_fs: f64) -> (f64, f64, usize) {
            let mut controller = tiny_speed_controller(timestep_fs, 16);
            let report = controller.advance_wall_clock(Duration::from_millis(1100));
            let enqueued = report.enqueued_steps.len();
            while controller.uncommitted_step_count() > 0 {
                complete_oldest_zero_atom_step(&mut controller);
            }
            (
                controller.simulation_time().as_f64(),
                controller
                    .achieved_speed()
                    .simulated_time_per_wall_time()
                    .unwrap(),
                enqueued,
            )
        }

        let (time_half, speed_half, steps_half) = run(0.5);
        let (time_quarter, speed_quarter, steps_quarter) = run(0.25);

        assert_eq!(steps_half, 2);
        assert_eq!(steps_quarter, 4);
        assert_close(time_half, 1.0, 1.0e-12);
        assert_close(time_quarter, 1.0, 1.0e-12);
        assert_close(speed_half, speed_quarter, 1.0e-24);
    }

    #[test]
    fn timestep_edits_apply_to_newly_enqueued_work() {
        let mut controller = tiny_speed_controller(0.5, 8);
        controller.set_timestep_fs(0.25).unwrap();
        let report = controller.advance_wall_clock(Duration::from_millis(300));

        assert_eq!(report.enqueued_steps.len(), 1);
        assert_eq!(report.enqueued_steps[0].timestep().as_femtoseconds(), 0.25);
    }

    #[test]
    fn timestep_edit_does_not_rewrite_already_accepted_work() {
        let mut controller = tiny_speed_controller(0.5, 8);
        let first = controller.advance_wall_clock(Duration::from_millis(600));
        assert_eq!(first.enqueued_steps[0].timestep().as_femtoseconds(), 0.5);

        controller.set_timestep_fs(0.25).unwrap();
        let second = controller.advance_wall_clock(Duration::from_millis(250));

        assert_eq!(second.enqueued_steps.len(), 1);
        assert_eq!(second.enqueued_steps[0].sequence(), 1);
        assert_eq!(second.enqueued_steps[0].timestep().as_femtoseconds(), 0.25);
        assert_eq!(
            controller
                .queued_steps()
                .map(|step| step.timestep().as_femtoseconds())
                .collect::<Vec<_>>(),
            vec![0.5, 0.25],
            "already accepted work must retain its original fixed step"
        );
    }

    fn regression_tokens() -> (CalculationToken, CalculationToken, &'static str) {
        let expected = CalculationToken {
            step_sequence: 7,
            nonce: 3,
            authoritative_generation: 2,
        };
        let supplied = CalculationToken {
            step_sequence: 7,
            nonce: 4,
            authoritative_generation: 2,
        };
        let text = "calculation token mismatch: expected CalculationToken { step_sequence: 7, nonce: 3, authoritative_generation: 2 }, supplied CalculationToken { step_sequence: 7, nonce: 4, authoritative_generation: 2 }";
        (expected, supplied, text)
    }

    #[test]
    fn timestep_validation_error_display_matches_default_english_exactly() {
        for (error, expected) in [
            (
                TimestepValidationError::NonFinite,
                "timestep must be finite",
            ),
            (
                TimestepValidationError::NonPositive,
                "timestep must be greater than zero femtoseconds",
            ),
        ] {
            assert_eq!(error.to_string(), expected, "variant {error:?}");
            assert!(std::error::Error::source(&error).is_none());
        }
    }

    #[test]
    fn backlog_policy_error_display_matches_default_english_exactly() {
        let error = BacklogPolicyError::ZeroCapacity;
        assert_eq!(
            error.to_string(),
            "backlog capacity must be at least one step"
        );
        assert!(std::error::Error::source(&error).is_none());
    }

    #[test]
    fn begin_calculation_error_display_matches_default_english_exactly() {
        for (error, expected) in [
            (
                BeginCalculationError::NoWork,
                "no integration step is waiting for calculation",
            ),
            (BeginCalculationError::PlaybackPaused, "playback is paused"),
            (
                BeginCalculationError::CalculationAlreadyActive,
                "a calculation is already pending or ready",
            ),
            (
                BeginCalculationError::StepHeld,
                "the failed calculation is held; retry it explicitly before starting again",
            ),
        ] {
            assert_eq!(error.to_string(), expected, "variant {error:?}");
            assert!(std::error::Error::source(&error).is_none());
        }
    }

    #[test]
    fn finish_calculation_error_display_matches_default_english_exactly() {
        let (expected_token, supplied_token, mismatch_text) = regression_tokens();
        for (error, expected) in [
            (
                FinishCalculationError::NotPending,
                "no matching calculation is pending",
            ),
            (
                FinishCalculationError::TokenMismatch {
                    expected: expected_token,
                    supplied: supplied_token,
                },
                mismatch_text,
            ),
        ] {
            assert_eq!(error.to_string(), expected, "variant {error:?}");
            assert!(std::error::Error::source(&error).is_none());
        }
    }

    #[test]
    fn fail_ready_calculation_error_display_matches_default_english_exactly() {
        let (expected_token, supplied_token, mismatch_text) = regression_tokens();
        for (error, expected) in [
            (
                FailReadyCalculationError::NotReady,
                "no calculation result is ready to integrate",
            ),
            (
                FailReadyCalculationError::TokenMismatch {
                    expected: expected_token,
                    supplied: supplied_token,
                },
                mismatch_text,
            ),
        ] {
            assert_eq!(error.to_string(), expected, "variant {error:?}");
            assert!(std::error::Error::source(&error).is_none());
        }
    }

    #[test]
    fn cancel_calculation_error_display_matches_default_english_exactly() {
        let (expected_token, supplied_token, mismatch_text) = regression_tokens();
        for (error, expected) in [
            (
                CancelCalculationError::NotPending,
                "no matching calculation is pending",
            ),
            (
                CancelCalculationError::TokenMismatch {
                    expected: expected_token,
                    supplied: supplied_token,
                },
                mismatch_text,
            ),
        ] {
            assert_eq!(error.to_string(), expected, "variant {error:?}");
            assert!(std::error::Error::source(&error).is_none());
        }
    }

    #[test]
    fn commit_step_error_display_matches_default_english_exactly() {
        let (expected_token, supplied_token, mismatch_text) = regression_tokens();
        for (error, expected) in [
            (
                CommitStepError::NotReady,
                "no calculation result is ready to integrate",
            ),
            (
                CommitStepError::TokenMismatch {
                    expected: expected_token,
                    supplied: supplied_token,
                },
                mismatch_text,
            ),
            (
                CommitStepError::PlaybackPaused,
                "playback is paused; the ready step is retained but cannot be committed",
            ),
            (
                CommitStepError::TimeOverflow,
                "simulation time would overflow",
            ),
        ] {
            assert_eq!(error.to_string(), expected, "variant {error:?}");
            assert!(std::error::Error::source(&error).is_none());
        }
    }

    #[test]
    fn resume_error_display_matches_default_english_exactly() {
        let error = ResumeError::StepHeld;
        assert_eq!(
            error.to_string(),
            "a failed calculation is held; release it for retry before resuming"
        );
        assert!(std::error::Error::source(&error).is_none());
    }

    #[test]
    fn single_step_error_display_matches_default_english_exactly() {
        for (error, expected) in [
            (
                SingleStepError::AlreadyRunning,
                "pause continuous playback before requesting a single step",
            ),
            (
                SingleStepError::AlreadySingleStepping,
                "a single-step request is already active",
            ),
            (
                SingleStepError::StepHeld,
                "a failed calculation is held; release it for retry before stepping",
            ),
        ] {
            assert_eq!(error.to_string(), expected, "variant {error:?}");
            assert!(std::error::Error::source(&error).is_none());
        }
    }

    #[test]
    fn retry_held_step_error_display_matches_default_english_exactly() {
        let error = RetryHeldStepError::NoHeldStep;
        assert_eq!(error.to_string(), "no failed calculation is held");
        assert!(std::error::Error::source(&error).is_none());
    }
}
