//! Asynchronous genuine velocity-Verlet backend coordination.
//!
//! One controller [`CalculationToken`] denotes one complete logical dynamics
//! step here, not merely one electronic-structure call. A worker performs the
//! initial single point `F0`, integrates positions, performs the end-point
//! single point `F1`, and finishes the velocity-Verlet velocity update. The
//! worker is deliberately pure computation: it never mutates a chemical scene,
//! session state, or simulation-controller bookkeeping. The parent integration
//! layer remains responsible for token staleness checks and authoritative
//! commits.
//!
//! The implementation uses only `std::thread` and `std::sync::mpsc`; there is
//! no async runtime. Cancellation is cooperative and uses the same atomic flag
//! passed to subprocess-backed [`QuantumBackend`] adapters.
//!
//! # Lifecycle hardening policy
//!
//! Rust threads cannot be terminated portably, so worker supervision must
//! separate two notions that are easy to confuse:
//!
//! * logical terminal ownership — whether one exact token has already produced
//!   its one authoritative outcome; and
//! * physical occupancy — whether the OS thread, subprocess adapter or native
//!   call represented by that worker can still be executing.
//!
//! A worker that never finishes must not keep the parent waiting forever for a
//! logical outcome, but hiding that physical occupancy would be worse: another
//! start could overlap backend work invisibly. The runtime therefore applies a
//! bounded, explicit unresponsive-worker policy with two conservative,
//! documented triggers:
//!
//! * [`DEFAULT_WORKER_STALL_CEILING`]: a wall-clock ceiling measured from worker
//!   spawn. Production subprocess adapters already enforce their own per-call
//!   wall-clock timeouts (both stock adapters default to 120 s per single
//!   point), so a legitimate two-call logical step cannot exceed roughly five
//!   minutes under default adapter configuration even when both calls time out.
//!   The default ceiling is several times that worst case, so it cannot fire
//!   for any legitimately progressing default-configured calculation; it exists
//!   only to convert a genuinely wedged thread (deadlock, a custom backend
//!   without timeouts, an adapter defect) from an infinite logical stall into
//!   one honest internal failure.
//! * [`DEFAULT_CANCELLATION_RESPONSE_GRACE`]: once cancellation has been
//!   requested, the worker must finish within this grace. Cancellation is
//!   observed at phase checkpoints and inside subprocess adapters at the
//!   process-poll boundary (a few seconds of kill grace at most), and a
//!   cancelled attempt's output is never committable anyway, so this trigger
//!   can never destroy valid science.
//!
//! When either trigger expires the worker is declared unresponsive and is
//! logically detached from result attribution: exactly one terminal
//! [`VerletStepError::Internal`] failure is synthesized for that token, and any
//! late channel message the thread may eventually send is consumed and
//! discarded by token. The join handle is **not** dropped at that point. It is
//! retained as physical liveness evidence, [`BackendVerletRuntime::worker_thread_busy`]
//! remains true, and starts fail closed until the OS thread actually finishes
//! and is reaped. Thus supervision restores an honest logical terminal without
//! ever pretending that termination is possible or permitting invisible
//! overlapping backend work. Reaping a finished detached worker never surfaces
//! a second terminal, even if that thread panicked or sent late output.
//!
//! Terminal-evidence freshness is pinned as well. Last
//! diagnostics/error/provenance are updated only for a terminal message that
//! (a) belongs to the most recently started worker and (b) whose worker never
//! received a cancellation request. Older-token terminal messages are always
//! returned in channel order for token-exact parent handling, but they are
//! superseded evidence and never masquerade as fresh. Finally, cancellation is
//! coherent at the drain boundary: cancellation remains acceptable until the
//! terminal is classified/observed, not merely until `JoinHandle::is_finished`
//! becomes true. In particular, cancellation may still be accepted after
//! physical completion — including after the finished handle has been reaped —
//! while the terminal waits unobserved. A queued completed success that is
//! cancellation-requested in that window is never surfaced as committable; it
//! is rewritten to [`VerletStepError::Cancelled`] at phase
//! [`VerletPhase::Completion`], matching the worker's own final checkpoint.
//! Genuine mid-flight failures are never rewritten.
//!
//! # Optional token-bound Langevin thermostatting
//!
//! By default the worker performs plain velocity Verlet. A parent that wants
//! production Langevin dynamics attaches an immutable [`LangevinStepPlan`] to
//! the start call through
//! [`BackendVerletRuntime::start_snapshot_with_langevin_plan`]. The worker then
//! executes the exact `O(dt/2)-VV(dt)-O(dt/2)` operator splitting from
//! [`crate::simulation::langevin`]: an exact Ornstein–Uhlenbeck velocity
//! half-step, the genuine two-single-point velocity-Verlet step over `dt`, and
//! a second exact Ornstein–Uhlenbeck half-step. Because the Ornstein–Uhlenbeck
//! update is velocity-only, the initial force evaluation still happens exactly
//! at the snapshot positions and the end-point force evaluation exactly at the
//! velocity-Verlet end positions.
//!
//! Randomness ownership is deliberately one-sided:
//!
//! * The worker never owns, seeds, advances, persists, or commits any random
//!   generator. It only consumes the immutable pre-sampled keyed noise batch
//!   carried by the plan. The parent integration layer samples candidate noise
//!   from its own generator and advances that generator only when the step is
//!   authoritatively committed; stale, cancelled, or failed attempts therefore
//!   never consume randomness.
//! * The plan is bound to one calculation attempt by an exact
//!   [`CalculationToken`] copy and by an exact thermostat-input expectation
//!   (stable atom IDs, velocities and masses the noise was sampled for). The
//!   worker validates both bindings plus the keyed noise batch before any
//!   backend work is performed, so a mismatched or defective plan fails fast
//!   without wasting single-point calculations and without consuming the noise
//!   for any other purpose. Validation failures are integration-layer input
//!   inconsistencies, not chemistry data; they surface as
//!   [`VerletStepError::Internal`] because the backend-independent terminal
//!   error taxonomy has no thermostat-plan variant.
//! * Noise is immutable for the entire step. The kernels only borrow the batch,
//!   and cancellation or failure paths drop the plan without altering it. A
//!   zero-atom input requires exactly zero noise records and zero expectation
//!   records and consumes nothing; every count is validated exactly rather
//!   than special-cased.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use bevy::prelude::Resource;

use crate::backend::{
    BackendDescriptor, BackendError, BackendGeometryAtom, CalculationSnapshot, QuantumBackend,
    SinglePointOutput, SinglePointRequest,
};
use crate::domain::AtomId;
use crate::i18n::{tr, tr_args};
use crate::simulation::{
    CalculationToken, ForceValidationError, GradientConversionError, IntegratedAtomState,
    IntegratedPosition, IntegrationError, IntegratorAtomInput, KeyedForce, KeyedGradient,
    KeyedLangevinNoise, LangevinIntegrationError, LangevinNoisePhase, LangevinPositionStep,
    LangevinSettings, ThermostatAtomInput, ValidatedForceBatch,
    keyed_gradients_hartree_per_bohr_to_forces_ev_per_angstrom, langevin_finish,
    langevin_positions, validate_cartesian_forces_electronvolt_per_angstrom,
    velocity_verlet_finish, velocity_verlet_positions,
};

/// Diagnostic emitted when the end-point backend output has no bond-order evidence.
///
/// Absence of this optional analysis is not a dynamics failure. Connectivity
/// consumers must keep any previous connectivity labelled stale rather than
/// treating missing backend data as a refreshed analysis.
pub const MISSING_END_BOND_ORDER_EVIDENCE_DIAGNOSTIC: &str = "end-position single point did not return bond-order evidence; connectivity cannot be refreshed and any existing connectivity remains stale";

/// Default wall-clock ceiling after which an unfinished worker is declared
/// unresponsive.
///
/// Both stock subprocess adapters enforce their own per-call wall-clock
/// timeouts (120 s per single point by default), so one legitimate logical step
/// — two sequential backend calls plus negligible pure-Rust integration work —
/// finishes in roughly five minutes under default adapter configuration even
/// when both calls time out. Fifteen minutes is several times that worst case:
/// the ceiling cannot fire for a legitimately progressing default-configured
/// calculation, but it converts a genuinely wedged thread into one honest
/// internal failure instead of an infinite stall. Embedders that configure
/// longer adapter timeouts, or backends without internal timeouts, can raise
/// the ceiling with [`BackendVerletRuntime::with_worker_stall_ceiling`]. The
/// clock is wall-clock since spawn, so a system sleep can count towards it;
/// hitting the ceiling is always reported honestly rather than silently.
pub const DEFAULT_WORKER_STALL_CEILING: Duration = Duration::from_secs(15 * 60);

/// Default grace after a cancellation request within which a worker must
/// finish before being declared unresponsive.
///
/// Cancellation is cooperative: workers observe the shared flag at phase
/// checkpoints, and subprocess adapters additionally observe it at the
/// process-poll boundary and tear the child down within a few seconds of kill
/// grace. Thirty seconds is several times that worst legitimate wind-down.
/// Because a cancellation-requested attempt's output is never committable in
/// the first place, this grace expiring can never destroy valid science; it
/// only replaces a silent indefinite wind-down with one honest internal
/// failure. Embedders can adjust it with
/// [`BackendVerletRuntime::with_cancellation_response_grace`].
pub const DEFAULT_CANCELLATION_RESPONSE_GRACE: Duration = Duration::from_secs(30);

/// Ordered phase of one complete two-single-point velocity-Verlet step.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum VerletPhase {
    /// Initial single-point calculation at the immutable snapshot positions.
    InitialSinglePoint,
    /// Conversion of `F0` and the position-only half of velocity Verlet.
    PositionIntegration,
    /// End-point single-point calculation at the integrated positions.
    EndSinglePoint,
    /// Conversion of `F1` and the velocity-finishing half of velocity Verlet.
    VelocityIntegration,
    /// Final force-batch validation, result assembly and terminal message send.
    Completion,
}

impl VerletPhase {
    /// Stable human-readable phase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InitialSinglePoint => "initial single point",
            Self::PositionIntegration => "position integration",
            Self::EndSinglePoint => "end single point",
            Self::VelocityIntegration => "velocity integration",
            Self::Completion => "completion",
        }
    }

    const fn atomic_value(self) -> u8 {
        match self {
            Self::InitialSinglePoint => 0,
            Self::PositionIntegration => 1,
            Self::EndSinglePoint => 2,
            Self::VelocityIntegration => 3,
            Self::Completion => 4,
        }
    }

    const fn from_atomic_value(value: u8) -> Self {
        match value {
            0 => Self::InitialSinglePoint,
            1 => Self::PositionIntegration,
            2 => Self::EndSinglePoint,
            3 => Self::VelocityIntegration,
            // The atomic is private to this module, so values outside this
            // range should be impossible. Reporting completion is safer than
            // panicking in a diagnostic query if memory is ever corrupted.
            _ => Self::Completion,
        }
    }
}

impl fmt::Display for VerletPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::InitialSinglePoint => tr("verlet-phase-initial-single-point"),
            Self::PositionIntegration => tr("verlet-phase-position-integration"),
            Self::EndSinglePoint => tr("verlet-phase-end-single-point"),
            Self::VelocityIntegration => tr("verlet-phase-velocity-integration"),
            Self::Completion => tr("verlet-phase-completion"),
        };
        f.write_str(&text)
    }
}

/// Wall-clock timing metadata for one completed logical velocity-Verlet step.
///
/// Single-point durations measure the blocking backend calls themselves.
/// Output-processing durations include shape/finiteness/convergence validation
/// and gradient-to-force conversion. `total_elapsed` additionally includes the
/// small amount of coordination and result-assembly work not assigned to a
/// named phase.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VerletStepTimings {
    initial_single_point_elapsed: Duration,
    initial_output_processing_elapsed: Duration,
    position_integration_elapsed: Duration,
    end_single_point_elapsed: Duration,
    end_output_processing_elapsed: Duration,
    velocity_integration_elapsed: Duration,
    completion_elapsed: Duration,
    total_elapsed: Duration,
}

impl VerletStepTimings {
    /// Blocking initial single-point backend-call duration.
    pub const fn initial_single_point_elapsed(self) -> Duration {
        self.initial_single_point_elapsed
    }

    /// Initial-output validation and gradient-conversion duration.
    pub const fn initial_output_processing_elapsed(self) -> Duration {
        self.initial_output_processing_elapsed
    }

    /// Position-integration and end-request construction duration.
    pub const fn position_integration_elapsed(self) -> Duration {
        self.position_integration_elapsed
    }

    /// Blocking end-point single-point backend-call duration.
    pub const fn end_single_point_elapsed(self) -> Duration {
        self.end_single_point_elapsed
    }

    /// End-output validation and gradient-conversion duration.
    pub const fn end_output_processing_elapsed(self) -> Duration {
        self.end_output_processing_elapsed
    }

    /// Velocity-Verlet finish and deterministic force-ordering duration.
    pub const fn velocity_integration_elapsed(self) -> Duration {
        self.velocity_integration_elapsed
    }

    /// Final validated-force-batch construction and result-assembly duration.
    pub const fn completion_elapsed(self) -> Duration {
        self.completion_elapsed
    }

    /// Total worker-side computation duration before terminal message send.
    pub const fn total_elapsed(self) -> Duration {
        self.total_elapsed
    }
}

/// Complete successful computation for one logical velocity-Verlet step.
///
/// The value is produced only after both backend outputs have valid shape,
/// finite numeric data and explicit convergence, both gradient conversions
/// succeed, both integrator phases succeed, and the final end-position force
/// batch passes the controller-boundary validator. Partial scientific results
/// are never exposed as a successful computation.
#[derive(Clone, Debug, PartialEq)]
pub struct VerletStepComputation {
    token: CalculationToken,
    expected_structure_revision: u64,
    backend_descriptor: BackendDescriptor,
    initial_output: SinglePointOutput,
    end_output: SinglePointOutput,
    initial_forces: Vec<KeyedForce>,
    end_forces: Vec<KeyedForce>,
    validated_end_forces: ValidatedForceBatch,
    integrated_states: Vec<IntegratedAtomState>,
    end_single_point_request: SinglePointRequest,
    langevin_settings: Option<LangevinSettings>,
    timings: VerletStepTimings,
    diagnostics: Vec<String>,
}

impl VerletStepComputation {
    /// Exact controller calculation token represented by this complete step.
    pub const fn token(&self) -> CalculationToken {
        self.token
    }

    /// Scene structure revision captured by the parent when the step started.
    ///
    /// This is metadata for later staleness checks; the worker never compares
    /// it to a scene because it has no scene access.
    pub const fn expected_structure_revision(&self) -> u64 {
        self.expected_structure_revision
    }

    /// Probed backend/method provenance associated with this worker runtime.
    pub const fn backend_descriptor(&self) -> &BackendDescriptor {
        &self.backend_descriptor
    }

    /// Full validated initial-position single-point output.
    pub const fn initial_output(&self) -> &SinglePointOutput {
        &self.initial_output
    }

    /// Full validated end-position single-point output.
    pub const fn end_output(&self) -> &SinglePointOutput {
        &self.end_output
    }

    /// Keyed initial-position forces `F0` in eV/Å.
    pub fn initial_forces(&self) -> &[KeyedForce] {
        &self.initial_forces
    }

    /// Keyed end-position forces `F1` in eV/Å.
    pub fn end_forces(&self) -> &[KeyedForce] {
        &self.end_forces
    }

    /// Final end-position force batch in deterministic snapshot atom order.
    ///
    /// This is the validation proof suitable for the simulation controller's
    /// force-acceptance boundary.
    pub const fn validated_end_forces(&self) -> &ValidatedForceBatch {
        &self.validated_end_forces
    }

    /// Final positions and velocities in deterministic snapshot atom order.
    pub fn integrated_states(&self) -> &[IntegratedAtomState] {
        &self.integrated_states
    }

    /// Exact single-point request used at the integrated end positions.
    pub const fn end_single_point_request(&self) -> &SinglePointRequest {
        &self.end_single_point_request
    }

    /// Langevin thermostat settings when this step genuinely executed the
    /// `O(dt/2)-VV(dt)-O(dt/2)` splitting, or `None` for plain velocity Verlet.
    ///
    /// This is worker-side evidence that the validated token-bound noise batch
    /// was genuinely consumed by both exact Ornstein–Uhlenbeck half-steps. The
    /// parent integration layer uses it to decide that advancing its own random
    /// generator is warranted for an authoritatively committed step; the noise
    /// itself is never echoed back because the parent already owns it.
    pub const fn langevin_settings(&self) -> Option<LangevinSettings> {
        self.langevin_settings
    }

    /// Worker-side phase timing metadata.
    pub const fn timings(&self) -> VerletStepTimings {
        self.timings
    }

    /// Non-authoritative diagnostics aggregated from both backend outputs and
    /// the coordinator. These strings are informational and must not be parsed
    /// as scientific data.
    pub fn diagnostics(&self) -> &[String] {
        &self.diagnostics
    }
}

/// Failure of one asynchronous logical velocity-Verlet step.
#[derive(Clone, Debug)]
pub enum VerletStepError {
    /// The backend returned an execution/discovery error other than the
    /// specifically classified cancellation, non-convergence or malformed-output
    /// cases.
    Backend {
        /// Phase in which the backend call failed.
        phase: VerletPhase,
        /// Original backend error.
        source: BackendError,
    },
    /// Hartree/Bohr-to-eV/Å keyed gradient conversion failed.
    GradientConversion {
        /// Phase whose force batch was being prepared.
        phase: VerletPhase,
        /// Original conversion error.
        source: GradientConversionError,
    },
    /// The deterministic integrator rejected the batch or arithmetic overflowed.
    Integration {
        /// Integration phase that failed.
        phase: VerletPhase,
        /// Original integration error.
        source: IntegrationError,
    },
    /// The final controller-boundary force validation failed.
    ForceValidation {
        /// Phase in which final validation failed; normally completion.
        phase: VerletPhase,
        /// Original force-validation error.
        source: ForceValidationError,
    },
    /// Cooperative cancellation was observed. Cancellation is a control-flow
    /// outcome, not scientific evidence of a backend or integration failure.
    Cancelled {
        /// Phase at which cancellation was observed.
        phase: VerletPhase,
    },
    /// Backend output had malformed shape or non-finite data.
    InvalidOutput {
        /// Single-point phase whose output was invalid.
        phase: VerletPhase,
        /// Original backend output-validation error.
        source: BackendError,
    },
    /// A backend output or backend error explicitly reported non-convergence.
    NonConverged {
        /// Single-point phase that did not converge.
        phase: VerletPhase,
        /// Plain-language non-convergence detail.
        message: String,
    },
    /// A coordinator invariant or worker-thread invariant was violated. This
    /// indicates a programming error rather than chemistry data.
    ///
    /// This variant is also the exact channel for two thermostat-plan outcomes
    /// that the backend-independent failure taxonomy cannot otherwise
    /// represent: token-bound plan validation failures (integration-layer input
    /// inconsistencies — genuine noise and honestly assembled expectations
    /// cannot produce them) and exact Ornstein–Uhlenbeck kernel failures left
    /// after that validation (purely numerical edge outcomes such as a
    /// half-timestep interval underflowing to zero or velocity arithmetic
    /// overflowing for astronomically large inputs). Both are reported with
    /// their precise validation or kernel error text preserved; nothing is
    /// reclassified as chemistry data, backend evidence, or a force failure.
    Internal(String),
}

impl fmt::Display for VerletStepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::Backend { phase, source } => {
                let phase = phase.to_string();
                let source = source.to_string();
                tr_args(
                    "verlet-error-backend",
                    &crate::i18n_args!("phase" => phase, "source" => source),
                )
            }
            Self::GradientConversion { phase, source } => {
                let phase = phase.to_string();
                let source = source.to_string();
                tr_args(
                    "verlet-error-gradient-conversion",
                    &crate::i18n_args!("phase" => phase, "source" => source),
                )
            }
            Self::Integration { phase, source } => {
                let phase = phase.to_string();
                let source = source.to_string();
                tr_args(
                    "verlet-error-integration",
                    &crate::i18n_args!("phase" => phase, "source" => source),
                )
            }
            Self::ForceValidation { phase, source } => {
                let phase = phase.to_string();
                let source = source.to_string();
                tr_args(
                    "verlet-error-force-validation",
                    &crate::i18n_args!("phase" => phase, "source" => source),
                )
            }
            Self::Cancelled { phase } => {
                let phase = phase.to_string();
                tr_args(
                    "verlet-error-cancelled",
                    &crate::i18n_args!("phase" => phase),
                )
            }
            Self::InvalidOutput { phase, source } => {
                let phase = phase.to_string();
                let source = source.to_string();
                tr_args(
                    "verlet-error-invalid-output",
                    &crate::i18n_args!("phase" => phase, "source" => source),
                )
            }
            Self::NonConverged { phase, message } => {
                let phase = phase.to_string();
                tr_args(
                    "verlet-error-nonconverged",
                    &crate::i18n_args!("phase" => phase, "message" => message.as_str()),
                )
            }
            Self::Internal(message) => tr_args(
                "verlet-error-internal",
                &crate::i18n_args!("message" => message.as_str()),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for VerletStepError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Backend { source, .. } | Self::InvalidOutput { source, .. } => Some(source),
            Self::GradientConversion { source, .. } => Some(source),
            Self::Integration { source, .. } => Some(source),
            Self::ForceValidation { source, .. } => Some(source),
            Self::Cancelled { .. } | Self::NonConverged { .. } | Self::Internal(_) => None,
        }
    }
}

impl VerletStepError {
    /// Phase associated with the failure. Internal errors report completion
    /// because they are outside the scientific phase machine.
    pub const fn phase(&self) -> VerletPhase {
        match self {
            Self::Backend { phase, .. }
            | Self::GradientConversion { phase, .. }
            | Self::Integration { phase, .. }
            | Self::ForceValidation { phase, .. }
            | Self::Cancelled { phase }
            | Self::InvalidOutput { phase, .. }
            | Self::NonConverged { phase, .. } => *phase,
            Self::Internal(_) => VerletPhase::Completion,
        }
    }

    /// Whether this outcome is cooperative cancellation rather than a
    /// scientific/backend failure.
    pub const fn is_cancellation(&self) -> bool {
        matches!(self, Self::Cancelled { .. })
    }

    /// Whether this cancellation outcome was observed only after the worker had
    /// completed all scientific phases.
    ///
    /// Cancellation is coherent at the drain boundary: a cancellation requested
    /// after the worker finished computing but before its terminal message was
    /// observed is surfaced as [`Self::Cancelled`] at phase
    /// [`VerletPhase::Completion`], exactly as if the worker had observed the
    /// request at its own final checkpoint. Both paths mean the same thing —
    /// the computation completed but the attempt was abandoned before its
    /// success could be observed — so a post-completion cancellation is never
    /// evidence that the scientific phases themselves failed. This attribution
    /// is exposed so integration layers can distinguish a completed-then-
    /// cancelled attempt from a mid-flight cancellation without inspecting
    /// implementation details.
    pub const fn is_post_completion_cancellation(&self) -> bool {
        matches!(
            self,
            Self::Cancelled {
                phase: VerletPhase::Completion
            }
        )
    }
}

/// Immutable token-bound Langevin thermostat input for exactly one logical
/// velocity-Verlet step attempt.
///
/// A plan couples three pieces of parent-supplied input:
///
/// * `settings`: the immutable target temperature and friction coefficient the
///   exact Ornstein–Uhlenbeck kernel must use.
/// * `noise`: the pre-sampled keyed standard-normal batch, exactly one
///   six-component record per snapshot atom. The worker only borrows this
///   batch; it is never mutated, re-sampled, persisted, or committed here.
/// * `expected_thermostat_inputs`: the exact `(atom ID, velocity, mass)`
///   expectation the noise was sampled for. The worker re-derives the
///   pre-step thermostat inputs from the immutable snapshot and requires an
///   exact keyed match before any backend work, so noise prepared for one
///   kinematic state can never silently thermostatted a different one.
///
/// `token` must equal the snapshot's calculation token. Retrying a step with a
/// fresh nonce requires freshly sampled noise under the fresh token; attaching
/// a stale plan is rejected during validation. Construction deliberately does
/// not validate: validation is a worker-side duty shared with the parent
/// through [`validate_langevin_plan_for_snapshot`] so mismatches are reported
/// through one exact channel.
#[derive(Clone, Debug, PartialEq)]
pub struct LangevinStepPlan {
    token: CalculationToken,
    settings: LangevinSettings,
    noise: Vec<KeyedLangevinNoise>,
    expected_thermostat_inputs: Vec<ThermostatAtomInput>,
}

impl LangevinStepPlan {
    /// Assembles one immutable attempt-bound plan. All consistency requirements
    /// are checked by [`validate_langevin_plan_for_snapshot`], which the worker
    /// re-runs before any backend calculation.
    pub fn new(
        token: CalculationToken,
        settings: LangevinSettings,
        noise: Vec<KeyedLangevinNoise>,
        expected_thermostat_inputs: Vec<ThermostatAtomInput>,
    ) -> Self {
        Self {
            token,
            settings,
            noise,
            expected_thermostat_inputs,
        }
    }

    /// Exact controller calculation token this plan is bound to.
    pub const fn token(&self) -> CalculationToken {
        self.token
    }

    /// Immutable Langevin target temperature and friction.
    pub const fn settings(&self) -> LangevinSettings {
        self.settings
    }

    /// Pre-sampled keyed noise batch. Borrowed read-only by the worker.
    pub fn noise(&self) -> &[KeyedLangevinNoise] {
        &self.noise
    }

    /// Exact `(atom ID, velocity, mass)` expectation the noise was sampled for.
    pub fn expected_thermostat_inputs(&self) -> &[ThermostatAtomInput] {
        &self.expected_thermostat_inputs
    }
}

/// Validation failure of a token-bound [`LangevinStepPlan`] against the
/// immutable snapshot it was attached to.
///
/// Every variant is an integration-layer input inconsistency: genuine
/// pre-sampled noise and an honestly assembled expectation can never produce
/// them, so they are evidence of defective plan wiring rather than chemistry
/// data or numerical failure. Validation is exact in both directions — a
/// zero-atom input requires exactly zero noise and zero expectation records.
#[derive(Clone, Debug, PartialEq)]
pub enum LangevinPlanValidationError {
    /// The plan's calculation token differs from the snapshot token. The noise
    /// belongs to a different calculation attempt and must never be consumed.
    TokenMismatch {
        /// Token carried by the plan.
        plan_token: CalculationToken,
        /// Token carried by the snapshot.
        snapshot_token: CalculationToken,
    },
    /// Noise record count differs from the snapshot atom count.
    NoiseCountMismatch {
        /// Required record count, equal to the snapshot atom count.
        expected: usize,
        /// Supplied record count.
        actual: usize,
    },
    /// The noise batch contains the same stable atom ID twice.
    DuplicateNoiseAtomId {
        /// Duplicated atom ID.
        atom_id: AtomId,
    },
    /// Noise was supplied for an atom absent from the snapshot.
    UnexpectedNoiseAtomId {
        /// Unknown atom ID.
        atom_id: AtomId,
    },
    /// No noise record was supplied for a snapshot atom.
    MissingNoiseAtomId {
        /// Atom ID without noise.
        atom_id: AtomId,
    },
    /// A standard-normal noise component was NaN or infinite. Genuinely sampled
    /// noise is always finite, so this indicates corrupted input.
    NonFiniteNoiseComponent {
        /// Stable atom whose noise was invalid.
        atom_id: AtomId,
        /// Whether the invalid component was pre-step or post-step noise.
        phase: LangevinNoisePhase,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
        /// Rejected standard-normal component.
        value: f64,
    },
    /// Thermostat-input expectation record count differs from the snapshot
    /// atom count.
    ExpectationCountMismatch {
        /// Required record count, equal to the snapshot atom count.
        expected: usize,
        /// Supplied record count.
        actual: usize,
    },
    /// The expectation contains the same stable atom ID twice.
    DuplicateExpectationAtomId {
        /// Duplicated atom ID.
        atom_id: AtomId,
    },
    /// The expectation names an atom absent from the snapshot.
    UnexpectedExpectationAtomId {
        /// Unknown atom ID.
        atom_id: AtomId,
    },
    /// The expectation has no record for a snapshot atom.
    MissingExpectationAtomId {
        /// Atom ID without an expectation record.
        atom_id: AtomId,
    },
    /// The expectation record for one atom does not exactly match the
    /// snapshot-derived thermostat input. Velocities and masses must compare
    /// exactly: the noise was sampled for one precise kinematic state and must
    /// never be applied to a different one.
    ExpectationMismatch {
        /// Stable atom whose expectation mismatched.
        atom_id: AtomId,
        /// Expectation record carried by the plan.
        expected: ThermostatAtomInput,
        /// Snapshot-derived record the worker would actually use.
        actual: ThermostatAtomInput,
    },
}

impl fmt::Display for LangevinPlanValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::TokenMismatch {
                plan_token,
                snapshot_token,
            } => tr_args(
                "langevin-plan-validation-error-token-mismatch",
                &crate::i18n_args!(
                    "plan-token" => format!("{plan_token:?}"),
                    "snapshot-token" => format!("{snapshot_token:?}"),
                ),
            ),
            Self::NoiseCountMismatch { expected, actual } => tr_args(
                "langevin-plan-validation-error-noise-count-mismatch",
                &crate::i18n_args!(
                    "actual" => actual.to_string(),
                    "expected" => expected.to_string(),
                ),
            ),
            Self::DuplicateNoiseAtomId { atom_id } => tr_args(
                "langevin-plan-validation-error-duplicate-noise-atom-id",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
            Self::UnexpectedNoiseAtomId { atom_id } => tr_args(
                "langevin-plan-validation-error-unexpected-noise-atom-id",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
            Self::MissingNoiseAtomId { atom_id } => tr_args(
                "langevin-plan-validation-error-missing-noise-atom-id",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
            Self::NonFiniteNoiseComponent {
                atom_id,
                phase,
                component_index,
                value,
            } => tr_args(
                "langevin-plan-validation-error-non-finite-noise-component",
                &crate::i18n_args!(
                    "atom-id" => atom_id.to_string(),
                    "phase" => phase.to_string(),
                    "component-index" => component_index.to_string(),
                    "value" => value.to_string(),
                ),
            ),
            Self::ExpectationCountMismatch { expected, actual } => tr_args(
                "langevin-plan-validation-error-expectation-count-mismatch",
                &crate::i18n_args!(
                    "actual" => actual.to_string(),
                    "expected" => expected.to_string(),
                ),
            ),
            Self::DuplicateExpectationAtomId { atom_id } => tr_args(
                "langevin-plan-validation-error-duplicate-expectation-atom-id",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
            Self::UnexpectedExpectationAtomId { atom_id } => tr_args(
                "langevin-plan-validation-error-unexpected-expectation-atom-id",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
            Self::MissingExpectationAtomId { atom_id } => tr_args(
                "langevin-plan-validation-error-missing-expectation-atom-id",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
            Self::ExpectationMismatch {
                atom_id,
                expected,
                actual,
            } => tr_args(
                "langevin-plan-validation-error-expectation-mismatch",
                &crate::i18n_args!(
                    "atom-id" => atom_id.to_string(),
                    "expected" => format!("{expected:?}"),
                    "actual" => format!("{actual:?}"),
                ),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for LangevinPlanValidationError {}

/// Snapshot-derived pre-step thermostat inputs in deterministic snapshot atom
/// order.
///
/// These are exactly the records the worker feeds the pre-Verlet
/// Ornstein–Uhlenbeck kernel: stable atom ID, authoritative velocity and
/// authoritative isotope mass for every snapshot atom. Positions are absent
/// because the exact OU update is velocity-only. Parents assembling a
/// [`LangevinStepPlan`] may use this helper so the expectation vocabulary is
/// shared, but the binding is only meaningful when the expectation is captured
/// for the same kinematic state the noise was sampled under; the worker
/// re-derives and re-checks everything regardless.
pub fn thermostat_inputs_for_snapshot(snapshot: &CalculationSnapshot) -> Vec<ThermostatAtomInput> {
    snapshot
        .atoms()
        .iter()
        .map(|atom| {
            ThermostatAtomInput::from_raw_parts(atom.atom_id(), atom.velocity(), atom.mass_u())
        })
        .collect()
}

/// Validates one immutable Langevin plan against the snapshot it is attached
/// to, before any backend work.
///
/// The checks are exact and deterministic:
///
/// 1. the plan token must equal the snapshot token;
/// 2. the keyed noise batch must contain exactly one finite six-component
///    record per snapshot atom — no more, no fewer, no duplicates, no unknown
///    or missing atom IDs;
/// 3. the thermostat-input expectation must contain exactly one record per
///    snapshot atom whose velocity and mass compare exactly equal to the
///    snapshot-derived thermostat input.
///
/// Zero atoms require zero noise records and zero expectation records and
/// consume nothing. This function performs no randomness and no mutation; it
/// is shared verbatim by the worker and exposed so the parent integration
/// layer can pre-validate a plan with the exact same rules before starting
/// work. The worker remains the authoritative validator.
pub fn validate_langevin_plan_for_snapshot(
    plan: &LangevinStepPlan,
    snapshot: &CalculationSnapshot,
) -> Result<(), LangevinPlanValidationError> {
    let inputs = thermostat_inputs_for_snapshot(snapshot);
    validate_langevin_plan_against_inputs(plan, snapshot.token(), &inputs)
}

/// Shared exact validation core. Split from the snapshot entry point so the
/// zero-atom contract and ordering rules are testable without constructing a
/// snapshot, which production code can only build for non-empty scenes.
fn validate_langevin_plan_against_inputs(
    plan: &LangevinStepPlan,
    snapshot_token: CalculationToken,
    inputs: &[ThermostatAtomInput],
) -> Result<(), LangevinPlanValidationError> {
    if plan.token() != snapshot_token {
        return Err(LangevinPlanValidationError::TokenMismatch {
            plan_token: plan.token(),
            snapshot_token,
        });
    }
    validate_plan_noise(inputs, plan.noise())?;
    validate_plan_expectation(inputs, plan.expected_thermostat_inputs())?;
    Ok(())
}

/// Exact keyed noise-batch validation mirroring the kernel's own ordering:
/// count, duplicates, finiteness, unexpected IDs, then missing IDs. The worker
/// pre-validates so defective plans fail before any backend calculation; the
/// Ornstein–Uhlenbeck kernel remains the final authority in-phase.
fn validate_plan_noise(
    inputs: &[ThermostatAtomInput],
    noise: &[KeyedLangevinNoise],
) -> Result<(), LangevinPlanValidationError> {
    if noise.len() != inputs.len() {
        return Err(LangevinPlanValidationError::NoiseCountMismatch {
            expected: inputs.len(),
            actual: noise.len(),
        });
    }

    let mut seen_ids = BTreeSet::new();
    for keyed_noise in noise {
        if !seen_ids.insert(keyed_noise.atom_id()) {
            return Err(LangevinPlanValidationError::DuplicateNoiseAtomId {
                atom_id: keyed_noise.atom_id(),
            });
        }
    }

    for keyed_noise in noise {
        for phase in [LangevinNoisePhase::PreStep, LangevinNoisePhase::PostStep] {
            for (component_index, value) in keyed_noise
                .components_for_phase(phase)
                .iter()
                .copied()
                .enumerate()
            {
                if !value.is_finite() {
                    return Err(LangevinPlanValidationError::NonFiniteNoiseComponent {
                        atom_id: keyed_noise.atom_id(),
                        phase,
                        component_index,
                        value,
                    });
                }
            }
        }
    }

    let input_ids = inputs
        .iter()
        .map(|input| input.atom_id())
        .collect::<BTreeSet<_>>();
    for keyed_noise in noise {
        if !input_ids.contains(&keyed_noise.atom_id()) {
            return Err(LangevinPlanValidationError::UnexpectedNoiseAtomId {
                atom_id: keyed_noise.atom_id(),
            });
        }
    }

    let noise_ids = noise
        .iter()
        .map(|keyed_noise| keyed_noise.atom_id())
        .collect::<BTreeSet<_>>();
    for input in inputs {
        if !noise_ids.contains(&input.atom_id()) {
            return Err(LangevinPlanValidationError::MissingNoiseAtomId {
                atom_id: input.atom_id(),
            });
        }
    }

    Ok(())
}

/// Exact keyed expectation validation. Order of records is irrelevant because
/// both sides are keyed by stable atom ID, but multiplicity, membership and
/// per-atom velocity/mass equality are exact.
fn validate_plan_expectation(
    inputs: &[ThermostatAtomInput],
    expectation: &[ThermostatAtomInput],
) -> Result<(), LangevinPlanValidationError> {
    if expectation.len() != inputs.len() {
        return Err(LangevinPlanValidationError::ExpectationCountMismatch {
            expected: inputs.len(),
            actual: expectation.len(),
        });
    }

    let mut expectation_by_id = BTreeMap::new();
    for record in expectation {
        if expectation_by_id
            .insert(record.atom_id(), *record)
            .is_some()
        {
            return Err(LangevinPlanValidationError::DuplicateExpectationAtomId {
                atom_id: record.atom_id(),
            });
        }
    }

    let input_ids = inputs
        .iter()
        .map(|input| input.atom_id())
        .collect::<BTreeSet<_>>();
    for record in expectation {
        if !input_ids.contains(&record.atom_id()) {
            return Err(LangevinPlanValidationError::UnexpectedExpectationAtomId {
                atom_id: record.atom_id(),
            });
        }
    }

    for input in inputs {
        let Some(expected) = expectation_by_id.get(&input.atom_id()) else {
            return Err(LangevinPlanValidationError::MissingExpectationAtomId {
                atom_id: input.atom_id(),
            });
        };
        if expected != input {
            return Err(LangevinPlanValidationError::ExpectationMismatch {
                atom_id: input.atom_id(),
                expected: *expected,
                actual: *input,
            });
        }
    }

    Ok(())
}

/// Terminal worker message for one logical step.
///
/// The token and structure revision are duplicated outside the computation so
/// a parent can perform staleness/token checks without inspecting scientific
/// payloads. A cancelled step is reported as a failure-variant message carrying
/// [`VerletStepError::Cancelled`]; this is bookkeeping only, not a scientific
/// failure classification.
#[derive(Clone, Debug)]
pub enum VerletStepMessage {
    /// Every validation, conversion, integration and force-batch step succeeded.
    Succeeded {
        /// Exact controller calculation token.
        token: CalculationToken,
        /// Structure revision supplied when work started.
        expected_structure_revision: u64,
        /// Complete successful scientific computation.
        computation: Box<VerletStepComputation>,
    },
    /// The step did not produce usable scientific output.
    Failed {
        /// Exact controller calculation token.
        token: CalculationToken,
        /// Structure revision supplied when work started.
        expected_structure_revision: u64,
        /// Failure detail.
        error: VerletStepError,
    },
}

impl VerletStepMessage {
    /// Exact controller calculation token carried by this terminal message.
    pub const fn token(&self) -> CalculationToken {
        match self {
            Self::Succeeded { token, .. } | Self::Failed { token, .. } => *token,
        }
    }

    /// Structure revision supplied when the worker started.
    pub const fn expected_structure_revision(&self) -> u64 {
        match self {
            Self::Succeeded {
                expected_structure_revision,
                ..
            }
            | Self::Failed {
                expected_structure_revision,
                ..
            } => *expected_structure_revision,
        }
    }

    /// Whether this is a successful computation message.
    pub const fn is_success(&self) -> bool {
        matches!(self, Self::Succeeded { .. })
    }

    /// Successful computation, when present.
    pub fn computation(&self) -> Option<&VerletStepComputation> {
        match self {
            Self::Succeeded { computation, .. } => Some(computation.as_ref()),
            Self::Failed { .. } => None,
        }
    }

    /// Failure detail, when present.
    pub fn error(&self) -> Option<&VerletStepError> {
        match self {
            Self::Succeeded { .. } => None,
            Self::Failed { error, .. } => Some(error),
        }
    }
}

/// Error returned when a logical velocity-Verlet step cannot be started.
#[derive(Debug)]
pub enum StartVerletStepError {
    /// The runtime still owns an unfinished OS worker thread. Drain its
    /// terminal message or wait for physical completion before starting another
    /// logical step. A logically detached unresponsive worker is included:
    /// its terminal may already exist, but starting another backend worker
    /// while that OS thread/native call survives would overlap work invisibly.
    StepAlreadyActive {
        /// Token of the currently active worker.
        active_token: CalculationToken,
        /// Current phase of the active worker.
        active_phase: VerletPhase,
    },
    /// The operating system refused to create the worker thread.
    SpawnFailed {
        /// Operating-system thread-spawn error.
        source: io::Error,
    },
}

impl fmt::Display for StartVerletStepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::StepAlreadyActive {
                active_token,
                active_phase,
            } => {
                let active_token = format!("{active_token:?}");
                let active_phase = active_phase.to_string();
                tr_args(
                    "verlet-error-start-step-already-active",
                    &crate::i18n_args!(
                        "active-token" => active_token,
                        "active-phase" => active_phase,
                    ),
                )
            }
            Self::SpawnFailed { source } => {
                let source = source.to_string();
                tr_args(
                    "verlet-error-start-spawn-failed",
                    &crate::i18n_args!("source" => source),
                )
            }
        };
        f.write_str(&text)
    }
}

impl std::error::Error for StartVerletStepError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::SpawnFailed { source } => Some(source),
            Self::StepAlreadyActive { .. } => None,
        }
    }
}

/// Handle/state for the one worker currently owned by a runtime.
///
/// The cancellation flag is atomic and shared with the backend call. Dropping
/// the handle requests cancellation; if the thread has not already finished,
/// dropping the contained join handle detaches it rather than blocking or
/// panicking. Normal runtime message processing joins finished workers.
pub struct RunningVerletStep {
    token: CalculationToken,
    expected_structure_revision: u64,
    cancel: Arc<AtomicBool>,
    phase: Arc<AtomicU8>,
    join_handle: Option<JoinHandle<()>>,
    started_at: Instant,
    cancel_requested_at: Mutex<Option<Instant>>,
    /// Whether the runtime has already classified/emitted a terminal outcome
    /// for this worker. This is currently used for supervision-synthesized
    /// unresponsive-worker failures: physical thread exit must not retract or
    /// duplicate that terminal, and the join handle remains owned until the
    /// thread can be reaped without blocking.
    terminal_emitted: bool,
}

impl RunningVerletStep {
    fn spawn(
        backend: Arc<dyn QuantumBackend>,
        backend_descriptor: BackendDescriptor,
        snapshot: CalculationSnapshot,
        expected_structure_revision: u64,
        langevin_plan: Option<LangevinStepPlan>,
        sender: mpsc::Sender<VerletStepMessage>,
    ) -> io::Result<Self> {
        let token = snapshot.token();
        let cancel = Arc::new(AtomicBool::new(false));
        let phase = Arc::new(AtomicU8::new(
            VerletPhase::InitialSinglePoint.atomic_value(),
        ));
        let input = VerletWorkerInput {
            backend,
            backend_descriptor,
            snapshot,
            expected_structure_revision,
            langevin_plan,
            sender,
            cancel: Arc::clone(&cancel),
            phase: Arc::clone(&phase),
        };
        let thread_name = format!("verlet-step-{}-{}", token.step_sequence(), token.nonce());
        let started_at = Instant::now();
        let join_handle = thread::Builder::new()
            .name(thread_name)
            .spawn(move || run_verlet_worker(input))?;

        Ok(Self {
            token,
            expected_structure_revision,
            cancel,
            phase,
            join_handle: Some(join_handle),
            started_at,
            cancel_requested_at: Mutex::new(None),
            terminal_emitted: false,
        })
    }

    /// Exact controller calculation token being computed.
    pub const fn token(&self) -> CalculationToken {
        self.token
    }

    /// Structure revision supplied when the worker started.
    pub const fn expected_structure_revision(&self) -> u64 {
        self.expected_structure_revision
    }

    /// Most recently published worker phase.
    pub fn phase(&self) -> VerletPhase {
        VerletPhase::from_atomic_value(self.phase.load(Ordering::Relaxed))
    }

    /// Requests cooperative cancellation. This is idempotent.
    ///
    /// The first request instant is recorded for the runtime's documented
    /// cancellation response grace; later requests keep the original instant
    /// so the grace clock is never reset by repeated cancellation.
    pub fn request_cancellation(&self) {
        self.cancel.store(true, Ordering::SeqCst);
        let mut requested_at = lock_unpoisoned(&self.cancel_requested_at);
        if requested_at.is_none() {
            *requested_at = Some(Instant::now());
        }
    }

    /// Instant at which this worker was spawned. Used only for the runtime's
    /// documented unresponsive-worker ceiling.
    fn started_at(&self) -> Instant {
        self.started_at
    }

    /// Instant of the first cooperative cancellation request, if any.
    fn cancel_requested_at(&self) -> Option<Instant> {
        *lock_unpoisoned(&self.cancel_requested_at)
    }

    /// Whether cooperative cancellation has been requested.
    pub fn cancel_requested(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    /// Whether the OS thread has finished. A finished worker may still have an
    /// undrained terminal message in the runtime channel; physical completion
    /// therefore does not by itself end the cancellation-acceptance window.
    pub fn is_finished(&self) -> bool {
        self.join_handle
            .as_ref()
            .is_none_or(JoinHandle::is_finished)
    }

    /// Whether this worker still represents a calculation whose terminal has
    /// not been classified by the runtime. Physical completion alone does not
    /// end this interval: the terminal may already be queued in the channel,
    /// and cancellation accepted now must still suppress committable success
    /// when that terminal is observed.
    const fn logically_active(&self) -> bool {
        !self.terminal_emitted
    }

    fn join(mut self) -> thread::Result<()> {
        let Some(join_handle) = self.join_handle.take() else {
            return Ok(());
        };
        join_handle.join()
    }
}

impl Drop for RunningVerletStep {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
    }
}

impl fmt::Debug for RunningVerletStep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RunningVerletStep")
            .field("token", &self.token)
            .field(
                "expected_structure_revision",
                &self.expected_structure_revision,
            )
            .field("phase", &self.phase())
            .field("cancel_requested", &self.cancel_requested())
            .field("terminal_emitted", &self.terminal_emitted)
            .field("is_finished", &self.is_finished())
            .finish_non_exhaustive()
    }
}

/// Terminal attribution captured while a worker handle is still owned.
///
/// `RunningVerletStep`'s drop implementation always requests cancellation as a
/// defensive lifecycle action. The diagnostic attribution of an already
/// finished worker must therefore be snapshotted before the handle is joined
/// and dropped. Entries for workers reaped before their terminal channel
/// message is read are retained in FIFO order until that exact tokened message
/// is observed. The cancellation bit is mutable while retained: physical
/// completion and reaping do not close the cancellation-acceptance window, so
/// an exact-token cancellation can still land after reaping but before
/// terminal observation. Removing the entry is the classification linearization
/// point after which further cancellation is rejected.
#[derive(Clone, Copy, Debug)]
struct WorkerTerminalAttribution {
    token: CalculationToken,
    expected_structure_revision: u64,
    phase: VerletPhase,
    cancellation_requested: bool,
}

impl WorkerTerminalAttribution {
    fn capture(running: &RunningVerletStep) -> Self {
        Self {
            token: running.token(),
            expected_structure_revision: running.expected_structure_revision(),
            phase: running.phase(),
            cancellation_requested: running.cancel_requested(),
        }
    }
}

/// Latest-start pre-observation attribution left behind by physical reaping.
///
/// Older reaped terminals can coexist when a parent does not drain every
/// frame, but they are superseded rather than logically active. The latest
/// attribution is the one continuation of the logical activity interval when
/// no worker handle is currently owned.
fn latest_reaped_worker_attribution(
    workers: &VerletWorkerLifecycleState,
    latest_started_token: Option<CalculationToken>,
) -> Option<&WorkerTerminalAttribution> {
    let token = latest_started_token?;
    workers
        .reaped_worker_attributions
        .iter()
        .find(|attribution| attribution.token == token)
}

/// Worker ownership and pre-observation attribution protected as one unit.
///
/// Keeping the active handle and reaped attributions behind the same mutex
/// makes cancellation linearizable: a request either sees the still-owned
/// worker, sees its retained pre-observation attribution, or arrives after
/// classification has taken that attribution. There is no intermediate state
/// in which a finished-but-unobserved worker appears non-cancellable merely
/// because its OS thread handle was reaped.
#[derive(Default)]
struct VerletWorkerLifecycleState {
    worker: Option<RunningVerletStep>,
    reaped_worker_attributions: Vec<WorkerTerminalAttribution>,
}

/// Runtime-classified terminal queued for public observation.
///
/// At present these messages are synthesized by unresponsive-worker
/// supervision. They are already terminal failures when queued, must not cause
/// the still-running physical worker to be retired or joined, and are not
/// cancellation-rewritten at observation time.
struct PendingRuntimeTerminalMessage {
    message: VerletStepMessage,
}

/// Resource-compatible asynchronous velocity-Verlet coordinator.
///
/// The runtime owns one backend object and never starts a worker while another
/// owned OS worker thread remains physically unfinished. Completed workers are
/// joined when their terminal messages are observed or when a later start reaps
/// their already-finished threads. Messages therefore remain tokened and
/// revisioned: callers must still reject stale completions even if a later
/// worker has since started.
///
/// Last diagnostics/provenance describe the most recently observed terminal
/// message that is genuine fresh evidence: the message must belong to the most
/// recently started worker and its worker must never have received a
/// cancellation request. A cancellation-requested or superseded terminal
/// message is still joined and returned in channel order for token-exact
/// parent handling, but it is superseded lifecycle bookkeeping and does not
/// overwrite the latest genuine scientific diagnostics or provenance.
/// Runtime-synthesized unresponsive-worker internal failures are operational
/// runtime-health evidence rather than scientific evidence; because they carry
/// no worker-reported cancellation attribution, they are still recorded
/// honestly when the detached worker is the most recently started one.
///
/// Cancellation requested before a terminal message is classified/observed
/// makes the attempt cancelled at the drain boundary, even if the worker had
/// completed every scientific phase and its OS thread had already exited: the
/// surfaced message is rewritten to [`VerletStepError::Cancelled`] at phase
/// [`VerletPhase::Completion`] rather than exposing a committable success.
/// Reaping the finished handle is only physical bookkeeping and does not close
/// this window. Mid-flight failures are never rewritten; their genuine
/// classification is preserved for token-exact handling while their diagnostics
/// effect stays suppressed.
///
/// Workers that never finish are bounded by the documented unresponsive-worker
/// policy described at the module level: after
/// [`DEFAULT_WORKER_STALL_CEILING`] since spawn, or after
/// [`DEFAULT_CANCELLATION_RESPONSE_GRACE`] measured from the first cancellation
/// request, the unfinished worker is logically detached, exactly one honest
/// internal terminal failure is surfaced for its token, and any late message
/// from the detached thread is discarded by token. Unlike a dropped detached
/// `JoinHandle`, the worker remains owned as physical evidence: starts and
/// [`Self::worker_thread_busy`] fail closed until it actually exits and is
/// reaped. The policy is evaluated inside [`Self::poll_message`],
/// [`Self::drain_messages`] and [`Self::start_snapshot`]. Logical activity
/// accessors end at terminal classification/observation, while
/// [`Self::worker_thread_busy`] reports physical OS-thread occupancy.
///
/// Dropping the runtime requests cancellation for any owned worker. The
/// worker's join handle is then dropped, which detaches the thread; drop never
/// blocks waiting for a quantum chemistry subprocess or wedged native call.
#[derive(Resource)]
pub struct BackendVerletRuntime {
    backend: Arc<dyn QuantumBackend>,
    backend_descriptor: BackendDescriptor,
    sender: Mutex<mpsc::Sender<VerletStepMessage>>,
    receiver: Mutex<mpsc::Receiver<VerletStepMessage>>,
    worker_state: Mutex<VerletWorkerLifecycleState>,
    last_diagnostics: Vec<String>,
    last_error: Option<String>,
    last_provenance: Option<BackendDescriptor>,
    stall_ceiling: Duration,
    cancellation_grace: Duration,
    latest_started_token: Option<CalculationToken>,
    detached_worker_tokens: Vec<CalculationToken>,
    pending_runtime_terminal_messages: VecDeque<PendingRuntimeTerminalMessage>,
}

impl BackendVerletRuntime {
    /// Constructs a coordinator from an already probed backend descriptor.
    ///
    /// The descriptor is trusted as provenance supplied by the parent. Use
    /// [`Self::probed`] when construction should perform the blocking probe.
    pub fn new(backend: Arc<dyn QuantumBackend>, backend_descriptor: BackendDescriptor) -> Self {
        let (sender, receiver) = mpsc::channel();
        Self {
            backend,
            backend_descriptor,
            sender: Mutex::new(sender),
            receiver: Mutex::new(receiver),
            worker_state: Mutex::new(VerletWorkerLifecycleState::default()),
            last_diagnostics: Vec::new(),
            last_error: None,
            last_provenance: None,
            stall_ceiling: DEFAULT_WORKER_STALL_CEILING,
            cancellation_grace: DEFAULT_CANCELLATION_RESPONSE_GRACE,
            latest_started_token: None,
            detached_worker_tokens: Vec::new(),
            pending_runtime_terminal_messages: VecDeque::new(),
        }
    }

    /// Overrides the wall-clock unresponsive-worker ceiling.
    ///
    /// The ceiling is honored literally, including very small values; choosing
    /// a ceiling at or below the backend's per-call timeout can declare slow
    /// but legitimate calculations unresponsive, so embedders should keep it
    /// comfortably above twice the longest configured single-point timeout.
    /// The default [`DEFAULT_WORKER_STALL_CEILING`] already satisfies that for
    /// the stock adapters. This is a builder for exotic embedding/test harness
    /// control; it does not change the conservative default.
    #[must_use]
    pub fn with_worker_stall_ceiling(mut self, stall_ceiling: Duration) -> Self {
        self.stall_ceiling = stall_ceiling;
        self
    }

    /// Overrides the cancellation response grace honored literally, including
    /// very small values. See [`DEFAULT_CANCELLATION_RESPONSE_GRACE`] for the
    /// conservative default and its rationale.
    #[must_use]
    pub fn with_cancellation_response_grace(mut self, cancellation_grace: Duration) -> Self {
        self.cancellation_grace = cancellation_grace;
        self
    }

    /// Configured wall-clock unresponsive-worker ceiling.
    pub const fn worker_stall_ceiling(&self) -> Duration {
        self.stall_ceiling
    }

    /// Configured cancellation response grace.
    pub const fn cancellation_response_grace(&self) -> Duration {
        self.cancellation_grace
    }

    /// Probes the backend and constructs a coordinator with the reported
    /// provenance. This performs the backend's blocking probe synchronously.
    pub fn probed(backend: Arc<dyn QuantumBackend>) -> Result<Self, BackendError> {
        let backend_descriptor = backend.probe()?;
        Ok(Self::new(backend, backend_descriptor))
    }

    /// Fixed backend provenance supplied or probed at construction.
    pub const fn backend_descriptor(&self) -> &BackendDescriptor {
        &self.backend_descriptor
    }

    /// Shared handle to the exact already-probed backend object owned by this
    /// runtime. This is an object-identity-preserving clone for closely
    /// coordinated runtimes (for example standalone reanalysis); it is not a
    /// rediscovery, reprobe, backend switch, or availability claim.
    pub fn backend_handle(&self) -> Arc<dyn QuantumBackend> {
        Arc::clone(&self.backend)
    }

    /// Whether the owned OS worker thread is still running, including a worker
    /// whose logical terminal was synthesized by unresponsive-worker
    /// supervision. Callers coordinating another runtime can use this to avoid
    /// hidden overlapping backend work.
    pub fn worker_thread_busy(&self) -> bool {
        lock_unpoisoned(&self.worker_state)
            .worker
            .as_ref()
            .is_some_and(|running| !running.is_finished())
    }

    /// Starts one immutable snapshot as a complete logical velocity-Verlet step.
    ///
    /// `expected_structure_revision` must be the scene structure revision the
    /// parent associated with the snapshot. It is carried through unchanged for
    /// staleness checks and is never interpreted by the worker.
    ///
    /// An already-finished previous worker is reaped before checking the
    /// no-overlap invariant. An unfinished worker that has exceeded the
    /// documented unresponsive-worker ceiling or cancellation response grace is
    /// logically detached first and exactly one honest internal terminal
    /// failure is queued for observation, but its join handle remains physical
    /// evidence. Because portable Rust cannot terminate that thread, the start
    /// then fails closed with [`StartVerletStepError::StepAlreadyActive`] until
    /// the detached worker actually finishes and is reaped. This deliberately
    /// prefers a visible start conflict over invisible overlapping backend
    /// work.
    pub fn start_snapshot(
        &mut self,
        snapshot: CalculationSnapshot,
        expected_structure_revision: u64,
    ) -> Result<CalculationToken, StartVerletStepError> {
        self.start_snapshot_with_langevin_plan(snapshot, expected_structure_revision, None)
    }

    /// Starts one immutable snapshot as a complete logical step, optionally
    /// thermostatted by an immutable token-bound Langevin plan.
    ///
    /// With `None` this is exactly [`Self::start_snapshot`]: plain velocity
    /// Verlet. With `Some(plan)` the worker validates the plan against the
    /// snapshot before any backend calculation — exact token binding, exact
    /// keyed noise batch, exact thermostat-input expectation — and then
    /// executes the `O(dt/2)-VV(dt)-O(dt/2)` splitting. Validation failure is
    /// reported as the tokened terminal failure of the step itself, never
    /// synchronously, because the worker is the authoritative validator and
    /// because start-time bookkeeping must remain token-exact.
    ///
    /// The plan is moved into the worker and dropped with it. Nothing in the
    /// worker samples, advances, persists or commits randomness, and the noise
    /// batch is never mutated; the parent's decision to advance its own
    /// generator belongs to the authoritative commit path, which is outside
    /// this runtime. Cancellation, staleness and failure paths therefore cannot
    /// alter or consume noise beyond the immutable use the kernels make of it.
    ///
    /// The same one-active-worker invariant, reaping and unresponsive-worker
    /// policy as [`Self::start_snapshot`] applies.
    pub fn start_snapshot_with_langevin_plan(
        &mut self,
        snapshot: CalculationSnapshot,
        expected_structure_revision: u64,
        langevin_plan: Option<LangevinStepPlan>,
    ) -> Result<CalculationToken, StartVerletStepError> {
        self.reap_finished_worker();
        self.enforce_unresponsive_worker_policy();
        // The wedge recheck in enforcement is inherently racy at the physical
        // boundary: a worker can finish immediately after being declared
        // unresponsive. Reap once more so an actually finished worker never
        // causes a false positive no-overlap conflict.
        self.reap_finished_worker();

        let conflict = {
            let workers = lock_unpoisoned(&self.worker_state);
            workers
                .worker
                .as_ref()
                .map(|running| (running.token(), running.phase()))
        };
        if let Some((active_token, active_phase)) = conflict {
            // Any still-owned worker at this point is unfinished: finished
            // workers were reaped above. This deliberately includes a logically
            // detached unresponsive worker. Its terminal failure may already be
            // queued or observed, but starting another backend calculation while
            // the OS thread/native call remains alive would create invisible
            // overlapping backend work, so start fails closed.
            return Err(StartVerletStepError::StepAlreadyActive {
                active_token,
                active_phase,
            });
        }

        let sender = lock_unpoisoned(&self.sender).clone();
        let running = RunningVerletStep::spawn(
            Arc::clone(&self.backend),
            self.backend_descriptor.clone(),
            snapshot,
            expected_structure_revision,
            langevin_plan,
            sender,
        )
        .map_err(|source| StartVerletStepError::SpawnFailed { source })?;
        let token = running.token();
        lock_unpoisoned(&self.worker_state).worker = Some(running);
        self.latest_started_token = Some(token);
        Ok(token)
    }

    /// Requests cancellation of the logically active worker, regardless of token.
    ///
    /// Returns `false` when no cancellable worker exists. The acceptance window
    /// ends when the worker's terminal is classified/observed, not when its OS
    /// thread physically finishes: a finished worker can still have a queued,
    /// unobserved success that the user is entitled to abandon. Cancellation is
    /// cooperative and does not terminate the thread synchronously. The later
    /// terminal message remains tokened and observable, but is treated as
    /// superseded lifecycle bookkeeping rather than fresh diagnostics/provenance.
    pub fn cancel_active(&self) -> bool {
        let latest_started_token = self.latest_started_token;
        let mut workers = lock_unpoisoned(&self.worker_state);
        if let Some(running) = workers
            .worker
            .as_ref()
            .filter(|running| running.logically_active())
        {
            running.request_cancellation();
            return true;
        }

        // A terminal-emitted supervised worker is no longer cancellable: its
        // terminal classification is fixed even though its OS thread remains
        // physically tracked. Never fall through to older bookkeeping in that
        // case.
        if workers.worker.is_some() {
            return false;
        }

        // A finished worker can be reaped just before its queued terminal is
        // observed (notably when a later start reclaims the slot). Reaping is
        // physical bookkeeping, not terminal classification, so the latest
        // pre-observation attribution remains cancellable here.
        let Some(token) = latest_started_token else {
            return false;
        };
        workers
            .reaped_worker_attributions
            .iter_mut()
            .find(|attribution| attribution.token == token)
            .is_some_and(|attribution| {
                attribution.cancellation_requested = true;
                true
            })
    }

    /// Requests cancellation only when a logically unclassified worker has
    /// exactly `token`. The same observation-boundary semantics as
    /// [`Self::cancel_active`] apply. An exact-token request may also update
    /// retained pre-observation attribution for a finished worker that has
    /// already been reaped; it never affects a token whose terminal has
    /// already been classified or observed.
    pub fn cancel_active_token(&self, token: CalculationToken) -> bool {
        let mut workers = lock_unpoisoned(&self.worker_state);
        if let Some(running) = workers
            .worker
            .as_ref()
            .filter(|running| running.logically_active() && running.token() == token)
        {
            running.request_cancellation();
            return true;
        }

        workers
            .reaped_worker_attributions
            .iter_mut()
            .find(|attribution| attribution.token == token)
            .is_some_and(|attribution| {
                attribution.cancellation_requested = true;
                true
            })
    }

    /// Token of the logically active worker, if any. Physical completion and
    /// reaping alone do not end logical activity while its terminal remains
    /// unobserved.
    pub fn active_token(&self) -> Option<CalculationToken> {
        let workers = lock_unpoisoned(&self.worker_state);
        if let Some(running) = workers
            .worker
            .as_ref()
            .filter(|running| running.logically_active())
        {
            return Some(running.token());
        }
        if workers.worker.is_some() {
            return None;
        }
        latest_reaped_worker_attribution(&workers, self.latest_started_token)
            .map(|attribution| attribution.token)
    }

    /// Structure revision of the logically active worker, if any.
    pub fn active_expected_structure_revision(&self) -> Option<u64> {
        let workers = lock_unpoisoned(&self.worker_state);
        if let Some(running) = workers
            .worker
            .as_ref()
            .filter(|running| running.logically_active())
        {
            return Some(running.expected_structure_revision());
        }
        if workers.worker.is_some() {
            return None;
        }
        latest_reaped_worker_attribution(&workers, self.latest_started_token)
            .map(|attribution| attribution.expected_structure_revision)
    }

    /// Latest phase of the logically active worker, if any.
    pub fn active_phase(&self) -> Option<VerletPhase> {
        let workers = lock_unpoisoned(&self.worker_state);
        if let Some(running) = workers
            .worker
            .as_ref()
            .filter(|running| running.logically_active())
        {
            return Some(running.phase());
        }
        if workers.worker.is_some() {
            return None;
        }
        latest_reaped_worker_attribution(&workers, self.latest_started_token)
            .map(|attribution| attribution.phase)
    }

    /// Whether a logically active worker exists. This is deliberately distinct
    /// from [`Self::worker_thread_busy`]: the former ends at terminal
    /// classification/observation, while the latter ends only at physical
    /// OS-thread exit.
    pub fn has_active_step(&self) -> bool {
        self.active_token().is_some()
    }

    /// Polls at most one terminal worker message.
    ///
    /// Receiving a message joins the matching worker. Terminal messages update
    /// last diagnostics/provenance only when they are genuine fresh evidence:
    /// they must belong to the most recently started worker and their worker
    /// must never have received a cancellation request. Messages belonging to
    /// older tokens remain in normal channel order and are returned to the
    /// caller rather than silently discarded, but they are superseded evidence
    /// and never update diagnostics, error or provenance.
    ///
    /// A success whose worker was cancellation-requested before observation is
    /// never surfaced as committable: it is rewritten to a cancellation failure
    /// at phase [`VerletPhase::Completion`], exactly matching the worker's own
    /// final cancellation checkpoint.
    ///
    /// The documented unresponsive-worker policy is evaluated here on every
    /// poll after the channel drain attempt. Channel-first ordering means a
    /// worker whose genuine terminal send has already completed is retired
    /// through the normal path rather than ever being misclassified as wedged.
    /// A late channel message from a detached unresponsive worker is consumed
    /// and discarded by token — never surfaced, never reflected in diagnostics —
    /// because exactly one honest terminal failure was already synthesized for
    /// that token.
    pub fn poll_message(&mut self) -> Option<VerletStepMessage> {
        self.reap_finished_worker();
        loop {
            let message = {
                let receiver = lock_unpoisoned(&self.receiver);
                receiver.try_recv().ok()
            };
            let Some(message) = message else {
                break;
            };
            if self.detached_worker_tokens.contains(&message.token()) {
                // Late output from a detached unresponsive worker. Its token
                // already produced exactly one honest terminal failure, so this
                // duplicate is ignored by token: consumed from the channel but
                // never surfaced and never reflected in diagnostics.
                continue;
            }
            return Some(self.observe_terminal_message(message));
        }

        self.enforce_unresponsive_worker_policy();
        let pending = self.pending_runtime_terminal_messages.pop_front()?;
        Some(self.observe_runtime_terminal_message(pending.message))
    }

    /// Drains all currently available terminal worker messages in channel order.
    pub fn drain_messages(&mut self) -> Vec<VerletStepMessage> {
        let mut messages = Vec::new();
        while let Some(message) = self.poll_message() {
            messages.push(message);
        }
        messages
    }

    /// Diagnostics from the most recently observed terminal message whose
    /// worker had no cancellation request. Missing end-point bond-order evidence
    /// is represented here honestly rather than as refreshed connectivity.
    pub fn last_diagnostics(&self) -> &[String] {
        &self.last_diagnostics
    }

    /// Most recent terminal failure string from a worker without a cancellation
    /// request, or `None` after a success or neutral cancellation outcome.
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// Backend provenance for the most recently observed terminal message whose
    /// worker had no cancellation request.
    pub fn last_provenance(&self) -> Option<&BackendDescriptor> {
        self.last_provenance.as_ref()
    }

    fn take_worker_if(
        &self,
        predicate: impl FnOnce(&RunningVerletStep) -> bool,
    ) -> Option<(RunningVerletStep, WorkerTerminalAttribution)> {
        let mut workers = lock_unpoisoned(&self.worker_state);
        if !workers.worker.as_ref().is_some_and(predicate) {
            return None;
        }
        // Capture attribution before the handle is reaped and while the
        // lifecycle mutex is still held. This is also before join/drop can
        // mutate the defensive cancellation flag. Holding one lifecycle mutex
        // makes this capture/take the classification linearization point with
        // respect to public cancellation requests.
        let attribution = WorkerTerminalAttribution::capture(
            workers
                .worker
                .as_ref()
                .expect("the worker predicate was just checked"),
        );
        let running = workers
            .worker
            .take()
            .expect("the worker predicate was just checked");
        Some((running, attribution))
    }

    /// Reaps the owned worker when its OS thread has finished.
    ///
    /// For a normal worker this is purely physical bookkeeping: its terminal
    /// may still be queued and unobserved, so attribution is retained under the
    /// same lifecycle lock before the handle is removed. For a worker whose
    /// unresponsive-worker terminal has already been synthesized, joining only
    /// prunes physical state. No second terminal is emitted even if the
    /// detached/threaded computation panicked or exited without sending.
    fn reap_finished_worker(&mut self) {
        let reaped = {
            let mut workers = lock_unpoisoned(&self.worker_state);
            if !workers
                .worker
                .as_ref()
                .is_some_and(RunningVerletStep::is_finished)
            {
                None
            } else {
                let worker = workers
                    .worker
                    .as_ref()
                    .expect("worker finish state was just checked");
                let terminal_emitted = worker.terminal_emitted;
                let attribution =
                    (!terminal_emitted).then(|| WorkerTerminalAttribution::capture(worker));
                let running = workers
                    .worker
                    .take()
                    .expect("worker finish state was just checked");
                if let Some(attribution) = attribution {
                    workers.reaped_worker_attributions.push(attribution);
                }
                Some((running, terminal_emitted))
            }
        };
        let Some((running, terminal_emitted)) = reaped else {
            return;
        };

        if terminal_emitted {
            // The exact-once terminal for this token was already synthesized by
            // supervision. Joining here only reclaims a finished OS thread. A
            // panic or missing/late physical message is not another terminal.
            let _ = running.join();
        } else {
            self.join_reaped_worker(running, false);
        }
    }

    fn retire_active_worker_matching(
        &mut self,
        token: CalculationToken,
    ) -> Option<WorkerTerminalAttribution> {
        let (running, attribution) = self.take_worker_if(|running| running.token() == token)?;
        // Observation of this token's terminal is the reason the worker is
        // being retired. Even in the impossible/defensive case that the thread
        // panicked after publication, emitting another internal terminal would
        // violate exact-once semantics.
        self.join_reaped_worker(running, true);
        Some(attribution)
    }

    fn take_reaped_worker_attribution(
        &mut self,
        token: CalculationToken,
    ) -> Option<WorkerTerminalAttribution> {
        let mut workers = lock_unpoisoned(&self.worker_state);
        let index = workers
            .reaped_worker_attributions
            .iter()
            .position(|attribution| attribution.token == token)?;
        Some(workers.reaped_worker_attributions.remove(index))
    }

    fn join_reaped_worker(&mut self, running: RunningVerletStep, terminal_already_known: bool) {
        let token = running.token();
        let expected_structure_revision = running.expected_structure_revision();
        if running.join().is_err() && !terminal_already_known {
            // A panic before the terminal send would otherwise leave no message
            // and make a later start appear clean. Surface it as an internal
            // failure through the same channel; this is not scientific data.
            let error = VerletStepError::Internal(format!(
                "worker thread for token {token:?} panicked or terminated without a result"
            ));
            let message = VerletStepMessage::Failed {
                token,
                expected_structure_revision,
                error,
            };
            let _ = lock_unpoisoned(&self.sender).send(message);
        }
    }

    /// Applies the runtime's terminal-observation policy and returns the
    /// message exactly as it must be surfaced to the caller.
    ///
    /// Two conservative coherence rules are pinned here:
    ///
    /// * Cancellation coherence at the drain boundary: if the worker was
    ///   cancellation-requested before this observation, a reported success is
    ///   rewritten to [`VerletStepError::Cancelled`] at phase
    ///   [`VerletPhase::Completion`]. The completed computation is discarded
    ///   rather than surfaced as committable, matching the worker's own final
    ///   checkpoint semantics. Genuine mid-flight failures are never rewritten.
    /// * Freshness pinning: last diagnostics/error/provenance are updated only
    ///   when the terminal is genuine fresh evidence — it belongs to the most
    ///   recently started worker and carries no cancellation request. Stale or
    ///   cancellation-attributed terminals keep their token-exact payload but
    ///   never overwrite the latest genuine scientific evidence.
    fn observe_terminal_message(&mut self, message: VerletStepMessage) -> VerletStepMessage {
        let token = message.token();
        let attribution = self
            .retire_active_worker_matching(token)
            .or_else(|| self.take_reaped_worker_attribution(token));
        let cancellation_requested =
            attribution.is_some_and(|attribution| attribution.cancellation_requested);

        // Cancellation of a runtime worker means the parent has superseded or
        // otherwise abandoned that attempt. A success reported for such a
        // worker must never be surfaced as committable: the attempt was
        // abandoned before observation regardless of whether the computation
        // itself finished. This is the drain-boundary half of the same
        // semantics the worker applies at its final checkpoint.
        let message = match message {
            VerletStepMessage::Succeeded {
                token,
                expected_structure_revision,
                computation: _,
            } if cancellation_requested => VerletStepMessage::Failed {
                token,
                expected_structure_revision,
                error: VerletStepError::Cancelled {
                    phase: VerletPhase::Completion,
                },
            },
            other => other,
        };

        self.finish_terminal_observation(message, cancellation_requested)
    }

    /// Observes a terminal that runtime supervision has already classified.
    ///
    /// Unlike a genuine worker channel terminal, this message does not own or
    /// retire the physical worker: unresponsive-worker supervision deliberately
    /// keeps that join handle until the OS thread exits. The terminal is also
    /// already a failure, so no cancellation rewrite is applicable. Freshness
    /// pinning still applies normally because a newer start may have become
    /// possible after the physical worker was reaped but before this queued
    /// supervision terminal was observed.
    fn observe_runtime_terminal_message(
        &mut self,
        message: VerletStepMessage,
    ) -> VerletStepMessage {
        self.finish_terminal_observation(message, false)
    }

    /// Applies freshness-pinned diagnostics/provenance accounting to one
    /// already classified terminal message and returns it exactly as it must
    /// be surfaced.
    fn finish_terminal_observation(
        &mut self,
        message: VerletStepMessage,
        cancellation_requested: bool,
    ) -> VerletStepMessage {
        let token = message.token();
        // A cancellation-requested terminal payload is superseded lifecycle
        // bookkeeping, not fresh scientific evidence, and must not erase or
        // reattribute diagnostics/provenance from a genuine uncancelled result.
        // This applies even when the worker was reaped before its channel
        // message was read: the attribution was captured before the handle was
        // joined and dropped and remains mutable until this observation. Equally,
        // a terminal from anything other than the most recently started worker
        // is stale-by-start-order evidence — it was necessarily produced by work
        // the parent has since superseded with a newer start — so it is returned
        // in channel order for token-exact handling but never presented as fresh.
        let superseded_by_newer_work = self
            .latest_started_token
            .is_some_and(|latest_token| latest_token != token);
        if cancellation_requested || superseded_by_newer_work {
            return message;
        }

        self.last_provenance = Some(self.backend_descriptor.clone());
        match &message {
            VerletStepMessage::Succeeded { computation, .. } => {
                self.last_error = None;
                self.last_diagnostics = computation.diagnostics().to_vec();
            }
            VerletStepMessage::Failed { error, .. } => {
                if error.is_cancellation() {
                    // A cancellation report without a runtime-recorded
                    // cancellation request is still a lifecycle outcome rather
                    // than a backend or scientific failure. Preserve the
                    // historical neutral diagnostic for that inconsistent edge;
                    // cancellation-requested workers were already suppressed above.
                    self.last_error = None;
                    self.last_diagnostics = vec![
                        "calculation was cooperatively cancelled before completion; no scientific output was produced".to_owned(),
                    ];
                } else {
                    let error_message = error.to_string();
                    self.last_error = Some(error_message.clone());
                    self.last_diagnostics = vec![error_message];
                }
            }
        }
        message
    }

    /// Evaluates the documented unresponsive-worker policy for the owned
    /// worker.
    ///
    /// When the wall-clock stall ceiling since spawn, or the cancellation
    /// response grace since the first cancellation request, has expired for a
    /// still-unfinished worker, the worker is declared unresponsive. Rust
    /// threads cannot be terminated portably. The worker is therefore logically
    /// detached from result attribution and exactly one honest
    /// [`VerletStepError::Internal`] terminal failure is queued for the token,
    /// but its join handle remains owned as physical liveness evidence. Starts
    /// fail closed and [`Self::worker_thread_busy`] remains true until that OS
    /// thread actually finishes and is reaped. Any message the detached thread
    /// may eventually send is later discarded by token in
    /// [`Self::poll_message`], so one token can never produce two surfaced
    /// terminal outcomes.
    ///
    /// The detached worker's cancellation attribution is deliberately not
    /// retained in the reaped-attribution list: the synthesized failure is
    /// operational runtime-health evidence, not a worker-reported outcome, so
    /// the cancellation-attributed suppression rule must not silence it.
    fn enforce_unresponsive_worker_policy(&mut self) {
        let stall_ceiling = self.stall_ceiling;
        let cancellation_grace = self.cancellation_grace;
        let detached = {
            let mut workers = lock_unpoisoned(&self.worker_state);
            let Some(running) = workers.worker.as_mut() else {
                return;
            };
            if running.terminal_emitted || running.is_finished() {
                return;
            }
            let trigger = if running
                .cancel_requested_at()
                .is_some_and(|requested_at| requested_at.elapsed() >= cancellation_grace)
            {
                UnresponsiveWorkerTrigger::CancellationUnresponsive
            } else if running.started_at().elapsed() >= stall_ceiling {
                UnresponsiveWorkerTrigger::StallCeilingExceeded
            } else {
                return;
            };

            // Cancellation remains cooperative even though the grace/ceiling
            // expired. Recording it here is still useful to backends that are
            // merely slow rather than permanently wedged, while terminal
            // emission is fixed exactly once by the flag below.
            running.request_cancellation();
            running.terminal_emitted = true;
            (
                running.token(),
                running.expected_structure_revision(),
                running.phase(),
                running.started_at().elapsed(),
                trigger,
            )
        };
        let (token, expected_structure_revision, last_phase, elapsed, trigger) = detached;
        let trigger_detail = match trigger {
            UnresponsiveWorkerTrigger::CancellationUnresponsive => format!(
                "cancellation was requested but the worker did not finish within the documented cancellation response grace of {cancellation_grace:?}"
            ),
            UnresponsiveWorkerTrigger::StallCeilingExceeded => format!(
                "the documented wall-clock stall ceiling of {stall_ceiling:?} elapsed without the worker finishing; subprocess-backed adapters already enforce their own per-call timeouts, so a healthy worker cannot legitimately reach this ceiling under default adapter configuration"
            ),
        };
        let error = VerletStepError::Internal(format!(
            "worker thread for token {token:?} became unresponsive: {trigger_detail}. Last published phase: {last_phase}; elapsed since start: {elapsed:?}. Rust threads cannot be terminated portably, so the worker was logically detached from result attribution while its OS thread remains physically tracked; exactly one terminal failure is synthesized for this token, any late output from the detached thread is discarded by token, and further starts are refused until the physical worker exits. This is an internal runtime failure, not scientific evidence"
        ));

        self.detached_worker_tokens.push(token);
        self.pending_runtime_terminal_messages
            .push_back(PendingRuntimeTerminalMessage {
                message: VerletStepMessage::Failed {
                    token,
                    expected_structure_revision,
                    error,
                },
            });
    }
}

/// Which documented unresponsive-worker trigger expired for a wedged worker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UnresponsiveWorkerTrigger {
    /// The wall-clock ceiling measured from worker spawn elapsed.
    StallCeilingExceeded,
    /// The worker did not finish within the cancellation response grace
    /// measured from the first cancellation request.
    CancellationUnresponsive,
}

impl Drop for BackendVerletRuntime {
    fn drop(&mut self) {
        if let Some(running) = lock_unpoisoned(&self.worker_state).worker.as_ref() {
            running.request_cancellation();
        }
        // The owned worker handle is dropped with the runtime after this
        // nonblocking cancellation request. JoinHandle drop detaches rather
        // than waiting for a quantum chemistry subprocess or wedged native
        // call; even a logically detached unresponsive worker therefore never
        // makes runtime drop block.
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct VerletWorkerInput {
    backend: Arc<dyn QuantumBackend>,
    backend_descriptor: BackendDescriptor,
    snapshot: CalculationSnapshot,
    expected_structure_revision: u64,
    langevin_plan: Option<LangevinStepPlan>,
    sender: mpsc::Sender<VerletStepMessage>,
    cancel: Arc<AtomicBool>,
    phase: Arc<AtomicU8>,
}

fn run_verlet_worker(input: VerletWorkerInput) {
    run_verlet_worker_with_send_hook(input, || {});
}

fn run_verlet_worker_with_send_hook(input: VerletWorkerInput, before_terminal_send: impl FnOnce()) {
    let token = input.snapshot.token();
    let expected_structure_revision = input.expected_structure_revision;
    let result = compute_verlet_step(
        input.backend.as_ref(),
        &input.backend_descriptor,
        &input.snapshot,
        expected_structure_revision,
        input.langevin_plan.as_ref(),
        input.cancel.as_ref(),
        input.phase.as_ref(),
    );

    // This is the final cancellation checkpoint. A success already computed is
    // converted into a cancellation outcome rather than being reported as a
    // committable success. The hook is a private deterministic test seam and
    // is a no-op in production.
    before_terminal_send();
    let result = match result {
        Ok(_) if input.cancel.load(Ordering::Relaxed) => {
            let phase = VerletPhase::from_atomic_value(input.phase.load(Ordering::Relaxed));
            Err(VerletStepError::Cancelled { phase })
        }
        result => result,
    };

    let message = match result {
        Ok(computation) => VerletStepMessage::Succeeded {
            token,
            expected_structure_revision,
            computation: Box::new(computation),
        },
        Err(error) => VerletStepMessage::Failed {
            token,
            expected_structure_revision,
            error,
        },
    };
    // If the receiver is gone the runtime itself is being dropped. There is no
    // secondary effect or controller bookkeeping to roll back here.
    let _ = input.sender.send(message);
}

fn compute_verlet_step(
    backend: &dyn QuantumBackend,
    backend_descriptor: &BackendDescriptor,
    snapshot: &CalculationSnapshot,
    expected_structure_revision: u64,
    langevin_plan: Option<&LangevinStepPlan>,
    cancel: &AtomicBool,
    phase: &AtomicU8,
) -> Result<VerletStepComputation, VerletStepError> {
    compute_verlet_step_with_position_hook(
        backend,
        backend_descriptor,
        snapshot,
        expected_structure_revision,
        langevin_plan,
        cancel,
        phase,
        || {},
    )
}

/// Position-phase outcome of either splitting. The end positions at which the
/// end-point single point must be evaluated are exposed uniformly. The
/// Langevin variant additionally retains the pre-Verlet Ornstein–Uhlenbeck
/// atom states the velocity finish must start from, and carries the borrowed
/// plan forward so the post-step half of the splitting uses exactly the same
/// immutable settings and noise without any unreachable re-lookup.
enum PositionPhaseIntegration<'a> {
    Plain(Vec<IntegratedPosition>),
    Langevin(Box<LangevinPositionStep>, &'a LangevinStepPlan),
}

impl PositionPhaseIntegration<'_> {
    fn end_positions(&self) -> &[IntegratedPosition] {
        match self {
            Self::Plain(end_positions) => end_positions.as_slice(),
            Self::Langevin(position_step, _) => position_step.end_positions(),
        }
    }
}

/// Maps one Langevin-splitting kernel failure onto the closed terminal error
/// taxonomy. A velocity-Verlet failure inside the splitting is exactly the
/// existing integration failure it wraps, so it is extracted unchanged. An
/// Ornstein–Uhlenbeck failure after worker-side plan validation is either a
/// numerical edge the taxonomy has no thermostat variant for, or evidence
/// that kernel validation and worker pre-validation drifted; either way the
/// exact kernel error text is preserved verbatim.
fn classify_langevin_error(error: LangevinIntegrationError, phase: VerletPhase) -> VerletStepError {
    match error {
        LangevinIntegrationError::VelocityVerlet(source) => {
            VerletStepError::Integration { phase, source }
        }
        LangevinIntegrationError::OrnsteinUhlenbeck(source) => VerletStepError::Internal(format!(
            "exact Ornstein-Uhlenbeck thermostat update failed during {phase} after token-bound plan validation passed: {source}"
        )),
    }
}

/// Maps a pre-backend-work plan validation failure onto the closed terminal
/// error taxonomy. Every validation variant is an integration-layer input
/// inconsistency rather than chemistry data, and the noise batch is left
/// untouched either way.
fn classify_plan_validation_error(error: LangevinPlanValidationError) -> VerletStepError {
    VerletStepError::Internal(format!(
        "token-bound Langevin plan validation failed before any backend work was performed; no noise was consumed and no randomness exists in the worker to advance: {error}"
    ))
}

#[allow(clippy::too_many_arguments)]
fn compute_verlet_step_with_position_hook(
    backend: &dyn QuantumBackend,
    backend_descriptor: &BackendDescriptor,
    snapshot: &CalculationSnapshot,
    expected_structure_revision: u64,
    langevin_plan: Option<&LangevinStepPlan>,
    cancel: &AtomicBool,
    phase: &AtomicU8,
    after_positions_ready: impl FnOnce(),
) -> Result<VerletStepComputation, VerletStepError> {
    let total_started = Instant::now();
    let atom_count = snapshot.atoms().len();
    let timestep_fs = snapshot.step().timestep().as_femtoseconds();
    let integrator_atoms = integrator_inputs(snapshot);

    set_phase(phase, VerletPhase::InitialSinglePoint);
    check_cancellation(cancel, VerletPhase::InitialSinglePoint)?;

    // Token-bound plan validation is cheap pure computation and must complete
    // before the first backend call: a mismatched or defective plan fails the
    // step fast instead of wasting two single-point calculations. Validation
    // only reads the plan; the noise batch is never mutated here or later.
    if let Some(plan) = langevin_plan {
        validate_langevin_plan_for_snapshot(plan, snapshot)
            .map_err(classify_plan_validation_error)?;
    }

    let initial_request = snapshot.initial_single_point_request();
    let initial_single_point_started = Instant::now();
    let initial_output = backend
        .calculate_single_point(&initial_request, cancel)
        .map_err(|error| classify_backend_error(error, VerletPhase::InitialSinglePoint))?;
    let initial_single_point_elapsed = initial_single_point_started.elapsed();

    let initial_output_processing_started = Instant::now();
    validate_single_point_output(&initial_output, atom_count, VerletPhase::InitialSinglePoint)?;
    set_phase(phase, VerletPhase::PositionIntegration);
    let initial_forces = convert_output_forces(snapshot, &initial_output).map_err(|source| {
        VerletStepError::GradientConversion {
            phase: VerletPhase::PositionIntegration,
            source,
        }
    })?;
    let initial_output_processing_elapsed = initial_output_processing_started.elapsed();

    check_cancellation(cancel, VerletPhase::PositionIntegration)?;
    let position_integration_started = Instant::now();
    let position_phase = match langevin_plan {
        None => PositionPhaseIntegration::Plain(
            velocity_verlet_positions(&integrator_atoms, timestep_fs, &initial_forces).map_err(
                |source| VerletStepError::Integration {
                    phase: VerletPhase::PositionIntegration,
                    source,
                },
            )?,
        ),
        Some(plan) => PositionPhaseIntegration::Langevin(
            Box::new(
                langevin_positions(
                    &integrator_atoms,
                    timestep_fs,
                    plan.settings(),
                    plan.noise(),
                    &initial_forces,
                )
                .map_err(|error| {
                    classify_langevin_error(error, VerletPhase::PositionIntegration)
                })?,
            ),
            plan,
        ),
    };
    // The end-point single point is evaluated exactly at the velocity-Verlet
    // end positions in both splittings. The pre-step Ornstein–Uhlenbeck update
    // is velocity-only, so it changes which positions the end positions are
    // but never the rule that forces are evaluated at them.
    let end_single_point_request =
        end_single_point_request(snapshot, position_phase.end_positions())?;
    let position_integration_elapsed = position_integration_started.elapsed();

    // Private deterministic test seam; production passes a no-op. This point is
    // after the exact F1 request exists and before the pre-F1 cancellation
    // checkpoint.
    after_positions_ready();

    set_phase(phase, VerletPhase::EndSinglePoint);
    check_cancellation(cancel, VerletPhase::EndSinglePoint)?;
    let end_single_point_started = Instant::now();
    let end_output = backend
        .calculate_single_point(&end_single_point_request, cancel)
        .map_err(|error| classify_backend_error(error, VerletPhase::EndSinglePoint))?;
    let end_single_point_elapsed = end_single_point_started.elapsed();

    let end_output_processing_started = Instant::now();
    validate_single_point_output(&end_output, atom_count, VerletPhase::EndSinglePoint)?;
    set_phase(phase, VerletPhase::VelocityIntegration);
    let end_forces = convert_output_forces(snapshot, &end_output).map_err(|source| {
        VerletStepError::GradientConversion {
            phase: VerletPhase::VelocityIntegration,
            source,
        }
    })?;
    let end_output_processing_elapsed = end_output_processing_started.elapsed();

    check_cancellation(cancel, VerletPhase::VelocityIntegration)?;
    let velocity_integration_started = Instant::now();
    let integrated_states = match position_phase {
        PositionPhaseIntegration::Plain(end_positions) => velocity_verlet_finish(
            &integrator_atoms,
            timestep_fs,
            &initial_forces,
            &end_positions,
            &end_forces,
        )
        .map_err(|source| VerletStepError::Integration {
            phase: VerletPhase::VelocityIntegration,
            source,
        })?,
        PositionPhaseIntegration::Langevin(position_step, plan) => langevin_finish(
            &position_step,
            plan.settings(),
            plan.noise(),
            &initial_forces,
            &end_forces,
        )
        .map_err(|error| classify_langevin_error(error, VerletPhase::VelocityIntegration))?,
    };
    let end_force_components = end_forces_in_snapshot_order(snapshot, &end_forces)?;
    let velocity_integration_elapsed = velocity_integration_started.elapsed();

    set_phase(phase, VerletPhase::Completion);
    let completion_started = Instant::now();
    let validated_end_forces =
        validate_cartesian_forces_electronvolt_per_angstrom(&end_force_components, atom_count)
            .map_err(|source| VerletStepError::ForceValidation {
                phase: VerletPhase::Completion,
                source,
            })?;
    let diagnostics = computation_diagnostics(&initial_output, &end_output, langevin_plan);
    let completion_elapsed = completion_started.elapsed();
    let timings = VerletStepTimings {
        initial_single_point_elapsed,
        initial_output_processing_elapsed,
        position_integration_elapsed,
        end_single_point_elapsed,
        end_output_processing_elapsed,
        velocity_integration_elapsed,
        completion_elapsed,
        total_elapsed: total_started.elapsed(),
    };

    Ok(VerletStepComputation {
        token: snapshot.token(),
        expected_structure_revision,
        backend_descriptor: backend_descriptor.clone(),
        initial_output,
        end_output,
        initial_forces,
        end_forces,
        validated_end_forces,
        integrated_states,
        end_single_point_request,
        langevin_settings: langevin_plan.map(LangevinStepPlan::settings),
        timings,
        diagnostics,
    })
}

fn set_phase(phase: &AtomicU8, value: VerletPhase) {
    phase.store(value.atomic_value(), Ordering::Relaxed);
}

fn check_cancellation(cancel: &AtomicBool, phase: VerletPhase) -> Result<(), VerletStepError> {
    if cancel.load(Ordering::Relaxed) {
        Err(VerletStepError::Cancelled { phase })
    } else {
        Ok(())
    }
}

fn classify_backend_error(error: BackendError, phase: VerletPhase) -> VerletStepError {
    match error {
        BackendError::Cancelled => VerletStepError::Cancelled { phase },
        BackendError::NonConverged(message) => VerletStepError::NonConverged { phase, message },
        source @ BackendError::InvalidOutput(_) => VerletStepError::InvalidOutput { phase, source },
        source => VerletStepError::Backend { phase, source },
    }
}

fn validate_single_point_output(
    output: &SinglePointOutput,
    atom_count: usize,
    phase: VerletPhase,
) -> Result<(), VerletStepError> {
    output
        .validate_for_atom_count(atom_count)
        .map_err(|source| VerletStepError::InvalidOutput { phase, source })?;
    if output.converged() {
        return Ok(());
    }

    let atom_count = atom_count.to_string();
    let message = if output.diagnostics().is_empty() {
        tr_args(
            "backend-output-reported-nonconverged",
            &crate::i18n_args!("atom-count" => atom_count),
        )
    } else {
        tr_args(
            "backend-output-reported-nonconverged-with-diagnostics",
            &crate::i18n_args!(
                "atom-count" => atom_count,
                "diagnostics" => output.diagnostics().join("; "),
            ),
        )
    };
    Err(VerletStepError::NonConverged { phase, message })
}

fn integrator_inputs(snapshot: &CalculationSnapshot) -> Vec<IntegratorAtomInput> {
    snapshot
        .atoms()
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

fn convert_output_forces(
    snapshot: &CalculationSnapshot,
    output: &SinglePointOutput,
) -> Result<Vec<KeyedForce>, GradientConversionError> {
    let expected_atom_ids = snapshot
        .atoms()
        .iter()
        .map(|atom| atom.atom_id())
        .collect::<Vec<_>>();
    if output.gradient_hartree_per_bohr().len() != expected_atom_ids.len() {
        return Err(GradientConversionError::GradientCountMismatch {
            expected: expected_atom_ids.len(),
            actual: output.gradient_hartree_per_bohr().len(),
        });
    }
    let keyed_gradients = snapshot
        .atoms()
        .iter()
        .zip(output.gradient_hartree_per_bohr())
        .map(|(atom, gradient)| KeyedGradient::new(atom.atom_id(), *gradient))
        .collect::<Vec<_>>();
    keyed_gradients_hartree_per_bohr_to_forces_ev_per_angstrom(&expected_atom_ids, &keyed_gradients)
}

fn end_single_point_request(
    snapshot: &CalculationSnapshot,
    end_positions: &[IntegratedPosition],
) -> Result<SinglePointRequest, VerletStepError> {
    if end_positions.len() != snapshot.atoms().len() {
        return Err(VerletStepError::Internal(format!(
            "position integration returned {} end positions for {} snapshot atoms",
            end_positions.len(),
            snapshot.atoms().len()
        )));
    }

    let mut atoms = Vec::with_capacity(snapshot.atoms().len());
    for (snapshot_atom, end_position) in snapshot.atoms().iter().zip(end_positions) {
        if end_position.atom_id() != snapshot_atom.atom_id() {
            return Err(VerletStepError::Internal(format!(
                "position integration order mismatch: snapshot atom {:?} but end-position atom {:?}",
                snapshot_atom.atom_id(),
                end_position.atom_id()
            )));
        }
        atoms.push(BackendGeometryAtom::new(
            snapshot_atom.atom_id(),
            snapshot_atom.atomic_number(),
            snapshot_atom.geometry().element_symbol(),
            end_position.position(),
        ));
    }

    Ok(SinglePointRequest::new_with_solvation(
        atoms,
        snapshot.total_charge_e(),
        snapshot.multiplicity(),
        snapshot.solvation_environment(),
    ))
}

fn end_forces_in_snapshot_order(
    snapshot: &CalculationSnapshot,
    end_forces: &[KeyedForce],
) -> Result<Vec<[f64; 3]>, VerletStepError> {
    if end_forces.len() != snapshot.atoms().len() {
        return Err(VerletStepError::Internal(format!(
            "converted end-force batch has {} vectors for {} snapshot atoms",
            end_forces.len(),
            snapshot.atoms().len()
        )));
    }

    let mut components = Vec::with_capacity(end_forces.len());
    for (snapshot_atom, force) in snapshot.atoms().iter().zip(end_forces) {
        if force.atom_id() != snapshot_atom.atom_id() {
            return Err(VerletStepError::Internal(format!(
                "end-force order mismatch: snapshot atom {:?} but force atom {:?}",
                snapshot_atom.atom_id(),
                force.atom_id()
            )));
        }
        components.push(force.force_ev_per_angstrom());
    }
    Ok(components)
}

fn computation_diagnostics(
    initial_output: &SinglePointOutput,
    end_output: &SinglePointOutput,
    langevin_plan: Option<&LangevinStepPlan>,
) -> Vec<String> {
    let mut diagnostics = Vec::new();
    for diagnostic in initial_output.diagnostics() {
        diagnostics.push(tr_args(
            "verlet-diagnostic-initial-single-point",
            &crate::i18n_args!("diagnostic" => diagnostic.as_str()),
        ));
    }
    for diagnostic in end_output.diagnostics() {
        diagnostics.push(tr_args(
            "verlet-diagnostic-end-single-point",
            &crate::i18n_args!("diagnostic" => diagnostic.as_str()),
        ));
    }
    if end_output.bond_order_evidence().is_none() {
        diagnostics.push(tr("verlet-diagnostic-missing-end-bond-order-evidence"));
    }
    if let Some(plan) = langevin_plan {
        let settings = plan.settings();
        diagnostics.push(tr_args(
            "verlet-diagnostic-langevin-splitting",
            &crate::i18n_args!(
                "target-temperature" => settings.target_temperature().as_f64().to_string(),
                "temperature-unit" => "K",
                "friction" => settings.friction().as_per_ps().to_string(),
                "friction-unit" => "ps^-1",
            ),
        ));
    }
    diagnostics
}

const _: () = {
    const fn assert_send<T: Send>() {}
    const fn assert_send_sync<T: Send + Sync>() {}

    assert_send::<VerletStepComputation>();
    assert_send::<VerletStepMessage>();
    assert_send::<VerletStepError>();
    assert_send_sync::<BackendVerletRuntime>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{BackendKind, BondOrderEvidence};
    use crate::domain::{
        AtomSpec, CanonicalSolvent, ChemicalScene, DomainCommand, ElementSymbolLookup,
        ImplicitSolvationModel, IsotopeMassLookup, MultiplicitySelection, NuclearSpecies, Position,
        SolvationEnvironment, Velocity,
    };
    use crate::simulation::{
        Friction, Kelvin, OrnsteinUhlenbeckError, SimulationController, StepWork, Timestep,
        Xoshiro256StarStar, sample_langevin_noise,
    };
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread;
    use std::time::{Duration, Instant};

    const TEST_REVISION: u64 = 77;

    #[test]
    fn localized_phase_and_error_wrappers_preserve_exact_default_english_wording() {
        assert_eq!(
            VerletPhase::InitialSinglePoint.to_string(),
            "initial single point"
        );
        assert_eq!(
            VerletPhase::PositionIntegration.to_string(),
            "position integration"
        );
        assert_eq!(VerletPhase::EndSinglePoint.to_string(), "end single point");
        assert_eq!(
            VerletPhase::VelocityIntegration.to_string(),
            "velocity integration"
        );
        assert_eq!(VerletPhase::Completion.to_string(), "completion");
        assert_eq!(
            VerletStepError::Backend {
                phase: VerletPhase::InitialSinglePoint,
                source: BackendError::Unavailable("detail".to_owned()),
            }
            .to_string(),
            "backend failure during initial single point: backend unavailable: detail"
        );
        assert_eq!(
            VerletStepError::Cancelled {
                phase: VerletPhase::EndSinglePoint,
            }
            .to_string(),
            "velocity-Verlet step was cancelled before or during end single point"
        );
        assert_eq!(
            VerletStepError::NonConverged {
                phase: VerletPhase::EndSinglePoint,
                message: "detail".to_owned(),
            }
            .to_string(),
            "backend calculation during end single point did not converge: detail"
        );
        assert_eq!(
            VerletStepError::Internal("detail".to_owned()).to_string(),
            "internal velocity-Verlet coordinator error: detail"
        );
    }

    #[test]
    fn localized_langevin_plan_validation_errors_preserve_exact_default_english_wording() {
        let plan_token: CalculationToken = serde_json::from_str(
            r#"{"step_sequence":11,"nonce":22,"authoritative_generation":33}"#,
        )
        .expect("fixed plan test token must deserialize");
        let snapshot_token: CalculationToken = serde_json::from_str(
            r#"{"step_sequence":44,"nonce":55,"authoritative_generation":66}"#,
        )
        .expect("fixed snapshot test token must deserialize");
        let atom_id = |raw| AtomId::new(raw).expect("nonzero test atom ID");

        let duplicate_noise_id = atom_id(7);
        let unexpected_noise_id = atom_id(8);
        let missing_noise_id = atom_id(9);
        let nonfinite_noise_id = atom_id(10);
        let duplicate_expectation_id = atom_id(11);
        let unexpected_expectation_id = atom_id(12);
        let missing_expectation_id = atom_id(13);
        let mismatch_id = atom_id(14);
        let expected_input = ThermostatAtomInput::from_raw_parts(
            mismatch_id,
            Velocity::new(1.0, -2.5, 3.25).expect("fixed expected velocity is finite"),
            4.5,
        );
        let actual_input = ThermostatAtomInput::from_raw_parts(
            mismatch_id,
            Velocity::new(4.0, -5.5, 6.75).expect("fixed actual velocity is finite"),
            7.25,
        );

        let cases = [
            (
                LangevinPlanValidationError::TokenMismatch {
                    plan_token,
                    snapshot_token,
                },
                concat!(
                    "Langevin plan token CalculationToken { step_sequence: 11, nonce: 22, authoritative_generation: 33 } ",
                    "does not match snapshot token CalculationToken { step_sequence: 44, nonce: 55, authoritative_generation: 66 }; ",
                    "the plan belongs to a different calculation attempt and its noise must never be consumed"
                ),
            ),
            (
                LangevinPlanValidationError::NoiseCountMismatch {
                    expected: 5,
                    actual: 3,
                },
                "Langevin noise batch has 3 records but exactly 5 are required (zero atoms require zero noise and consume nothing)",
            ),
            (
                LangevinPlanValidationError::DuplicateNoiseAtomId {
                    atom_id: duplicate_noise_id,
                },
                "duplicate atom ID atom-7 in Langevin noise batch",
            ),
            (
                LangevinPlanValidationError::UnexpectedNoiseAtomId {
                    atom_id: unexpected_noise_id,
                },
                "Langevin noise batch contains atom atom-8, which is not in the snapshot atom list",
            ),
            (
                LangevinPlanValidationError::MissingNoiseAtomId {
                    atom_id: missing_noise_id,
                },
                "Langevin noise batch is missing a record for snapshot atom atom-9",
            ),
            (
                LangevinPlanValidationError::NonFiniteNoiseComponent {
                    atom_id: nonfinite_noise_id,
                    phase: LangevinNoisePhase::PreStep,
                    component_index: 1,
                    value: f64::NAN,
                },
                "pre-step Langevin noise component 1 for atom atom-10 must be finite, got NaN",
            ),
            (
                LangevinPlanValidationError::NonFiniteNoiseComponent {
                    atom_id: nonfinite_noise_id,
                    phase: LangevinNoisePhase::PostStep,
                    component_index: 2,
                    value: f64::NEG_INFINITY,
                },
                "post-step Langevin noise component 2 for atom atom-10 must be finite, got -inf",
            ),
            (
                LangevinPlanValidationError::ExpectationCountMismatch {
                    expected: 6,
                    actual: 4,
                },
                "thermostat input expectation has 4 records but exactly 6 are required",
            ),
            (
                LangevinPlanValidationError::DuplicateExpectationAtomId {
                    atom_id: duplicate_expectation_id,
                },
                "duplicate atom ID atom-11 in thermostat input expectation",
            ),
            (
                LangevinPlanValidationError::UnexpectedExpectationAtomId {
                    atom_id: unexpected_expectation_id,
                },
                "thermostat input expectation contains atom atom-12, which is not in the snapshot atom list",
            ),
            (
                LangevinPlanValidationError::MissingExpectationAtomId {
                    atom_id: missing_expectation_id,
                },
                "thermostat input expectation is missing a record for snapshot atom atom-13",
            ),
            (
                LangevinPlanValidationError::ExpectationMismatch {
                    atom_id: mismatch_id,
                    expected: expected_input,
                    actual: actual_input,
                },
                concat!(
                    "thermostat input expectation for atom atom-14 does not exactly match the snapshot thermostat input: ",
                    "expected ThermostatAtomInput { atom_id: AtomId(14), velocity: Velocity { x: AngstromPerFemtosecond(1.0), ",
                    "y: AngstromPerFemtosecond(-2.5), z: AngstromPerFemtosecond(3.25) }, mass_atomic_mass_units: 4.5 }, ",
                    "actual ThermostatAtomInput { atom_id: AtomId(14), velocity: Velocity { x: AngstromPerFemtosecond(4.0), ",
                    "y: AngstromPerFemtosecond(-5.5), z: AngstromPerFemtosecond(6.75) }, mass_atomic_mass_units: 7.25 }"
                ),
            ),
        ];

        for (error, expected) in cases {
            assert_eq!(error.to_string(), expected);
            assert!(
                std::error::Error::source(&error).is_none(),
                "Langevin plan validation variants have no lower-level error source"
            );
        }
    }

    struct Lookup;

    impl ElementSymbolLookup for Lookup {
        fn element_symbol(&self, z: u16) -> Option<&str> {
            match z {
                1 => Some("H"),
                _ => None,
            }
        }
    }

    impl IsotopeMassLookup for Lookup {
        fn isotope_mass_u(&self, z: u16, neutron_count: u16) -> Option<f64> {
            match (z, neutron_count) {
                (1, 0) => Some(1.0078250319),
                _ => None,
            }
        }
    }

    #[derive(Clone)]
    enum ScriptedCall {
        Respond(Result<SinglePointOutput, BackendError>),
        WaitForCancelThen(Result<SinglePointOutput, BackendError>),
    }

    struct ScriptedBackendState {
        calls: usize,
        requests: Vec<SinglePointRequest>,
        cancel_seen_at_entry: Vec<bool>,
        responses: VecDeque<ScriptedCall>,
        cancel_on_call: Vec<(usize, Arc<AtomicBool>)>,
    }

    /// Deterministic backend test double. It records every request and the
    /// cancellation flag state visible at entry, then returns queued outputs in
    /// call order. `WaitForCancelThen` models a backend process boundary at
    /// which the shared cancellation flag becomes observable.
    struct ScriptedBackend {
        state: Mutex<ScriptedBackendState>,
    }

    impl ScriptedBackend {
        fn new(responses: Vec<ScriptedCall>) -> Self {
            Self {
                state: Mutex::new(ScriptedBackendState {
                    calls: 0,
                    requests: Vec::new(),
                    cancel_seen_at_entry: Vec::new(),
                    responses: responses.into(),
                    cancel_on_call: Vec::new(),
                }),
            }
        }

        fn cancel_on_call(&self, call: usize, flag: Arc<AtomicBool>) {
            self.state
                .lock()
                .expect("scripted backend mutex poisoned")
                .cancel_on_call
                .push((call, flag));
        }

        fn call_count(&self) -> usize {
            self.state
                .lock()
                .expect("scripted backend mutex poisoned")
                .calls
        }

        fn requests(&self) -> Vec<SinglePointRequest> {
            self.state
                .lock()
                .expect("scripted backend mutex poisoned")
                .requests
                .clone()
        }

        fn cancel_seen_at_entry(&self) -> Vec<bool> {
            self.state
                .lock()
                .expect("scripted backend mutex poisoned")
                .cancel_seen_at_entry
                .clone()
        }
    }

    impl QuantumBackend for ScriptedBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Xtb
        }

        fn probe(&self) -> Result<BackendDescriptor, BackendError> {
            Ok(test_descriptor())
        }

        fn calculate_single_point(
            &self,
            request: &SinglePointRequest,
            cancel: &AtomicBool,
        ) -> Result<SinglePointOutput, BackendError> {
            let (call, response, cancel_flags) = {
                let mut state = self.state.lock().expect("scripted backend mutex poisoned");
                state.calls += 1;
                let call = state.calls;
                state.requests.push(request.clone());
                state
                    .cancel_seen_at_entry
                    .push(cancel.load(Ordering::Relaxed));
                let response = state.responses.pop_front().unwrap_or_else(|| {
                    ScriptedCall::Respond(Err(BackendError::Adapter(format!(
                        "scripted backend received unscripted call {call}"
                    ))))
                });
                let cancel_flags = state
                    .cancel_on_call
                    .iter()
                    .filter(|(trigger_call, _)| *trigger_call == call)
                    .map(|(_, flag)| Arc::clone(flag))
                    .collect::<Vec<_>>();
                (call, response, cancel_flags)
            };

            for flag in cancel_flags {
                flag.store(true, Ordering::SeqCst);
            }

            match response {
                ScriptedCall::Respond(result) => result,
                ScriptedCall::WaitForCancelThen(result) => {
                    let started = Instant::now();
                    while !cancel.load(Ordering::Relaxed) {
                        if started.elapsed() > Duration::from_secs(2) {
                            return Err(BackendError::Adapter(format!(
                                "scripted backend call {call} was not cancelled within the test timeout"
                            )));
                        }
                        thread::sleep(Duration::from_millis(1));
                    }
                    result
                }
            }
        }
    }

    /// Backend double modelling a genuinely wedged adapter: every single-point
    /// call blocks until the test opens the gate and deliberately never observes
    /// the cooperative cancellation flag. This is the wedge shape a subprocess
    /// adapter defect, a deadlock, or a custom backend without timeouts would
    /// produce — the call simply never returns while the gate is closed.
    struct WedgedIgnoringCancelBackend {
        calls: std::sync::atomic::AtomicUsize,
        passed_gate: std::sync::atomic::AtomicUsize,
        release: Arc<AtomicBool>,
    }

    impl WedgedIgnoringCancelBackend {
        fn new() -> Self {
            Self {
                calls: std::sync::atomic::AtomicUsize::new(0),
                passed_gate: std::sync::atomic::AtomicUsize::new(0),
                release: Arc::new(AtomicBool::new(false)),
            }
        }

        fn release_flag(&self) -> Arc<AtomicBool> {
            Arc::clone(&self.release)
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }

        /// Number of backend calls that escaped the wedge gate. Unlike the
        /// entered-call count, a gate pass proves the wedged thread is awake
        /// and progressing past the blocking spin, which makes it an
        /// unambiguous positive synchronization signal once only one wedged
        /// thread remains.
        fn gate_pass_count(&self) -> usize {
            self.passed_gate.load(Ordering::SeqCst)
        }
    }

    impl QuantumBackend for WedgedIgnoringCancelBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Xtb
        }

        fn probe(&self) -> Result<BackendDescriptor, BackendError> {
            Ok(test_descriptor())
        }

        fn calculate_single_point(
            &self,
            _request: &SinglePointRequest,
            _cancel: &AtomicBool,
        ) -> Result<SinglePointOutput, BackendError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            // The cancellation flag is deliberately never read here: this is
            // exactly how a wedged worker fails to respond to cooperative
            // cancellation. The gate is test-controlled so the thread can be
            // released at the end rather than leaked forever.
            while !self.release.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(1));
            }
            self.passed_gate.fetch_add(1, Ordering::SeqCst);
            Ok(scripted_output(
                initial_gradients(),
                true,
                Some(end_bond_matrix()),
            ))
        }
    }

    /// Backend double that panics inside the first single-point call. This
    /// models a worker-thread invariant violation: the thread terminates
    /// without ever sending its terminal message.
    struct PanickingBackend;

    impl QuantumBackend for PanickingBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Xtb
        }

        fn probe(&self) -> Result<BackendDescriptor, BackendError> {
            Ok(test_descriptor())
        }

        fn calculate_single_point(
            &self,
            _request: &SinglePointRequest,
            _cancel: &AtomicBool,
        ) -> Result<SinglePointOutput, BackendError> {
            panic!("deterministic test-injected panic inside the backend call")
        }
    }

    struct SnapshotFixture {
        scene: ChemicalScene,
        controller: SimulationController,
        snapshot: CalculationSnapshot,
        token: CalculationToken,
        step: StepWork,
    }

    fn test_descriptor() -> BackendDescriptor {
        BackendDescriptor::new(
            BackendKind::Xtb,
            Some("6.8.0".to_owned()),
            "scripted-test-method",
            Some("test-double".to_owned()),
            None,
        )
    }

    fn add_hydrogen(scene: &mut ChemicalScene, position: Position, velocity: Velocity) {
        scene
            .apply_command(DomainCommand::add_atom(
                AtomSpec::neutral(
                    NuclearSpecies::new(1, 0).expect("hydrogen-1 is a valid species"),
                    position,
                    velocity,
                ),
                MultiplicitySelection::AutomaticLowestValid,
            ))
            .expect("test atom addition should succeed");
    }

    fn snapshot_fixture() -> SnapshotFixture {
        let mut scene = ChemicalScene::new();
        add_hydrogen(
            &mut scene,
            Position::new(0.0, 0.0, 0.0).expect("finite position"),
            Velocity::new(0.01, 0.0, 0.0).expect("finite velocity"),
        );
        add_hydrogen(
            &mut scene,
            Position::new(0.74, 0.0, 0.0).expect("finite position"),
            Velocity::new(-0.02, 0.0, 0.01).expect("finite velocity"),
        );

        // CalculationToken and StepWork fields are private by design. Mint a
        // real pair through the production controller lifecycle, then never let
        // the backend worker see the controller again.
        let mut controller = SimulationController::new();
        controller.pause();
        let step = controller
            .request_single_step()
            .expect("single-step work should be minted");
        let token = controller
            .begin_next_calculation()
            .expect("calculation token should be minted");
        let snapshot = CalculationSnapshot::from_scene(&scene, token, step, &Lookup)
            .expect("hydrogen test snapshot should be valid");
        SnapshotFixture {
            scene,
            controller,
            snapshot,
            token,
            step,
        }
    }

    fn initial_gradients() -> Vec<[f64; 3]> {
        vec![[0.010, 0.0, 0.0], [-0.020, 0.010, 0.0]]
    }

    fn end_gradients() -> Vec<[f64; 3]> {
        vec![[0.030, -0.010, 0.0], [0.010, 0.020, -0.020]]
    }

    fn end_bond_matrix() -> Vec<Vec<f64>> {
        vec![vec![0.0, 0.7], vec![0.7, 0.0]]
    }

    fn scripted_output(
        gradients: Vec<[f64; 3]>,
        converged: bool,
        bond_order_matrix: Option<Vec<Vec<f64>>>,
    ) -> SinglePointOutput {
        SinglePointOutput::new(
            -1.25,
            gradients,
            bond_order_matrix.map(BondOrderEvidence::DenseMatrix),
            converged,
            Some("6.8.0".to_owned()),
            "scripted-test-method",
            Some("test-double".to_owned()),
            Vec::new(),
        )
    }

    fn scripted_initial_output() -> SinglePointOutput {
        scripted_output(initial_gradients(), true, None)
    }

    fn scripted_end_output(bond_order_matrix: Option<Vec<Vec<f64>>>) -> SinglePointOutput {
        scripted_output(end_gradients(), true, bond_order_matrix)
    }

    fn successful_scripted_backend(
        end_bond_order_matrix: Option<Vec<Vec<f64>>>,
    ) -> ScriptedBackend {
        ScriptedBackend::new(vec![
            ScriptedCall::Respond(Ok(scripted_initial_output())),
            ScriptedCall::Respond(Ok(scripted_end_output(end_bond_order_matrix))),
        ])
    }

    #[test]
    fn end_single_point_request_preserves_exact_snapshot_solvation_environment() {
        let mut fixture = snapshot_fixture();
        let environment =
            SolvationEnvironment::implicit(ImplicitSolvationModel::Gbsa, CanonicalSolvent::Toluene);
        fixture
            .scene
            .apply_command(DomainCommand::set_solvation_environment(environment))
            .expect("test solvation command should succeed");
        let snapshot =
            CalculationSnapshot::from_scene(&fixture.scene, fixture.token, fixture.step, &Lookup)
                .expect("solvated hydrogen test snapshot should be valid");

        let integrator_inputs: Vec<IntegratorAtomInput> = snapshot
            .atoms()
            .iter()
            .map(|atom| {
                IntegratorAtomInput::from_raw_parts(
                    atom.atom_id(),
                    atom.position(),
                    atom.velocity(),
                    atom.mass_u(),
                )
            })
            .collect();
        let zero_forces: Vec<KeyedForce> = snapshot
            .atoms()
            .iter()
            .map(|atom| KeyedForce::new(atom.atom_id(), [0.0, 0.0, 0.0]))
            .collect();
        let end_positions = velocity_verlet_positions(&integrator_inputs, 0.5, &zero_forces)
            .expect("finite fixture positions should integrate");

        let request = end_single_point_request(&snapshot, &end_positions)
            .expect("end request should preserve snapshot ordering");
        assert_eq!(request.solvation_environment(), environment);
        assert_eq!(request.total_charge_e(), snapshot.total_charge_e());
        assert_eq!(request.multiplicity(), snapshot.multiplicity());
    }

    fn runtime_for(backend: Arc<ScriptedBackend>) -> BackendVerletRuntime {
        let backend: Arc<dyn QuantumBackend> = backend;
        BackendVerletRuntime::new(backend, test_descriptor())
    }

    /// Runs the real worker computation synchronously against the scripted
    /// backend and sends its genuine terminal message into `runtime`'s channel.
    /// The production worker body is not itself asynchronous; threading is only
    /// the spawn wrapper, so this preserves result construction and the final
    /// cancellation checkpoint without relying on sleep-based scheduling.
    fn run_scripted_worker_into_runtime(
        runtime: &BackendVerletRuntime,
        backend: &Arc<ScriptedBackend>,
        snapshot: CalculationSnapshot,
        expected_structure_revision: u64,
        cancel: Arc<AtomicBool>,
        before_terminal_send: impl FnOnce(),
    ) {
        run_scripted_worker_with_plan_into_runtime(
            runtime,
            backend,
            snapshot,
            expected_structure_revision,
            None,
            cancel,
            before_terminal_send,
        );
    }

    /// Same synchronous worker seam as [`run_scripted_worker_into_runtime`],
    /// but with an explicit token-bound Langevin plan moved into the worker
    /// input exactly as a production Langevin start would.
    fn run_scripted_worker_with_plan_into_runtime(
        runtime: &BackendVerletRuntime,
        backend: &Arc<ScriptedBackend>,
        snapshot: CalculationSnapshot,
        expected_structure_revision: u64,
        langevin_plan: Option<LangevinStepPlan>,
        cancel: Arc<AtomicBool>,
        before_terminal_send: impl FnOnce(),
    ) {
        let backend_clone: Arc<ScriptedBackend> = Arc::clone(backend);
        let backend_trait: Arc<dyn QuantumBackend> = backend_clone;
        let input = VerletWorkerInput {
            backend: backend_trait,
            backend_descriptor: test_descriptor(),
            snapshot,
            expected_structure_revision,
            langevin_plan,
            sender: lock_unpoisoned(&runtime.sender).clone(),
            cancel,
            phase: Arc::new(AtomicU8::new(
                VerletPhase::InitialSinglePoint.atomic_value(),
            )),
        };
        run_verlet_worker_with_send_hook(input, before_terminal_send);
    }

    /// Installs the handle state of a worker whose OS thread has already
    /// finished. `None` makes the handle finished and joining it a no-op; the
    /// shared cancellation Arc is the same object the synchronous worker seam
    /// uses, so attribution capture observes exactly the cancellation bit that
    /// would have survived racing a real finished thread.
    ///
    /// Installing a worker is the test seam's equivalent of a production start,
    /// so it also advances the runtime's latest-started-token bookkeeping in
    /// installation order, mirroring what `start_snapshot` does for real
    /// spawns.
    fn install_finished_test_worker(
        runtime: &mut BackendVerletRuntime,
        token: CalculationToken,
        expected_structure_revision: u64,
        cancel: Arc<AtomicBool>,
    ) {
        let running = RunningVerletStep {
            token,
            expected_structure_revision,
            cancel,
            phase: Arc::new(AtomicU8::new(VerletPhase::Completion.atomic_value())),
            join_handle: None,
            started_at: Instant::now(),
            cancel_requested_at: Mutex::new(None),
            terminal_emitted: false,
        };
        {
            let mut workers = lock_unpoisoned(&runtime.worker_state);
            assert!(
                workers.worker.is_none(),
                "finished test worker installation requires the previous worker to be retired"
            );
            workers.worker = Some(running);
        }
        runtime.latest_started_token = Some(token);
    }

    /// Mints a distinct retry nonce through the real controller lifecycle and
    /// clones the same scene/step into a snapshot carrying that fresh token.
    fn remint_snapshot_with_fresh_token(fixture: &mut SnapshotFixture) -> CalculationToken {
        fixture
            .controller
            .cancel_calculation(fixture.token)
            .expect("the fixture token should be pending so it can be retired");
        let token = fixture
            .controller
            .begin_next_calculation()
            .expect("single-step playback should permit a fresh retry nonce");
        assert_ne!(token, fixture.token);
        fixture.snapshot =
            CalculationSnapshot::from_scene(&fixture.scene, token, fixture.step, &Lookup)
                .expect("the unchanged hydrogen fixture should snapshot for a fresh token");
        fixture.token = token;
        token
    }

    fn wait_for_terminal_message(runtime: &mut BackendVerletRuntime) -> VerletStepMessage {
        for _ in 0..500 {
            if let Some(message) = runtime.poll_message() {
                return message;
            }
            thread::sleep(Duration::from_millis(2));
        }
        panic!("timed out waiting for velocity-Verlet worker message")
    }

    fn wait_for_call_count(backend: &ScriptedBackend, expected: usize) {
        for _ in 0..500 {
            if backend.call_count() >= expected {
                return;
            }
            thread::sleep(Duration::from_millis(2));
        }
        panic!("timed out waiting for scripted backend call {expected}")
    }

    /// Waits for the owned OS worker thread to exit without polling or otherwise
    /// observing its queued terminal message. This is the exact physical/logical
    /// boundary the drain-boundary cancellation contract must keep distinct.
    fn wait_for_worker_thread_idle(runtime: &BackendVerletRuntime) {
        for _ in 0..5_000 {
            if !runtime.worker_thread_busy() {
                return;
            }
            thread::sleep(Duration::from_millis(1));
        }
        panic!("timed out waiting for velocity-Verlet worker thread to finish")
    }

    fn expect_success(message: VerletStepMessage) -> Box<VerletStepComputation> {
        match message {
            VerletStepMessage::Succeeded { computation, .. } => computation,
            VerletStepMessage::Failed { error, .. } => {
                panic!("expected successful velocity-Verlet step, got failure: {error}")
            }
        }
    }

    fn expect_failure(message: VerletStepMessage) -> VerletStepError {
        match message {
            VerletStepMessage::Failed { error, .. } => error,
            VerletStepMessage::Succeeded { .. } => {
                panic!("expected failed velocity-Verlet step, got success")
            }
        }
    }

    fn fresh_phase() -> AtomicU8 {
        AtomicU8::new(VerletPhase::InitialSinglePoint.atomic_value())
    }

    fn compute_directly(
        backend: &ScriptedBackend,
        snapshot: &CalculationSnapshot,
        cancel: &AtomicBool,
    ) -> Result<VerletStepComputation, VerletStepError> {
        compute_directly_with_plan(backend, snapshot, None, cancel)
    }

    fn compute_directly_with_plan(
        backend: &ScriptedBackend,
        snapshot: &CalculationSnapshot,
        langevin_plan: Option<&LangevinStepPlan>,
        cancel: &AtomicBool,
    ) -> Result<VerletStepComputation, VerletStepError> {
        let descriptor = test_descriptor();
        let phase = fresh_phase();
        compute_verlet_step(
            backend,
            &descriptor,
            snapshot,
            TEST_REVISION,
            langevin_plan,
            cancel,
            &phase,
        )
    }

    fn expected_forces(snapshot: &CalculationSnapshot, gradients: &[[f64; 3]]) -> Vec<KeyedForce> {
        let expected_atom_ids = snapshot
            .atoms()
            .iter()
            .map(|atom| atom.atom_id())
            .collect::<Vec<_>>();
        let keyed_gradients = snapshot
            .atoms()
            .iter()
            .zip(gradients)
            .map(|(atom, gradient)| KeyedGradient::new(atom.atom_id(), *gradient))
            .collect::<Vec<_>>();
        keyed_gradients_hartree_per_bohr_to_forces_ev_per_angstrom(
            &expected_atom_ids,
            &keyed_gradients,
        )
        .expect("test gradients should convert")
    }

    fn successful_computation(
        end_matrix: Option<Vec<Vec<f64>>>,
    ) -> (
        SnapshotFixture,
        Box<VerletStepComputation>,
        Arc<ScriptedBackend>,
        BackendVerletRuntime,
    ) {
        let fixture = snapshot_fixture();
        let backend = Arc::new(successful_scripted_backend(end_matrix));
        let mut runtime = runtime_for(Arc::clone(&backend));
        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION)
            .expect("first velocity-Verlet step should start");
        let message = wait_for_terminal_message(&mut runtime);
        let computation = expect_success(message);
        (fixture, computation, backend, runtime)
    }

    /// Distinctive non-default Langevin settings so tests can prove which
    /// exact settings object travelled through the worker.
    fn test_langevin_settings() -> LangevinSettings {
        LangevinSettings::new(
            Kelvin::new(300.0).expect("test temperature is valid"),
            Friction::from_per_ps(1.5).expect("test friction is valid"),
        )
    }

    /// Hand-crafted non-zero noise in snapshot atom order. Distinctive
    /// component magnitudes make pre/post mix-ups and cross-atom mix-ups
    /// visible in integrated output instead of hiding in symmetric zeros.
    fn test_noise(snapshot: &CalculationSnapshot) -> Vec<KeyedLangevinNoise> {
        snapshot
            .atoms()
            .iter()
            .enumerate()
            .map(|(index, atom)| {
                let scale = 1.0 + index as f64;
                KeyedLangevinNoise::new(
                    atom.atom_id(),
                    [0.5 * scale, -scale, 1.5 * scale],
                    [-2.0 * scale, 2.5 * scale, -3.0 * scale],
                )
            })
            .collect()
    }

    /// A fully valid token-bound plan for `snapshot`, assembled exactly as a
    /// correct parent would: exact token, exact keyed noise for the snapshot
    /// atoms, exact snapshot-derived thermostat-input expectation.
    fn valid_plan(snapshot: &CalculationSnapshot) -> LangevinStepPlan {
        LangevinStepPlan::new(
            snapshot.token(),
            test_langevin_settings(),
            test_noise(snapshot),
            thermostat_inputs_for_snapshot(snapshot),
        )
    }

    /// A snapshot fixture whose work item carries a non-default timestep.
    fn snapshot_fixture_with_timestep(timestep_fs: f64) -> SnapshotFixture {
        let mut scene = ChemicalScene::new();
        add_hydrogen(
            &mut scene,
            Position::new(0.0, 0.0, 0.0).expect("finite position"),
            Velocity::new(0.01, 0.0, 0.0).expect("finite velocity"),
        );
        add_hydrogen(
            &mut scene,
            Position::new(0.74, 0.0, 0.0).expect("finite position"),
            Velocity::new(-0.02, 0.0, 0.01).expect("finite velocity"),
        );

        let mut controller = SimulationController::new();
        controller.set_timestep(
            Timestep::new(timestep_fs).expect("test timestep must be positive and finite"),
        );
        controller.pause();
        let step = controller
            .request_single_step()
            .expect("single-step work should be minted");
        let token = controller
            .begin_next_calculation()
            .expect("calculation token should be minted");
        let snapshot = CalculationSnapshot::from_scene(&scene, token, step, &Lookup)
            .expect("hydrogen test snapshot should be valid");
        SnapshotFixture {
            scene,
            controller,
            snapshot,
            token,
            step,
        }
    }

    /// Direct kernel-composition reference for one valid plan: exactly the
    /// public two-phase Langevin API a correct worker must reproduce.
    fn direct_langevin_reference(
        snapshot: &CalculationSnapshot,
        plan: &LangevinStepPlan,
    ) -> (LangevinPositionStep, Vec<IntegratedAtomState>) {
        let inputs = integrator_inputs(snapshot);
        let timestep_fs = snapshot.step().timestep().as_femtoseconds();
        let initial_forces = expected_forces(snapshot, &initial_gradients());
        let end_forces = expected_forces(snapshot, &end_gradients());
        let position_step = langevin_positions(
            &inputs,
            timestep_fs,
            plan.settings(),
            plan.noise(),
            &initial_forces,
        )
        .expect("direct reference position phase should succeed");
        let states = langevin_finish(
            &position_step,
            plan.settings(),
            plan.noise(),
            &initial_forces,
            &end_forces,
        )
        .expect("direct reference finish should succeed");
        (position_step, states)
    }

    /// Valid plan with caller-supplied noise and the exact snapshot-derived
    /// thermostat-input expectation.
    fn valid_plan_with_noise(
        snapshot: &CalculationSnapshot,
        noise: Vec<KeyedLangevinNoise>,
    ) -> LangevinStepPlan {
        LangevinStepPlan::new(
            snapshot.token(),
            test_langevin_settings(),
            noise,
            thermostat_inputs_for_snapshot(snapshot),
        )
    }

    /// Valid plan with the hand-crafted test noise and a caller-supplied
    /// thermostat-input expectation.
    fn valid_plan_with_expectation(
        snapshot: &CalculationSnapshot,
        expectation: Vec<ThermostatAtomInput>,
    ) -> LangevinStepPlan {
        LangevinStepPlan::new(
            snapshot.token(),
            test_langevin_settings(),
            test_noise(snapshot),
            expectation,
        )
    }

    /// A stable atom ID provably absent from the fixture snapshot.
    fn unknown_atom_id(snapshot: &CalculationSnapshot) -> AtomId {
        let greatest = snapshot
            .atoms()
            .iter()
            .map(|atom| atom.atom_id().get())
            .max()
            .expect("the production snapshot fixture is non-empty");
        AtomId::new(greatest + 1_000).expect("the test-only unknown ID is nonzero")
    }

    /// Asserts exact equality of stable IDs, positions and velocities, and then
    /// of the complete integrated-state records as a whole. The domain vector
    /// equality is exact `f64` equality rather than a tolerance: worker and
    /// reference execute the same deterministic arithmetic and must agree
    /// exactly, not merely approximately.
    fn assert_states_match_exactly(
        actual: &[IntegratedAtomState],
        expected: &[IntegratedAtomState],
    ) {
        assert_eq!(actual.len(), expected.len());
        for (index, (actual_state, expected_state)) in
            actual.iter().zip(expected.iter()).enumerate()
        {
            assert_eq!(
                actual_state.atom_id(),
                expected_state.atom_id(),
                "stable atom ID mismatch at index {index}"
            );
            assert_eq!(
                actual_state.position(),
                expected_state.position(),
                "position mismatch at index {index}"
            );
            assert_eq!(
                actual_state.velocity(),
                expected_state.velocity(),
                "velocity mismatch at index {index}"
            );
        }
        assert_eq!(actual, expected);
    }

    /// Asserts that an end-point single-point request evaluates exactly the
    /// positions carried by the Langevin position phase, in keyed atom order.
    fn assert_end_request_matches_langevin_positions(
        request: &SinglePointRequest,
        position_step: &LangevinPositionStep,
    ) {
        assert_eq!(request.atoms().len(), position_step.end_positions().len());
        for (index, (request_atom, end_position)) in request
            .atoms()
            .iter()
            .zip(position_step.end_positions().iter())
            .enumerate()
        {
            assert_eq!(
                request_atom.atom_id(),
                end_position.atom_id(),
                "end-request atom ID mismatch at index {index}"
            );
            assert_eq!(
                request_atom.position(),
                end_position.position(),
                "end-request position mismatch at index {index}"
            );
        }
    }

    /// Validates one defective plan directly, then sends it through the real
    /// asynchronous start path and proves that the tokened worker failure is
    /// emitted before the scripted backend is entered even once.
    fn assert_invalid_plan_fails_fast_before_backend(
        snapshot: &CalculationSnapshot,
        plan: LangevinStepPlan,
        expect_validation_error: impl FnOnce(&LangevinPlanValidationError),
    ) {
        let validation_error = validate_langevin_plan_for_snapshot(&plan, snapshot)
            .expect_err("the defective test plan must be rejected by exact validation");
        expect_validation_error(&validation_error);
        let validation_error_text = validation_error.to_string();

        let backend = Arc::new(ScriptedBackend::new(Vec::new()));
        let mut runtime = runtime_for(Arc::clone(&backend));
        let started_token = runtime
            .start_snapshot_with_langevin_plan(snapshot.clone(), TEST_REVISION, Some(plan))
            .expect("even a defective worker-side plan starts as a tokened attempt");
        assert_eq!(started_token, snapshot.token());

        let message = wait_for_terminal_message(&mut runtime);
        assert_eq!(message.token(), snapshot.token());
        assert_eq!(message.expected_structure_revision(), TEST_REVISION);
        let error = expect_failure(message);
        let detail = match error {
            VerletStepError::Internal(detail) => detail,
            other => panic!("expected internal plan-validation failure, got {other}"),
        };
        assert!(
            detail.contains(
                "token-bound Langevin plan validation failed before any backend work was performed"
            ),
            "the terminal error must identify pre-backend validation: {detail}"
        );
        assert!(
            detail.contains(&validation_error_text),
            "the exact validation error text must be preserved.\nvalidation: {validation_error_text}\nterminal: {detail}"
        );
        assert_eq!(
            backend.call_count(),
            0,
            "a defective Langevin plan must fail before any backend call"
        );
        assert!(!runtime.has_active_step());
        assert!(
            runtime
                .last_error()
                .is_some_and(|line| line.contains("Langevin plan validation failed")),
            "the fresh terminal failure must be visible in runtime diagnostics"
        );
    }

    #[test]
    fn valid_langevin_plan_travels_through_start_and_matches_direct_reference() {
        let fixture = snapshot_fixture_with_timestep(0.73);
        // Deliberately reverse both keyed record batches. Validation and the
        // OU kernels are keyed by stable atom ID, so this is exactly the same
        // physical input even though it is not in snapshot slice order. Using
        // it in the production start path prevents a positional-noise
        // reinterpretation from going unnoticed.
        let mut noise = test_noise(&fixture.snapshot);
        noise.reverse();
        let mut expectation = thermostat_inputs_for_snapshot(&fixture.snapshot);
        expectation.reverse();
        let plan =
            LangevinStepPlan::new(fixture.token, test_langevin_settings(), noise, expectation);
        let (position_step, expected_states) = direct_langevin_reference(&fixture.snapshot, &plan);

        // The same keyed input in canonical snapshot order must produce the
        // same reference bit-for-bit. This precondition makes the reversed
        // plan a genuine keying check rather than merely a different noise
        // batch.
        let canonical_plan = valid_plan(&fixture.snapshot);
        let (canonical_position_step, canonical_states) =
            direct_langevin_reference(&fixture.snapshot, &canonical_plan);
        assert_eq!(
            position_step.end_positions(),
            canonical_position_step.end_positions()
        );
        assert_states_match_exactly(&expected_states, &canonical_states);

        // The fixture must also be sensitive to the settings object itself:
        // exact agreement with the correct reference would otherwise be unable
        // to detect a worker that echoed `langevin_settings` while integrating
        // with different thermostat parameters.
        let different_settings = LangevinSettings::new(
            Kelvin::new(317.5).expect("different test temperature is valid"),
            Friction::from_per_ps(2.25).expect("different test friction is valid"),
        );
        let different_settings_plan = LangevinStepPlan::new(
            fixture.token,
            different_settings,
            plan.noise().to_vec(),
            plan.expected_thermostat_inputs().to_vec(),
        );
        let (_, different_settings_states) =
            direct_langevin_reference(&fixture.snapshot, &different_settings_plan);
        assert_ne!(
            expected_states, different_settings_states,
            "the test fixture must discriminate the selected thermostat settings"
        );

        let backend = Arc::new(successful_scripted_backend(Some(end_bond_matrix())));
        let mut runtime = runtime_for(Arc::clone(&backend));

        let started_token = runtime
            .start_snapshot_with_langevin_plan(
                fixture.snapshot.clone(),
                TEST_REVISION,
                Some(plan.clone()),
            )
            .expect("a valid token-bound Langevin plan should start");
        assert_eq!(started_token, fixture.token);

        let message = wait_for_terminal_message(&mut runtime);
        assert_eq!(message.token(), fixture.token);
        assert_eq!(message.expected_structure_revision(), TEST_REVISION);
        let computation = expect_success(message);

        assert_eq!(computation.token(), fixture.token);
        assert_eq!(computation.expected_structure_revision(), TEST_REVISION);
        assert_eq!(computation.langevin_settings(), Some(plan.settings()));
        assert_states_match_exactly(computation.integrated_states(), &expected_states);

        let requests = backend.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            &requests[0],
            &fixture.snapshot.initial_single_point_request(),
            "the pre-step OU update is velocity-only, so F0 remains at the snapshot positions"
        );
        assert_end_request_matches_langevin_positions(&requests[1], &position_step);
        assert_eq!(&requests[1], computation.end_single_point_request());
        assert!(
            computation.diagnostics().iter().any(|diagnostic| {
                diagnostic.contains("exact O(dt/2)-VV(dt)-O(dt/2) splitting")
            }),
            "the worker must honestly diagnose the applied splitting: {:?}",
            computation.diagnostics()
        );
        assert_eq!(runtime.last_diagnostics(), computation.diagnostics());
        assert!(runtime.last_error().is_none());
    }

    #[test]
    fn langevin_end_point_request_positions_match_langevin_step_not_plain_verlet() {
        let fixture = snapshot_fixture_with_timestep(0.67);
        let plan = valid_plan(&fixture.snapshot);
        let (position_step, _) = direct_langevin_reference(&fixture.snapshot, &plan);
        let inputs = integrator_inputs(&fixture.snapshot);
        let timestep_fs = fixture.snapshot.step().timestep().as_femtoseconds();
        let initial_forces = expected_forces(&fixture.snapshot, &initial_gradients());
        let plain_positions = velocity_verlet_positions(&inputs, timestep_fs, &initial_forces)
            .expect("plain reference position integration should succeed");
        assert_ne!(
            position_step.end_positions(),
            plain_positions.as_slice(),
            "the distinctive nonzero pre-step noise must make this fixture discriminate Langevin positions from plain velocity Verlet"
        );

        let backend = Arc::new(successful_scripted_backend(Some(end_bond_matrix())));
        let mut runtime = runtime_for(Arc::clone(&backend));
        runtime
            .start_snapshot_with_langevin_plan(fixture.snapshot.clone(), TEST_REVISION, Some(plan))
            .expect("a valid token-bound Langevin plan should start");
        let computation = expect_success(wait_for_terminal_message(&mut runtime));

        let requests = backend.requests();
        assert_eq!(requests.len(), 2);
        assert_end_request_matches_langevin_positions(&requests[1], &position_step);
        assert_eq!(&requests[1], computation.end_single_point_request());

        let initial_request_positions = requests[0]
            .atoms()
            .iter()
            .map(|atom| atom.position())
            .collect::<Vec<_>>();
        let snapshot_positions = fixture
            .snapshot
            .atoms()
            .iter()
            .map(|atom| atom.position())
            .collect::<Vec<_>>();
        assert_eq!(
            initial_request_positions, snapshot_positions,
            "OU thermostatted velocities must not shift the initial force-evaluation positions"
        );

        let end_request_positions = requests[1]
            .atoms()
            .iter()
            .map(|atom| atom.position())
            .collect::<Vec<_>>();
        let plain_position_values = plain_positions
            .iter()
            .map(|position| position.position())
            .collect::<Vec<_>>();
        assert_ne!(
            end_request_positions, plain_position_values,
            "the end-point backend request must not silently use plain velocity-Verlet positions"
        );
    }

    #[test]
    fn langevin_ou_vv_ou_ordering_is_distinguishable_from_plain_or_incomplete_verlet() {
        let fixture = snapshot_fixture_with_timestep(0.81);
        let plan = valid_plan(&fixture.snapshot);
        let (position_step, expected_states) = direct_langevin_reference(&fixture.snapshot, &plan);
        let inputs = integrator_inputs(&fixture.snapshot);
        let timestep_fs = fixture.snapshot.step().timestep().as_femtoseconds();
        let initial_forces = expected_forces(&fixture.snapshot, &initial_gradients());
        let end_forces = expected_forces(&fixture.snapshot, &end_gradients());

        // Wrong reference A: plain VV(dt) starting from the unthermostatted
        // input velocities. If the end positions agree with the Langevin run,
        // the test would be unable to prove that the pre-Verlet OU half-step
        // occurred before position integration.
        let plain_positions = velocity_verlet_positions(&inputs, timestep_fs, &initial_forces)
            .expect("plain reference positions should succeed");
        let plain_states = velocity_verlet_finish(
            &inputs,
            timestep_fs,
            &initial_forces,
            &plain_positions,
            &end_forces,
        )
        .expect("plain reference finish should succeed");
        assert_ne!(
            position_step.end_positions(),
            plain_positions.as_slice(),
            "the test fixture must discriminate pre-OU-then-VV positions from plain VV positions"
        );

        // Wrong reference B: O(dt/2)-VV(dt) with the final OU half-step
        // omitted. Its positions are the correct end positions because the
        // final OU update is velocity-only, so any remaining difference in the
        // full states is necessarily in velocity and witnesses the post-Verlet
        // half-step rather than a position-phase difference.
        let verlet_without_post_ou = velocity_verlet_finish(
            position_step.pre_verlet_atoms(),
            timestep_fs,
            &initial_forces,
            position_step.end_positions(),
            &end_forces,
        )
        .expect("incomplete reference finish should succeed");
        assert!(
            verlet_without_post_ou
                .iter()
                .zip(expected_states.iter())
                .all(|(without_post, full)| without_post.position() == full.position())
        );
        assert_ne!(
            verlet_without_post_ou, expected_states,
            "the distinctive nonzero post-step noise must make omitting the final OU half-step observable"
        );

        let backend = Arc::new(successful_scripted_backend(Some(end_bond_matrix())));
        let mut runtime = runtime_for(Arc::clone(&backend));
        runtime
            .start_snapshot_with_langevin_plan(fixture.snapshot.clone(), TEST_REVISION, Some(plan))
            .expect("a valid token-bound Langevin plan should start");
        let computation = expect_success(wait_for_terminal_message(&mut runtime));

        assert_states_match_exactly(computation.integrated_states(), &expected_states);
        assert_ne!(
            computation.integrated_states(),
            plain_states.as_slice(),
            "the worker output must not be plain velocity Verlet"
        );
        assert_ne!(
            computation.integrated_states(),
            verlet_without_post_ou.as_slice(),
            "the worker output must not omit the post-Verlet OU half-step"
        );
        assert!(
            computation
                .integrated_states()
                .iter()
                .zip(verlet_without_post_ou.iter())
                .all(|(actual, without_post)| actual.position() == without_post.position()),
            "the post-step OU update must remain velocity-only and preserve VV end positions"
        );
        assert!(
            computation
                .integrated_states()
                .iter()
                .zip(verlet_without_post_ou.iter())
                .any(|(actual, without_post)| actual.velocity() != without_post.velocity()),
            "at least one velocity must change when the post-step OU update is applied"
        );
        assert!(
            computation
                .integrated_states()
                .iter()
                .zip(plain_states.iter())
                .any(|(actual, plain)| actual.velocity() != plain.velocity()),
            "at least one velocity must differ from plain velocity Verlet"
        );
    }

    #[test]
    fn langevin_plan_token_mismatch_fails_fast_before_any_backend_call() {
        let mut fixture = snapshot_fixture();
        let original_snapshot = fixture.snapshot.clone();
        let original_token = original_snapshot.token();
        let wrong_token = remint_snapshot_with_fresh_token(&mut fixture);
        let plan = LangevinStepPlan::new(
            wrong_token,
            test_langevin_settings(),
            test_noise(&original_snapshot),
            thermostat_inputs_for_snapshot(&original_snapshot),
        );

        assert_invalid_plan_fails_fast_before_backend(&original_snapshot, plan, move |error| {
            match error {
                LangevinPlanValidationError::TokenMismatch {
                    plan_token,
                    snapshot_token,
                } => {
                    assert_eq!(*plan_token, wrong_token);
                    assert_eq!(*snapshot_token, original_token);
                }
                other => panic!("expected Langevin token mismatch, got {other}"),
            }
        });
    }

    #[test]
    fn langevin_noise_count_mismatch_fails_fast_before_any_backend_call() {
        for actual_count in [1_usize, 3] {
            let fixture = snapshot_fixture();
            let valid_count = fixture.snapshot.atoms().len();
            let mut noise = test_noise(&fixture.snapshot);
            if actual_count < noise.len() {
                noise.truncate(actual_count);
            }
            while noise.len() < actual_count {
                noise.push(KeyedLangevinNoise::new(
                    unknown_atom_id(&fixture.snapshot),
                    [0.0; 3],
                    [0.0; 3],
                ));
            }
            assert_eq!(noise.len(), actual_count);
            let plan = valid_plan_with_noise(&fixture.snapshot, noise);

            assert_invalid_plan_fails_fast_before_backend(&fixture.snapshot, plan, move |error| {
                match error {
                    LangevinPlanValidationError::NoiseCountMismatch { expected, actual } => {
                        assert_eq!(*expected, valid_count);
                        assert_eq!(*actual, actual_count);
                    }
                    other => panic!("expected Langevin noise count mismatch, got {other}"),
                }
            });
        }
    }

    #[test]
    fn langevin_noise_wrong_atom_ids_fail_fast_before_any_backend_call() {
        let fixture = snapshot_fixture();
        let mut noise = test_noise(&fixture.snapshot);
        let duplicate_id = noise[0].atom_id();
        let replacement = noise[1];
        noise[1] = KeyedLangevinNoise::new(
            duplicate_id,
            replacement.pre_step_standard_normal(),
            replacement.post_step_standard_normal(),
        );
        let duplicate_plan = valid_plan_with_noise(&fixture.snapshot, noise);
        assert_invalid_plan_fails_fast_before_backend(
            &fixture.snapshot,
            duplicate_plan,
            move |error| match error {
                LangevinPlanValidationError::DuplicateNoiseAtomId { atom_id } => {
                    assert_eq!(*atom_id, duplicate_id);
                }
                other => panic!("expected duplicate Langevin noise atom ID, got {other}"),
            },
        );

        let fixture = snapshot_fixture();
        let mut noise = test_noise(&fixture.snapshot);
        let unknown_id = unknown_atom_id(&fixture.snapshot);
        let replacement = noise[1];
        noise[1] = KeyedLangevinNoise::new(
            unknown_id,
            replacement.pre_step_standard_normal(),
            replacement.post_step_standard_normal(),
        );
        let unexpected_plan = valid_plan_with_noise(&fixture.snapshot, noise);
        assert_invalid_plan_fails_fast_before_backend(
            &fixture.snapshot,
            unexpected_plan,
            move |error| match error {
                LangevinPlanValidationError::UnexpectedNoiseAtomId { atom_id } => {
                    assert_eq!(*atom_id, unknown_id);
                }
                other => panic!("expected unexpected Langevin noise atom ID, got {other}"),
            },
        );
    }

    #[test]
    fn nonfinite_langevin_noise_fails_fast_before_any_backend_call() {
        for (phase, component_index, bad_value) in [
            (LangevinNoisePhase::PreStep, 1_usize, f64::NAN),
            (LangevinNoisePhase::PostStep, 2_usize, f64::INFINITY),
        ] {
            let fixture = snapshot_fixture();
            let mut noise = test_noise(&fixture.snapshot);
            let original = noise[0];
            let atom_id = original.atom_id();
            let mut pre = original.pre_step_standard_normal();
            let mut post = original.post_step_standard_normal();
            match phase {
                LangevinNoisePhase::PreStep => pre[component_index] = bad_value,
                LangevinNoisePhase::PostStep => post[component_index] = bad_value,
            }
            noise[0] = KeyedLangevinNoise::new(atom_id, pre, post);
            let plan = valid_plan_with_noise(&fixture.snapshot, noise);

            assert_invalid_plan_fails_fast_before_backend(&fixture.snapshot, plan, move |error| {
                match error {
                    LangevinPlanValidationError::NonFiniteNoiseComponent {
                        atom_id: error_atom_id,
                        phase: error_phase,
                        component_index: error_component_index,
                        value: error_value,
                    } => {
                        assert_eq!(*error_atom_id, atom_id);
                        assert_eq!(*error_phase, phase);
                        assert_eq!(*error_component_index, component_index);
                        if bad_value.is_nan() {
                            assert!(
                                error_value.is_nan(),
                                "the rejected NaN component must be reported as NaN"
                            );
                        } else {
                            assert_eq!(*error_value, bad_value);
                        }
                    }
                    other => panic!("expected non-finite Langevin noise rejection, got {other}"),
                }
            });
        }
    }

    #[test]
    fn langevin_expectation_count_or_wrong_atom_ids_fail_fast_before_any_backend_call() {
        for actual_count in [1_usize, 3] {
            let fixture = snapshot_fixture();
            let valid_count = fixture.snapshot.atoms().len();
            let mut expectation = thermostat_inputs_for_snapshot(&fixture.snapshot);
            if actual_count < expectation.len() {
                expectation.truncate(actual_count);
            }
            while expectation.len() < actual_count {
                expectation.push(expectation[0]);
            }
            assert_eq!(expectation.len(), actual_count);
            let plan = valid_plan_with_expectation(&fixture.snapshot, expectation);

            assert_invalid_plan_fails_fast_before_backend(&fixture.snapshot, plan, move |error| {
                match error {
                    LangevinPlanValidationError::ExpectationCountMismatch { expected, actual } => {
                        assert_eq!(*expected, valid_count);
                        assert_eq!(*actual, actual_count);
                    }
                    other => panic!("expected thermostat expectation count mismatch, got {other}"),
                }
            });
        }

        let fixture = snapshot_fixture();
        let mut expectation = thermostat_inputs_for_snapshot(&fixture.snapshot);
        let duplicate_id = expectation[0].atom_id();
        let replacement = expectation[1];
        expectation[1] = ThermostatAtomInput::from_raw_parts(
            duplicate_id,
            replacement.velocity(),
            replacement.mass_atomic_mass_units(),
        );
        let duplicate_plan = valid_plan_with_expectation(&fixture.snapshot, expectation);
        assert_invalid_plan_fails_fast_before_backend(
            &fixture.snapshot,
            duplicate_plan,
            move |error| match error {
                LangevinPlanValidationError::DuplicateExpectationAtomId { atom_id } => {
                    assert_eq!(*atom_id, duplicate_id);
                }
                other => panic!("expected duplicate thermostat expectation atom ID, got {other}"),
            },
        );

        let fixture = snapshot_fixture();
        let mut expectation = thermostat_inputs_for_snapshot(&fixture.snapshot);
        let unknown_id = unknown_atom_id(&fixture.snapshot);
        let replacement = expectation[1];
        expectation[1] = ThermostatAtomInput::from_raw_parts(
            unknown_id,
            replacement.velocity(),
            replacement.mass_atomic_mass_units(),
        );
        let unexpected_plan = valid_plan_with_expectation(&fixture.snapshot, expectation);
        assert_invalid_plan_fails_fast_before_backend(
            &fixture.snapshot,
            unexpected_plan,
            move |error| match error {
                LangevinPlanValidationError::UnexpectedExpectationAtomId { atom_id } => {
                    assert_eq!(*atom_id, unknown_id);
                }
                other => panic!("expected unexpected thermostat expectation atom ID, got {other}"),
            },
        );
    }

    #[test]
    fn langevin_expectation_velocity_or_mass_mismatch_fails_fast_before_any_backend_call() {
        for mismatch_velocity in [true, false] {
            let fixture = snapshot_fixture();
            let mut expectation = thermostat_inputs_for_snapshot(&fixture.snapshot);
            let original_record = expectation[0];
            let wrong_record = if mismatch_velocity {
                let wrong_velocity = Velocity::new(0.031, -0.027, 0.049)
                    .expect("the wrong-record test velocity is finite");
                ThermostatAtomInput::from_raw_parts(
                    original_record.atom_id(),
                    wrong_velocity,
                    original_record.mass_atomic_mass_units(),
                )
            } else {
                ThermostatAtomInput::from_raw_parts(
                    original_record.atom_id(),
                    original_record.velocity(),
                    original_record.mass_atomic_mass_units() + 0.25,
                )
            };
            assert_ne!(wrong_record, original_record);
            expectation[0] = wrong_record;
            let plan = valid_plan_with_expectation(&fixture.snapshot, expectation);

            assert_invalid_plan_fails_fast_before_backend(&fixture.snapshot, plan, move |error| {
                match error {
                    LangevinPlanValidationError::ExpectationMismatch {
                        atom_id,
                        expected,
                        actual,
                    } => {
                        assert_eq!(*atom_id, original_record.atom_id());
                        assert_eq!(*expected, wrong_record);
                        assert_eq!(*actual, original_record);
                    }
                    other => panic!("expected exact thermostat input mismatch, got {other}"),
                }
            });
        }
    }

    #[test]
    fn zero_atom_plan_validation_is_exact_and_empty_noise_sampling_consumes_no_randomness() {
        let fixture = snapshot_fixture();
        let settings = test_langevin_settings();
        let empty_plan = LangevinStepPlan::new(fixture.token, settings, Vec::new(), Vec::new());
        validate_langevin_plan_against_inputs(&empty_plan, fixture.token, &[])
            .expect("zero atoms require exactly zero noise and zero expectation records");

        let mut rng = Xoshiro256StarStar::seed_from_u64(0x5eed);
        let state_before_empty_sample = rng.state();
        let empty_noise =
            sample_langevin_noise(&[], &mut rng).expect("empty keyed noise sampling is valid");
        assert!(empty_noise.is_empty());
        assert_eq!(
            rng.state(),
            state_before_empty_sample,
            "zero atoms consume zero random draws"
        );

        // The same count discipline applies before randomness is consumed:
        // duplicate IDs are rejected without advancing the generator. This is
        // parent-side evidence for the worker contract that noise ownership is
        // exact rather than implicit.
        let atom_id = fixture.snapshot.atoms()[0].atom_id();
        let state_before_duplicate_sample = rng.state();
        let duplicate_error = sample_langevin_noise(&[atom_id, atom_id], &mut rng)
            .expect_err("duplicate atom IDs must be rejected before sampling");
        match duplicate_error {
            OrnsteinUhlenbeckError::DuplicateInputAtomId {
                atom_id: rejected_id,
            } => assert_eq!(rejected_id, atom_id),
            other => panic!("expected duplicate input atom ID rejection, got {other}"),
        }
        assert_eq!(rng.state(), state_before_duplicate_sample);

        // Zero is exact in both directions. Supplying one noise record or one
        // expectation record for zero thermostat inputs is a count mismatch,
        // not a harmless extra input.
        let noise_record = test_noise(&fixture.snapshot)[0];
        let noisy_zero_plan =
            LangevinStepPlan::new(fixture.token, settings, vec![noise_record], Vec::new());
        match validate_langevin_plan_against_inputs(&noisy_zero_plan, fixture.token, &[]) {
            Err(LangevinPlanValidationError::NoiseCountMismatch { expected, actual }) => {
                assert_eq!(expected, 0);
                assert_eq!(actual, 1);
            }
            other => panic!("expected zero-input noise count mismatch, got {other:?}"),
        }

        let expectation_record = thermostat_inputs_for_snapshot(&fixture.snapshot)[0];
        let expectation_zero_plan = LangevinStepPlan::new(
            fixture.token,
            settings,
            Vec::new(),
            vec![expectation_record],
        );
        match validate_langevin_plan_against_inputs(&expectation_zero_plan, fixture.token, &[]) {
            Err(LangevinPlanValidationError::ExpectationCountMismatch { expected, actual }) => {
                assert_eq!(expected, 0);
                assert_eq!(actual, 1);
            }
            other => panic!("expected zero-input expectation count mismatch, got {other:?}"),
        }
    }

    #[test]
    fn zero_valued_noise_is_valid_input_and_not_confused_with_missing_noise() {
        let fixture = snapshot_fixture_with_timestep(0.59);
        let zero_noise = fixture
            .snapshot
            .atoms()
            .iter()
            .map(|atom| KeyedLangevinNoise::new(atom.atom_id(), [0.0; 3], [0.0; 3]))
            .collect::<Vec<_>>();
        let plan = valid_plan_with_noise(&fixture.snapshot, zero_noise);
        let plan_before = plan.clone();
        validate_langevin_plan_for_snapshot(&plan, &fixture.snapshot)
            .expect("zero-valued finite noise components are valid keyed noise");

        let (_, expected_states) = direct_langevin_reference(&fixture.snapshot, &plan);
        let backend = successful_scripted_backend(Some(end_bond_matrix()));
        let cancel = AtomicBool::new(false);
        let computation =
            compute_directly_with_plan(&backend, &fixture.snapshot, Some(&plan), &cancel).expect(
                "zero-valued noise should produce a successful deterministic Langevin step",
            );

        assert_eq!(computation.langevin_settings(), Some(plan.settings()));
        assert_states_match_exactly(computation.integrated_states(), &expected_states);
        assert_eq!(backend.call_count(), 2);
        assert_eq!(
            plan, plan_before,
            "a successful zero-noise step must not mutate the borrowed immutable plan"
        );
    }

    #[test]
    fn cancelled_langevin_steps_leave_plan_noise_and_expectations_exactly_unchanged() {
        let fixture = snapshot_fixture_with_timestep(0.71);
        let plan = valid_plan(&fixture.snapshot);
        let plan_before = plan.clone();

        // Cancellation already active at entry takes the initial checkpoint:
        // the plan is neither validated nor consumed, but most importantly it
        // is not mutated or reinterpreted as a plain-Verlet input.
        let backend = ScriptedBackend::new(Vec::new());
        let pre_cancelled = AtomicBool::new(true);
        let error =
            compute_directly_with_plan(&backend, &fixture.snapshot, Some(&plan), &pre_cancelled)
                .expect_err("a pre-cancelled Langevin step must stop at the initial checkpoint");
        match error {
            VerletStepError::Cancelled { phase } => {
                assert_eq!(phase, VerletPhase::InitialSinglePoint)
            }
            other => panic!("expected initial cancellation, got {other}"),
        }
        assert_eq!(backend.call_count(), 0);
        assert_eq!(plan, plan_before);
        assert_eq!(plan.noise(), plan_before.noise());
        assert_eq!(
            plan.expected_thermostat_inputs(),
            plan_before.expected_thermostat_inputs()
        );

        // Cancellation after the noise-dependent end positions have been
        // constructed but before F1 exercises a mid-step abandoned attempt.
        // The borrowed plan and every noise component remain exactly intact.
        let backend = ScriptedBackend::new(vec![
            ScriptedCall::Respond(Ok(scripted_initial_output())),
            ScriptedCall::Respond(Ok(scripted_end_output(Some(end_bond_matrix())))),
        ]);
        let cancel = Arc::new(AtomicBool::new(false));
        let phase = fresh_phase();
        let descriptor = test_descriptor();
        let hook_cancel = Arc::clone(&cancel);
        let error = compute_verlet_step_with_position_hook(
            &backend,
            &descriptor,
            &fixture.snapshot,
            TEST_REVISION,
            Some(&plan),
            cancel.as_ref(),
            &phase,
            move || hook_cancel.store(true, Ordering::SeqCst),
        )
        .expect_err("cancellation after position integration must stop before F1");
        match error {
            VerletStepError::Cancelled { phase } => {
                assert_eq!(phase, VerletPhase::EndSinglePoint)
            }
            other => panic!("expected end-single-point cancellation, got {other}"),
        }
        assert_eq!(backend.call_count(), 1);
        assert_eq!(plan, plan_before);
        assert_eq!(plan.noise(), plan_before.noise());
        assert_eq!(
            plan.expected_thermostat_inputs(),
            plan_before.expected_thermostat_inputs()
        );
    }

    #[test]
    fn failed_langevin_step_after_noise_dependent_positions_leaves_plan_exactly_unchanged() {
        let fixture = snapshot_fixture_with_timestep(0.79);
        let plan = valid_plan(&fixture.snapshot);
        let plan_before = plan.clone();
        let (position_step, _) = direct_langevin_reference(&fixture.snapshot, &plan);
        let backend = ScriptedBackend::new(vec![
            ScriptedCall::Respond(Ok(scripted_initial_output())),
            ScriptedCall::Respond(Ok(scripted_output(end_gradients(), false, None))),
        ]);
        let cancel = AtomicBool::new(false);

        let error = compute_directly_with_plan(&backend, &fixture.snapshot, Some(&plan), &cancel)
            .expect_err("end-point non-convergence must fail the Langevin step");
        match error {
            VerletStepError::NonConverged { phase, .. } => {
                assert_eq!(phase, VerletPhase::EndSinglePoint)
            }
            other => panic!("expected end-point non-convergence, got {other}"),
        }

        let requests = backend.requests();
        assert_eq!(requests.len(), 2);
        assert_end_request_matches_langevin_positions(&requests[1], &position_step);
        assert_eq!(plan, plan_before);
        assert_eq!(plan.noise(), plan_before.noise());
        assert_eq!(plan.settings(), plan_before.settings());
        assert_eq!(plan.token(), plan_before.token());
        assert_eq!(
            plan.expected_thermostat_inputs(),
            plan_before.expected_thermostat_inputs()
        );
    }

    #[test]
    fn phase_display_labels_are_stable() {
        assert_eq!(
            VerletPhase::InitialSinglePoint.to_string(),
            "initial single point"
        );
        assert_eq!(
            VerletPhase::PositionIntegration.to_string(),
            "position integration"
        );
        assert_eq!(VerletPhase::EndSinglePoint.to_string(), "end single point");
        assert_eq!(
            VerletPhase::VelocityIntegration.to_string(),
            "velocity integration"
        );
        assert_eq!(VerletPhase::Completion.to_string(), "completion");
    }

    #[test]
    fn successful_step_uses_ordered_requests_at_exact_initial_and_end_positions() {
        let fixture = snapshot_fixture();
        let initial_request = fixture.snapshot.initial_single_point_request();
        let backend = Arc::new(successful_scripted_backend(Some(end_bond_matrix())));
        let mut runtime = runtime_for(Arc::clone(&backend));
        let started_token = runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION)
            .expect("step should start");
        assert_eq!(started_token, fixture.token);

        let message = wait_for_terminal_message(&mut runtime);
        assert_eq!(message.token(), fixture.token);
        assert_eq!(message.expected_structure_revision(), TEST_REVISION);
        let computation = expect_success(message);

        let requests = backend.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(&requests[0], &initial_request);
        assert_eq!(&requests[1], computation.end_single_point_request());

        // Derive expected end positions through the real public position-phase
        // integrator API; `IntegratedPosition` construction is deliberately
        // private outside the integrator module.
        let initial_forces = expected_forces(&fixture.snapshot, &initial_gradients());
        let inputs = integrator_inputs(&fixture.snapshot);
        let end_positions = velocity_verlet_positions(
            &inputs,
            fixture.snapshot.step().timestep().as_femtoseconds(),
            &initial_forces,
        )
        .expect("direct position integration should succeed");

        for (index, snapshot_atom) in fixture.snapshot.atoms().iter().enumerate() {
            let initial_atom = &requests[0].atoms()[index];
            assert_eq!(initial_atom.atom_id(), snapshot_atom.atom_id());
            assert_eq!(initial_atom.atomic_number(), snapshot_atom.atomic_number());
            assert_eq!(
                initial_atom.element_symbol(),
                snapshot_atom.geometry().element_symbol()
            );
            assert_eq!(initial_atom.position(), snapshot_atom.position());

            let end_atom = &requests[1].atoms()[index];
            assert_eq!(end_atom.atom_id(), snapshot_atom.atom_id());
            assert_eq!(end_atom.atomic_number(), snapshot_atom.atomic_number());
            assert_eq!(
                end_atom.element_symbol(),
                snapshot_atom.geometry().element_symbol()
            );
            assert_eq!(end_atom.position(), end_positions[index].position());
        }
        assert_eq!(
            requests[0].total_charge_e(),
            fixture.snapshot.total_charge_e()
        );
        assert_eq!(requests[0].multiplicity(), fixture.snapshot.multiplicity());
        assert_eq!(
            requests[1].total_charge_e(),
            fixture.snapshot.total_charge_e()
        );
        assert_eq!(requests[1].multiplicity(), fixture.snapshot.multiplicity());

        assert_eq!(computation.initial_output(), &scripted_initial_output());
        assert_eq!(
            computation.end_output(),
            &scripted_end_output(Some(end_bond_matrix()))
        );
        assert!(
            computation.timings().total_elapsed()
                >= computation.timings().initial_single_point_elapsed()
        );
        assert!(
            computation.timings().total_elapsed()
                >= computation.timings().end_single_point_elapsed()
        );
    }

    #[test]
    fn successful_step_matches_direct_integrator_and_uses_end_forces() {
        let (fixture, computation, _backend, _runtime) =
            successful_computation(Some(end_bond_matrix()));

        let initial_forces = expected_forces(&fixture.snapshot, &initial_gradients());
        let end_forces = expected_forces(&fixture.snapshot, &end_gradients());
        let inputs = integrator_inputs(&fixture.snapshot);
        let timestep_fs = fixture.snapshot.step().timestep().as_femtoseconds();
        let end_positions = velocity_verlet_positions(&inputs, timestep_fs, &initial_forces)
            .expect("direct position integration should succeed");
        let expected_states = velocity_verlet_finish(
            &inputs,
            timestep_fs,
            &initial_forces,
            &end_positions,
            &end_forces,
        )
        .expect("direct finish integration should succeed");

        assert_eq!(computation.initial_forces(), initial_forces.as_slice());
        assert_eq!(computation.end_forces(), end_forces.as_slice());
        assert_eq!(computation.integrated_states(), expected_states.as_slice());

        // Repeating the finish with F0 as the end force must differ: the worker
        // genuinely used F1 rather than performing a constant-force Euler-style
        // velocity update.
        let wrong_states = velocity_verlet_finish(
            &inputs,
            timestep_fs,
            &initial_forces,
            &end_positions,
            &initial_forces,
        )
        .expect("constant-force comparison integration should succeed");
        assert_ne!(computation.integrated_states(), wrong_states.as_slice());

        for (index, snapshot_atom) in fixture.snapshot.atoms().iter().enumerate() {
            assert_eq!(
                computation.end_forces()[index].atom_id(),
                snapshot_atom.atom_id()
            );
            assert_eq!(
                computation.validated_end_forces().as_slice()[index],
                computation.end_forces()[index].force_ev_per_angstrom()
            );
        }
    }

    #[test]
    fn missing_end_bond_order_evidence_is_successful_but_diagnosed_as_stale_connectivity() {
        let (_fixture, computation, _backend, runtime) = successful_computation(None);

        assert!(computation.end_output().bond_order_matrix().is_none());
        assert!(
            computation
                .diagnostics()
                .iter()
                .any(|diagnostic| diagnostic == MISSING_END_BOND_ORDER_EVIDENCE_DIAGNOSTIC)
        );
        assert_eq!(runtime.last_diagnostics(), computation.diagnostics());
        assert!(runtime.last_error().is_none());
        assert_eq!(
            runtime
                .last_provenance()
                .map(BackendDescriptor::method_name),
            Some("scripted-test-method")
        );
    }

    #[test]
    fn reaped_cancelled_terminal_is_returned_but_preserves_prior_genuine_failure_evidence() {
        let mut fixture = snapshot_fixture();
        let backend = Arc::new(ScriptedBackend::new(vec![
            ScriptedCall::Respond(Ok(scripted_output(initial_gradients(), false, None))),
            ScriptedCall::Respond(Ok(scripted_initial_output())),
            ScriptedCall::Respond(Ok(scripted_end_output(Some(end_bond_matrix())))),
        ]));
        let mut runtime = runtime_for(Arc::clone(&backend));

        // Observe a genuine uncancelled failure first. The worker body and
        // terminal message are real; only the already-finished OS-thread handle
        // is represented deterministically by the test seam.
        let genuine_cancel = Arc::new(AtomicBool::new(false));
        install_finished_test_worker(
            &mut runtime,
            fixture.token,
            TEST_REVISION,
            Arc::clone(&genuine_cancel),
        );
        run_scripted_worker_into_runtime(
            &runtime,
            &backend,
            fixture.snapshot.clone(),
            TEST_REVISION,
            genuine_cancel,
            || {},
        );
        let genuine_message = runtime
            .poll_message()
            .expect("the genuine terminal message must be returned");
        assert_eq!(genuine_message.token(), fixture.token);
        let genuine_failure = expect_failure(genuine_message);
        assert!(matches!(
            genuine_failure,
            VerletStepError::NonConverged {
                phase: VerletPhase::InitialSinglePoint,
                ..
            }
        ));
        let genuine_error = runtime
            .last_error()
            .expect("a genuine non-convergence must populate last_error")
            .to_owned();
        let genuine_diagnostics = runtime.last_diagnostics().to_vec();
        let genuine_provenance = runtime
            .last_provenance()
            .cloned()
            .expect("a genuine non-convergence must populate provenance");
        assert_eq!(genuine_diagnostics, vec![genuine_error.clone()]);

        // A later worker completes its scientific work but is cancellation
        // requested at the final checkpoint, exactly like a winding-down stale
        // worker. Its tokened terminal message must remain observable while its
        // lifecycle outcome must not overwrite the genuine evidence above.
        let stale_token = remint_snapshot_with_fresh_token(&mut fixture);
        let stale_snapshot = fixture.snapshot.clone();
        let stale_cancel = Arc::new(AtomicBool::new(false));
        install_finished_test_worker(
            &mut runtime,
            stale_token,
            TEST_REVISION + 1,
            Arc::clone(&stale_cancel),
        );
        let hook_cancel = Arc::clone(&stale_cancel);
        run_scripted_worker_into_runtime(
            &runtime,
            &backend,
            stale_snapshot,
            TEST_REVISION + 1,
            stale_cancel,
            move || hook_cancel.store(true, Ordering::SeqCst),
        );

        // Reproduce the dangerous ordering explicitly: the finished handle is
        // reaped (and would historically lose its cancellation bit on drop)
        // before its already queued terminal channel message is observed.
        runtime.reap_finished_worker();
        assert!(lock_unpoisoned(&runtime.worker_state).worker.is_none());

        let drained = runtime.drain_messages();
        assert_eq!(drained.len(), 1, "the stale terminal must not be dropped");
        let stale_message = drained.into_iter().next().expect("length was checked");
        assert_eq!(stale_message.token(), stale_token);
        assert_eq!(
            stale_message.expected_structure_revision(),
            TEST_REVISION + 1
        );
        assert!(expect_failure(stale_message).is_cancellation());

        assert_eq!(runtime.last_error(), Some(genuine_error.as_str()));
        assert_eq!(runtime.last_diagnostics(), genuine_diagnostics.as_slice());
        assert_eq!(runtime.last_provenance(), Some(&genuine_provenance));
        assert!(
            lock_unpoisoned(&runtime.worker_state)
                .reaped_worker_attributions
                .is_empty(),
            "observing the tokened terminal must consume its retained attribution"
        );
    }

    #[test]
    fn cancellation_requested_backend_failure_is_not_scientific_evidence_even_after_completion() {
        let mut fixture = snapshot_fixture();
        let backend = Arc::new(ScriptedBackend::new(vec![
            ScriptedCall::Respond(Ok(scripted_initial_output())),
            ScriptedCall::Respond(Ok(scripted_end_output(None))),
            ScriptedCall::Respond(Ok(scripted_initial_output())),
            ScriptedCall::Respond(Ok(scripted_output(end_gradients(), false, None))),
        ]));
        let mut runtime = runtime_for(Arc::clone(&backend));

        // Start with genuine successful evidence whose diagnostic is worth
        // preserving: missing end bond-order evidence means connectivity stays
        // stale rather than being silently refreshed.
        let genuine_cancel = Arc::new(AtomicBool::new(false));
        install_finished_test_worker(
            &mut runtime,
            fixture.token,
            TEST_REVISION,
            Arc::clone(&genuine_cancel),
        );
        run_scripted_worker_into_runtime(
            &runtime,
            &backend,
            fixture.snapshot.clone(),
            TEST_REVISION,
            genuine_cancel,
            || {},
        );
        let genuine_message = runtime
            .poll_message()
            .expect("the genuine success must be returned");
        let genuine_computation = expect_success(genuine_message);
        assert!(
            genuine_computation
                .diagnostics()
                .iter()
                .any(|diagnostic| diagnostic == MISSING_END_BOND_ORDER_EVIDENCE_DIAGNOSTIC)
        );
        let genuine_diagnostics = runtime.last_diagnostics().to_vec();
        let genuine_provenance = runtime.last_provenance().cloned();
        assert!(runtime.last_error().is_none());
        assert!(!genuine_diagnostics.is_empty());
        assert!(genuine_provenance.is_some());

        // The stale worker computes a real non-convergence failure, but
        // cancellation is requested before terminal send. Because the result
        // was already an error it remains a non-cancellation message; even so,
        // its cancellation-requested attribution means it is not fresh
        // scientific evidence and cannot replace the genuine success state.
        let stale_token = remint_snapshot_with_fresh_token(&mut fixture);
        let stale_snapshot = fixture.snapshot.clone();
        let stale_cancel = Arc::new(AtomicBool::new(false));
        install_finished_test_worker(
            &mut runtime,
            stale_token,
            TEST_REVISION + 1,
            Arc::clone(&stale_cancel),
        );
        let hook_cancel = Arc::clone(&stale_cancel);
        run_scripted_worker_into_runtime(
            &runtime,
            &backend,
            stale_snapshot,
            TEST_REVISION + 1,
            stale_cancel,
            move || hook_cancel.store(true, Ordering::SeqCst),
        );

        let stale_message = runtime
            .poll_message()
            .expect("the stale failure must still be returned");
        assert_eq!(stale_message.token(), stale_token);
        let stale_error = expect_failure(stale_message);
        assert!(matches!(
            stale_error,
            VerletStepError::NonConverged {
                phase: VerletPhase::EndSinglePoint,
                ..
            }
        ));
        assert!(runtime.last_error().is_none());
        assert_eq!(runtime.last_diagnostics(), genuine_diagnostics.as_slice());
        assert_eq!(runtime.last_provenance(), genuine_provenance.as_ref());
        assert!(lock_unpoisoned(&runtime.worker_state).worker.is_none());
    }

    #[test]
    fn unrequested_cancellation_outcome_remains_explicitly_neutral() {
        let fixture = snapshot_fixture();
        let backend = Arc::new(ScriptedBackend::new(vec![ScriptedCall::Respond(Err(
            BackendError::Cancelled,
        ))]));
        let mut runtime = runtime_for(Arc::clone(&backend));
        let cancel = Arc::new(AtomicBool::new(false));
        install_finished_test_worker(
            &mut runtime,
            fixture.token,
            TEST_REVISION,
            Arc::clone(&cancel),
        );
        run_scripted_worker_into_runtime(
            &runtime,
            &backend,
            fixture.snapshot.clone(),
            TEST_REVISION,
            cancel,
            || {},
        );

        let message = runtime
            .poll_message()
            .expect("the cancellation outcome must be returned");
        assert_eq!(message.token(), fixture.token);
        assert!(expect_failure(message).is_cancellation());
        assert!(runtime.last_error().is_none());
        assert!(
            runtime
                .last_diagnostics()
                .iter()
                .any(|line| line.contains("cooperatively cancelled"))
        );
        assert_eq!(
            runtime
                .last_provenance()
                .map(BackendDescriptor::method_name),
            Some("scripted-test-method")
        );
    }

    #[test]
    fn cancellation_before_initial_single_point_skips_backend_and_is_not_scientific_failure() {
        let fixture = snapshot_fixture();
        let backend = ScriptedBackend::new(Vec::new());
        let cancel = AtomicBool::new(true);

        let error = compute_directly(&backend, &fixture.snapshot, &cancel)
            .expect_err("pre-cancelled step must not run");

        assert!(error.is_cancellation());
        match error {
            VerletStepError::Cancelled { phase } => {
                assert_eq!(phase, VerletPhase::InitialSinglePoint)
            }
            other => panic!("expected cancellation, got {other}"),
        }
        assert_eq!(backend.call_count(), 0);
    }

    #[test]
    fn cancellation_after_initial_single_point_stops_before_position_integration() {
        let fixture = snapshot_fixture();
        let backend = ScriptedBackend::new(vec![
            ScriptedCall::Respond(Ok(scripted_initial_output())),
            ScriptedCall::Respond(Ok(scripted_end_output(Some(end_bond_matrix())))),
        ]);
        let cancel = Arc::new(AtomicBool::new(false));
        backend.cancel_on_call(1, Arc::clone(&cancel));

        let error = compute_directly(&backend, &fixture.snapshot, cancel.as_ref())
            .expect_err("cancellation after F0 must stop the step");

        match error {
            VerletStepError::Cancelled { phase } => {
                assert_eq!(phase, VerletPhase::PositionIntegration)
            }
            other => panic!("expected cancellation, got {other}"),
        }
        assert_eq!(backend.call_count(), 1);
        assert_eq!(backend.cancel_seen_at_entry(), vec![false]);
    }

    #[test]
    fn cancellation_after_positions_are_ready_stops_before_end_single_point() {
        let fixture = snapshot_fixture();
        let backend = ScriptedBackend::new(vec![
            ScriptedCall::Respond(Ok(scripted_initial_output())),
            ScriptedCall::Respond(Ok(scripted_end_output(Some(end_bond_matrix())))),
        ]);
        let cancel = Arc::new(AtomicBool::new(false));
        let phase = fresh_phase();
        let descriptor = test_descriptor();
        let hook_cancel = Arc::clone(&cancel);

        let error = compute_verlet_step_with_position_hook(
            &backend,
            &descriptor,
            &fixture.snapshot,
            TEST_REVISION,
            None,
            cancel.as_ref(),
            &phase,
            move || hook_cancel.store(true, Ordering::SeqCst),
        )
        .expect_err("cancellation before F1 must stop the step");

        match error {
            VerletStepError::Cancelled { phase } => {
                assert_eq!(phase, VerletPhase::EndSinglePoint)
            }
            other => panic!("expected cancellation, got {other}"),
        }
        assert_eq!(backend.call_count(), 1);
    }

    #[test]
    fn cancellation_after_end_single_point_stops_before_velocity_finish() {
        let fixture = snapshot_fixture();
        let backend = ScriptedBackend::new(vec![
            ScriptedCall::Respond(Ok(scripted_initial_output())),
            ScriptedCall::Respond(Ok(scripted_end_output(Some(end_bond_matrix())))),
        ]);
        let cancel = Arc::new(AtomicBool::new(false));
        backend.cancel_on_call(2, Arc::clone(&cancel));

        let error = compute_directly(&backend, &fixture.snapshot, cancel.as_ref())
            .expect_err("cancellation after F1 must stop before finish");

        match error {
            VerletStepError::Cancelled { phase } => {
                assert_eq!(phase, VerletPhase::VelocityIntegration)
            }
            other => panic!("expected cancellation, got {other}"),
        }
        assert_eq!(backend.call_count(), 2);
    }

    #[test]
    fn cancellation_before_terminal_send_turns_completed_work_into_cancellation() {
        let fixture = snapshot_fixture();
        let backend = Arc::new(successful_scripted_backend(Some(end_bond_matrix())));
        let backend_trait: Arc<dyn QuantumBackend> = backend;
        let cancel = Arc::new(AtomicBool::new(false));
        let phase = Arc::new(AtomicU8::new(
            VerletPhase::InitialSinglePoint.atomic_value(),
        ));
        let (sender, receiver) = mpsc::channel();
        let input = VerletWorkerInput {
            backend: backend_trait,
            backend_descriptor: test_descriptor(),
            snapshot: fixture.snapshot.clone(),
            expected_structure_revision: TEST_REVISION,
            langevin_plan: None,
            sender,
            cancel: Arc::clone(&cancel),
            phase,
        };
        let hook_cancel = Arc::clone(&cancel);

        run_verlet_worker_with_send_hook(input, move || {
            hook_cancel.store(true, Ordering::SeqCst);
        });

        let message = receiver
            .recv_timeout(Duration::from_secs(1))
            .expect("worker should send a terminal cancellation message");
        assert_eq!(message.token(), fixture.token);
        assert_eq!(message.expected_structure_revision(), TEST_REVISION);
        let error = expect_failure(message);
        match error {
            VerletStepError::Cancelled { phase } => assert_eq!(phase, VerletPhase::Completion),
            other => panic!("expected completion cancellation, got {other}"),
        }
    }

    #[test]
    fn cancellation_after_physical_completion_before_terminal_observation_is_accepted_and_rewrites_success()
     {
        let fixture = snapshot_fixture();
        let backend = Arc::new(successful_scripted_backend(Some(end_bond_matrix())));
        let mut runtime = runtime_for(Arc::clone(&backend));
        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION)
            .expect("step should start");

        // Do not poll here: polling would observe/classify the terminal. Waiting
        // only on physical-thread state puts the test deterministically in the
        // window where the success is already queued but still unobserved.
        wait_for_worker_thread_idle(&runtime);
        assert!(
            runtime.has_active_step(),
            "physical completion alone must not end logical pre-observation activity"
        );
        assert!(
            runtime.cancel_active_token(fixture.token),
            "exact-token cancellation must remain acceptable after physical completion but before terminal observation"
        );

        let message = runtime
            .poll_message()
            .expect("the queued terminal must still be returned for token-exact handling");
        assert_eq!(message.token(), fixture.token);
        let error = expect_failure(message);
        assert!(
            error.is_post_completion_cancellation(),
            "the queued success must be suppressed as a post-completion cancellation, got {error}"
        );
        assert!(runtime.last_error().is_none());
        assert!(runtime.last_diagnostics().is_empty());
        assert!(runtime.last_provenance().is_none());
        assert!(
            !runtime.cancel_active_token(fixture.token),
            "once the terminal has been observed the cancellation window is closed"
        );
    }

    #[test]
    fn cancellation_after_reaping_before_terminal_observation_is_still_accepted() {
        let fixture = snapshot_fixture();
        let backend = Arc::new(successful_scripted_backend(Some(end_bond_matrix())));
        let mut runtime = runtime_for(Arc::clone(&backend));
        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION)
            .expect("step should start");
        wait_for_worker_thread_idle(&runtime);

        // Start-time and panic-supervision bookkeeping may reap a finished OS
        // thread before the parent drains its already queued terminal. That
        // physical pruning must not close the logical cancellation window.
        runtime.reap_finished_worker();
        assert!(lock_unpoisoned(&runtime.worker_state).worker.is_none());
        assert!(
            runtime.has_active_step(),
            "reaping is physical bookkeeping and must not end the logical pre-observation interval"
        );
        assert_eq!(runtime.active_token(), Some(fixture.token));
        assert_eq!(
            runtime.active_expected_structure_revision(),
            Some(TEST_REVISION)
        );
        assert!(
            runtime.cancel_active(),
            "tokenless cancellation must remain acceptable for the latest reaped but unobserved worker"
        );
        assert!(
            runtime.cancel_active_token(fixture.token),
            "exact-token cancellation must update retained pre-observation attribution even after reaping"
        );

        let message = runtime
            .poll_message()
            .expect("the queued terminal must still be returned for token-exact handling");
        assert_eq!(message.token(), fixture.token);
        let error = expect_failure(message);
        assert!(
            error.is_post_completion_cancellation(),
            "the reaped worker's queued success must still be rewritten at observation, got {error}"
        );
        assert!(
            lock_unpoisoned(&runtime.worker_state)
                .reaped_worker_attributions
                .is_empty(),
            "terminal observation must consume the retained attribution exactly once"
        );
    }

    #[test]
    fn genuine_failure_after_physical_completion_is_not_rewritten_by_late_cancellation() {
        let fixture = snapshot_fixture();
        let backend = Arc::new(ScriptedBackend::new(vec![
            ScriptedCall::Respond(Ok(scripted_initial_output())),
            ScriptedCall::Respond(Ok(scripted_output(end_gradients(), false, None))),
        ]));
        let mut runtime = runtime_for(Arc::clone(&backend));
        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION)
            .expect("step should start");
        wait_for_worker_thread_idle(&runtime);
        assert!(
            runtime.cancel_active_token(fixture.token),
            "the cancellation itself is still acceptable before terminal observation"
        );

        let message = runtime
            .poll_message()
            .expect("the genuine terminal failure must still be returned");
        let error = expect_failure(message);
        assert!(
            matches!(
                error,
                VerletStepError::NonConverged {
                    phase: VerletPhase::EndSinglePoint,
                    ..
                }
            ),
            "a genuine mid-flight failure must keep its classification rather than becoming cancellation bookkeeping, got {error}"
        );
        assert!(
            runtime.last_diagnostics().is_empty(),
            "the failure is cancellation-attributed/superseded and must not replace fresh diagnostics"
        );
    }

    #[test]
    fn malformed_initial_output_shape_and_nonfinite_values_are_rejected() {
        for gradients in [
            vec![[0.0, 0.0, 0.0]],
            vec![[f64::NAN, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ] {
            let fixture = snapshot_fixture();
            let backend = ScriptedBackend::new(vec![ScriptedCall::Respond(Ok(scripted_output(
                gradients, true, None,
            )))]);
            let cancel = AtomicBool::new(false);

            let error = compute_directly(&backend, &fixture.snapshot, &cancel)
                .expect_err("malformed backend output must fail");

            match error {
                VerletStepError::InvalidOutput { phase, .. } => {
                    assert_eq!(phase, VerletPhase::InitialSinglePoint)
                }
                other => panic!("expected invalid-output error, got {other}"),
            }
            assert_eq!(backend.call_count(), 1);
        }
    }

    #[test]
    fn converged_false_is_failure_even_when_backend_returns_ok_for_either_phase() {
        for (failing_call, expected_phase) in [
            (1_usize, VerletPhase::InitialSinglePoint),
            (2_usize, VerletPhase::EndSinglePoint),
        ] {
            let fixture = snapshot_fixture();
            let bad_output = if failing_call == 1 {
                scripted_output(initial_gradients(), false, None)
            } else {
                scripted_output(end_gradients(), false, None)
            };
            let responses = if failing_call == 1 {
                vec![ScriptedCall::Respond(Ok(bad_output))]
            } else {
                vec![
                    ScriptedCall::Respond(Ok(scripted_initial_output())),
                    ScriptedCall::Respond(Ok(bad_output)),
                ]
            };
            let backend = ScriptedBackend::new(responses);
            let cancel = AtomicBool::new(false);

            let error = compute_directly(&backend, &fixture.snapshot, &cancel)
                .expect_err("non-converged output must fail");

            match error {
                VerletStepError::NonConverged { phase, message } => {
                    assert_eq!(phase, expected_phase);
                    assert!(message.contains("converged=false"));
                }
                other => panic!("expected non-convergence error, got {other}"),
            }
            assert_eq!(backend.call_count(), failing_call);
        }
    }

    #[test]
    fn runtime_rejects_second_start_while_first_worker_is_active_and_token_cancel_is_exact() {
        let mut fixture = snapshot_fixture();
        let backend = Arc::new(ScriptedBackend::new(vec![ScriptedCall::WaitForCancelThen(
            Err(BackendError::Cancelled),
        )]));
        let mut runtime = runtime_for(Arc::clone(&backend));
        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION)
            .expect("first step should start");
        wait_for_call_count(&backend, 1);

        assert_eq!(runtime.active_token(), Some(fixture.token));
        assert_eq!(
            runtime.active_expected_structure_revision(),
            Some(TEST_REVISION)
        );
        assert_eq!(
            runtime.active_phase(),
            Some(VerletPhase::InitialSinglePoint)
        );
        assert_eq!(
            runtime.backend_descriptor().method_name(),
            "scripted-test-method"
        );

        let conflict = runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION + 1)
            .expect_err("second step must conflict with the active worker");
        match conflict {
            StartVerletStepError::StepAlreadyActive {
                active_token,
                active_phase,
            } => {
                assert_eq!(active_token, fixture.token);
                assert_eq!(active_phase, VerletPhase::InitialSinglePoint);
            }
            other => panic!("expected active-worker conflict, got {other}"),
        }

        fixture
            .controller
            .cancel_calculation(fixture.token)
            .expect("test controller token can be retired to mint a different nonce");
        let wrong_token = fixture
            .controller
            .begin_next_calculation()
            .expect("a second test nonce should be minted");
        assert_ne!(wrong_token, fixture.token);
        assert!(!runtime.cancel_active_token(wrong_token));
        assert!(runtime.cancel_active_token(fixture.token));

        let message = wait_for_terminal_message(&mut runtime);
        assert_eq!(message.token(), fixture.token);
        let error = expect_failure(message);
        assert!(error.is_cancellation());
        assert!(!runtime.has_active_step());
    }

    #[test]
    fn cancelled_worker_does_not_poison_fresh_cancellation_flag_for_next_step() {
        let fixture = snapshot_fixture();
        let backend = Arc::new(ScriptedBackend::new(vec![
            ScriptedCall::WaitForCancelThen(Err(BackendError::Cancelled)),
            ScriptedCall::Respond(Ok(scripted_initial_output())),
            ScriptedCall::Respond(Ok(scripted_end_output(Some(end_bond_matrix())))),
        ]));
        let mut runtime = runtime_for(Arc::clone(&backend));

        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION)
            .expect("first step should start");
        wait_for_call_count(&backend, 1);
        assert!(runtime.cancel_active());
        let first_message = wait_for_terminal_message(&mut runtime);
        assert_eq!(first_message.expected_structure_revision(), TEST_REVISION);
        assert!(expect_failure(first_message).is_cancellation());
        assert!(!runtime.has_active_step());
        // Runtime-requested cancellation means the worker is superseded
        // lifecycle bookkeeping. Its terminal remains tokened and returned,
        // but it neither becomes an error nor replaces diagnostics/provenance.
        assert!(runtime.last_error().is_none());
        assert!(runtime.last_diagnostics().is_empty());
        assert!(runtime.last_provenance().is_none());

        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION + 1)
            .expect("a fresh step should start after the cancelled worker is drained");
        let second_message = wait_for_terminal_message(&mut runtime);
        assert_eq!(
            second_message.expected_structure_revision(),
            TEST_REVISION + 1
        );
        expect_success(second_message);

        let seen = backend.cancel_seen_at_entry();
        assert_eq!(seen.len(), 3);
        assert!(
            seen.iter().all(|seen_at_entry| !seen_at_entry),
            "every backend call, including both calls of the fresh step, must observe a fresh unset cancellation flag; got {seen:?}"
        );
    }

    #[test]
    fn failure_does_not_mutate_scene_or_controller_bookkeeping() {
        let fixture = snapshot_fixture();
        let scene_before = fixture.scene.clone();
        let status_before = fixture.controller.calculation_status();
        let time_before = fixture.controller.simulation_time();
        let queued_before = fixture
            .controller
            .queued_steps()
            .copied()
            .collect::<Vec<_>>();
        assert_eq!(queued_before, vec![fixture.step]);

        let backend = Arc::new(ScriptedBackend::new(vec![ScriptedCall::Respond(Ok(
            scripted_output(initial_gradients(), false, None),
        ))]));
        let mut runtime = runtime_for(backend);
        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION)
            .expect("step should start");
        let message = wait_for_terminal_message(&mut runtime);
        let error = expect_failure(message);
        assert!(matches!(
            error,
            VerletStepError::NonConverged {
                phase: VerletPhase::InitialSinglePoint,
                ..
            }
        ));

        assert_eq!(fixture.scene, scene_before);
        assert_eq!(fixture.controller.calculation_status(), status_before);
        assert_eq!(fixture.controller.simulation_time(), time_before);
        assert_eq!(
            fixture
                .controller
                .queued_steps()
                .copied()
                .collect::<Vec<_>>(),
            queued_before
        );
    }

    /// Output carrying distinctive backend diagnostics so tests can tell two
    /// workers' terminal evidence apart exactly.
    fn scripted_output_with_diagnostics(
        gradients: Vec<[f64; 3]>,
        bond_order_matrix: Option<Vec<Vec<f64>>>,
        diagnostics: Vec<String>,
    ) -> SinglePointOutput {
        SinglePointOutput::new(
            -1.25,
            gradients,
            bond_order_matrix.map(BondOrderEvidence::DenseMatrix),
            true,
            Some("6.8.0".to_owned()),
            "scripted-test-method",
            Some("test-double".to_owned()),
            diagnostics,
        )
    }

    fn wait_for_wedged_call_count(backend: &WedgedIgnoringCancelBackend, expected: usize) {
        for _ in 0..1_000 {
            if backend.call_count() >= expected {
                return;
            }
            thread::sleep(Duration::from_millis(2));
        }
        panic!("timed out waiting for wedged backend call {expected}")
    }

    fn wait_for_wedged_gate_pass_count(backend: &WedgedIgnoringCancelBackend, expected: usize) {
        for _ in 0..1_000 {
            if backend.gate_pass_count() >= expected {
                return;
            }
            thread::sleep(Duration::from_millis(2));
        }
        panic!("timed out waiting for wedged backend gate pass {expected}")
    }

    #[test]
    fn panicked_worker_produces_exactly_one_internal_failure_and_frees_runtime() {
        let fixture = snapshot_fixture();
        let backend: Arc<dyn QuantumBackend> = Arc::new(PanickingBackend);
        let mut runtime = BackendVerletRuntime::new(backend, test_descriptor());
        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION)
            .expect("step should start");

        let message = wait_for_terminal_message(&mut runtime);
        assert_eq!(message.token(), fixture.token);
        assert_eq!(message.expected_structure_revision(), TEST_REVISION);
        let error = expect_failure(message);
        match &error {
            VerletStepError::Internal(detail) => {
                assert!(
                    detail.contains("panicked"),
                    "the internal failure must honestly report the worker panic: {detail}"
                );
            }
            other => panic!("expected internal failure for a panicked worker, got {other}"),
        }

        // The runtime is freed: the panicked worker no longer occupies the
        // calculation slot, the honest internal failure is fresh terminal
        // evidence for the latest started token, and a fresh step may start.
        assert!(!runtime.has_active_step());
        let last_error = runtime
            .last_error()
            .expect("a panicked worker is honest fresh runtime evidence");
        assert!(last_error.contains("panicked"));
        assert_eq!(
            runtime
                .last_provenance()
                .map(BackendDescriptor::method_name),
            Some("scripted-test-method")
        );

        // Exactly one terminal message exists for the token: once it has been
        // observed, no further message ever surfaces.
        assert!(runtime.poll_message().is_none());
        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION + 1)
            .expect("a fresh step should start after the panicked worker was reaped");
    }

    #[test]
    fn never_cancelled_stale_terminal_does_not_overwrite_or_masquerade_as_fresh_evidence() {
        let mut fixture = snapshot_fixture();
        let backend = Arc::new(ScriptedBackend::new(vec![
            // Older worker A: successful, never cancellation-requested, with
            // distinctive diagnostics.
            ScriptedCall::Respond(Ok(scripted_output_with_diagnostics(
                initial_gradients(),
                None,
                vec!["worker-A initial diagnostic".to_owned()],
            ))),
            ScriptedCall::Respond(Ok(scripted_output_with_diagnostics(
                end_gradients(),
                Some(end_bond_matrix()),
                vec!["worker-A end diagnostic".to_owned()],
            ))),
            // Newer worker B: successful with different distinctive diagnostics.
            ScriptedCall::Respond(Ok(scripted_output_with_diagnostics(
                initial_gradients(),
                None,
                vec!["worker-B initial diagnostic".to_owned()],
            ))),
            ScriptedCall::Respond(Ok(scripted_output_with_diagnostics(
                end_gradients(),
                Some(end_bond_matrix()),
                vec!["worker-B end diagnostic".to_owned()],
            ))),
        ]));
        let mut runtime = runtime_for(Arc::clone(&backend));

        // Worker A finishes and its terminal message is queued, but it is not
        // observed before the newer worker B starts — the exact ordering a
        // consumer that does not drain every frame can produce. A is never
        // cancellation-requested, so only the staleness policy can prevent its
        // superseded evidence from masquerading as fresh.
        let token_a = fixture.token;
        let cancel_a = Arc::new(AtomicBool::new(false));
        install_finished_test_worker(&mut runtime, token_a, TEST_REVISION, Arc::clone(&cancel_a));
        run_scripted_worker_into_runtime(
            &runtime,
            &backend,
            fixture.snapshot.clone(),
            TEST_REVISION,
            cancel_a,
            || {},
        );

        // Production start order reaps the finished older worker before the
        // newer one is installed; mirror it here through the seam.
        runtime.reap_finished_worker();
        assert!(lock_unpoisoned(&runtime.worker_state).worker.is_none());

        let token_b = remint_snapshot_with_fresh_token(&mut fixture);
        let cancel_b = Arc::new(AtomicBool::new(false));
        install_finished_test_worker(
            &mut runtime,
            token_b,
            TEST_REVISION + 1,
            Arc::clone(&cancel_b),
        );
        run_scripted_worker_into_runtime(
            &runtime,
            &backend,
            fixture.snapshot.clone(),
            TEST_REVISION + 1,
            cancel_b,
            || {},
        );

        // The stale terminal is still returned in channel order for token-exact
        // handling, but it must not update diagnostics, error or provenance.
        let stale_message = runtime
            .poll_message()
            .expect("the stale terminal must still be returned");
        assert_eq!(stale_message.token(), token_a);
        assert!(stale_message.is_success());
        assert!(
            runtime.last_diagnostics().is_empty(),
            "stale terminal diagnostics must not masquerade as fresh: {:?}",
            runtime.last_diagnostics()
        );
        assert!(runtime.last_error().is_none());
        assert!(
            runtime.last_provenance().is_none(),
            "stale terminal provenance must not masquerade as fresh"
        );

        // The latest worker's terminal remains genuine fresh evidence.
        let live_message = runtime
            .poll_message()
            .expect("the live terminal must be returned after the stale one");
        assert_eq!(live_message.token(), token_b);
        assert!(live_message.is_success());
        assert!(
            runtime
                .last_diagnostics()
                .iter()
                .any(|line| line.contains("worker-B end diagnostic")),
            "the latest worker's genuine diagnostics must be preserved: {:?}",
            runtime.last_diagnostics()
        );
        assert!(
            !runtime
                .last_diagnostics()
                .iter()
                .any(|line| line.contains("worker-A")),
            "stale worker diagnostics must never appear as fresh: {:?}",
            runtime.last_diagnostics()
        );
        assert_eq!(
            runtime
                .last_provenance()
                .map(BackendDescriptor::method_name),
            Some("scripted-test-method")
        );
    }

    #[test]
    fn channel_order_returns_stale_terminal_before_live_terminal() {
        let mut fixture = snapshot_fixture();
        let backend = Arc::new(ScriptedBackend::new(vec![
            ScriptedCall::Respond(Ok(scripted_output(initial_gradients(), false, None))),
            ScriptedCall::Respond(Ok(scripted_output_with_diagnostics(
                initial_gradients(),
                None,
                vec!["live worker initial diagnostic".to_owned()],
            ))),
            ScriptedCall::Respond(Ok(scripted_output_with_diagnostics(
                end_gradients(),
                Some(end_bond_matrix()),
                vec!["live worker end diagnostic".to_owned()],
            ))),
        ]));
        let mut runtime = runtime_for(Arc::clone(&backend));

        // Older worker A fails genuinely but is never cancelled; its terminal
        // is queued before worker B exists. Channel order is causal and must be
        // preserved exactly: the stale failure is drained first, the live
        // success second.
        let token_a = fixture.token;
        let cancel_a = Arc::new(AtomicBool::new(false));
        install_finished_test_worker(&mut runtime, token_a, TEST_REVISION, Arc::clone(&cancel_a));
        run_scripted_worker_into_runtime(
            &runtime,
            &backend,
            fixture.snapshot.clone(),
            TEST_REVISION,
            cancel_a,
            || {},
        );
        runtime.reap_finished_worker();

        let token_b = remint_snapshot_with_fresh_token(&mut fixture);
        let cancel_b = Arc::new(AtomicBool::new(false));
        install_finished_test_worker(
            &mut runtime,
            token_b,
            TEST_REVISION + 1,
            Arc::clone(&cancel_b),
        );
        run_scripted_worker_into_runtime(
            &runtime,
            &backend,
            fixture.snapshot.clone(),
            TEST_REVISION + 1,
            cancel_b,
            || {},
        );

        let drained = runtime.drain_messages();
        assert_eq!(
            drained.len(),
            2,
            "both terminals must be returned rather than discarded"
        );
        assert_eq!(
            drained[0].token(),
            token_a,
            "stale terminal comes first in channel order"
        );
        assert_eq!(
            drained[1].token(),
            token_b,
            "live terminal comes second in channel order"
        );
        assert!(matches!(
            drained[0].error(),
            Some(VerletStepError::NonConverged { .. })
        ));
        assert!(drained[1].is_success());

        // Even though the stale failure is drained first, only the live
        // worker's outcome is presented as fresh evidence.
        assert!(runtime.last_error().is_none());
        assert!(
            runtime
                .last_diagnostics()
                .iter()
                .any(|line| line.contains("live worker end diagnostic")),
            "the live worker's diagnostics must be the fresh evidence: {:?}",
            runtime.last_diagnostics()
        );
        assert!(
            !runtime
                .last_diagnostics()
                .iter()
                .any(|line| line.contains("converged=false")),
            "the stale non-convergence must not be presented as a fresh error: {:?}",
            runtime.last_diagnostics()
        );
        assert_eq!(
            runtime
                .last_provenance()
                .map(BackendDescriptor::method_name),
            Some("scripted-test-method")
        );
    }

    #[test]
    fn cancellation_requested_after_terminal_send_before_drain_is_never_surfaced_as_committable() {
        let fixture = snapshot_fixture();
        let backend = Arc::new(successful_scripted_backend(Some(end_bond_matrix())));
        let mut runtime = runtime_for(Arc::clone(&backend));

        // The worker completes every scientific phase with no cancellation in
        // effect, so it reports a genuine success. Cancellation then lands
        // after the terminal send but before the drain — exactly the race the
        // drain-boundary coherence policy must pin. The seam reproduces it
        // deterministically because attribution capture reads the same shared
        // cancellation bit a real reaped worker would leave behind.
        let cancel = Arc::new(AtomicBool::new(false));
        install_finished_test_worker(
            &mut runtime,
            fixture.token,
            TEST_REVISION,
            Arc::clone(&cancel),
        );
        run_scripted_worker_into_runtime(
            &runtime,
            &backend,
            fixture.snapshot.clone(),
            TEST_REVISION,
            Arc::clone(&cancel),
            || {},
        );
        cancel.store(true, Ordering::SeqCst);

        let message = runtime
            .poll_message()
            .expect("the terminal must still be surfaced for token-exact handling");
        assert_eq!(message.token(), fixture.token);
        assert!(
            message.computation().is_none(),
            "a cancellation-requested success must never surface a committable computation"
        );
        let error = expect_failure(message);
        assert!(
            error.is_cancellation(),
            "cancellation requested before drain must surface as cancellation, got {error}"
        );
        assert!(
            error.is_post_completion_cancellation(),
            "the computation had completed, so the cancellation must be attributed post-completion: {error}"
        );
        match error {
            VerletStepError::Cancelled { phase } => assert_eq!(phase, VerletPhase::Completion),
            other => panic!("expected completion cancellation, got {other}"),
        }

        // The superseded outcome neither becomes an error nor replaces
        // diagnostics/provenance.
        assert!(runtime.last_error().is_none());
        assert!(runtime.last_diagnostics().is_empty());
        assert!(runtime.last_provenance().is_none());
    }

    #[test]
    fn uncancelled_latest_success_is_never_rewritten_and_updates_fresh_evidence() {
        // Pause/ready regression pin: the runtime is playback-state agnostic.
        // Nothing in the lifecycle policy keys off pause state, so in-flight
        // work is never cancelled or superseded by the runtime itself, and a
        // genuine uncancelled success for the latest started worker must keep
        // surfacing exactly as a committable success with fresh diagnostics —
        // the contract the paused/ready integration relies on.
        let fixture = snapshot_fixture();
        let backend = Arc::new(successful_scripted_backend(Some(end_bond_matrix())));
        let mut runtime = runtime_for(Arc::clone(&backend));

        let cancel = Arc::new(AtomicBool::new(false));
        install_finished_test_worker(
            &mut runtime,
            fixture.token,
            TEST_REVISION,
            Arc::clone(&cancel),
        );
        run_scripted_worker_into_runtime(
            &runtime,
            &backend,
            fixture.snapshot.clone(),
            TEST_REVISION,
            cancel,
            || {},
        );

        let message = runtime
            .poll_message()
            .expect("the uncancelled success must be returned");
        assert_eq!(message.token(), fixture.token);
        let computation = expect_success(message);
        assert_eq!(computation.token(), fixture.token);
        assert!(computation.end_output().bond_order_matrix().is_some());
        assert_eq!(runtime.last_diagnostics(), computation.diagnostics());
        assert!(runtime.last_error().is_none());
        assert_eq!(
            runtime
                .last_provenance()
                .map(BackendDescriptor::method_name),
            Some("scripted-test-method")
        );
    }

    #[test]
    fn wedged_worker_is_detached_after_stall_ceiling_and_late_output_is_ignored_by_token() {
        let mut fixture = snapshot_fixture();
        let backend = Arc::new(WedgedIgnoringCancelBackend::new());
        let release = backend.release_flag();
        let backend_trait: Arc<dyn QuantumBackend> = backend.clone();
        let mut runtime = BackendVerletRuntime::new(backend_trait, test_descriptor())
            .with_worker_stall_ceiling(Duration::from_millis(120));
        let wedged_token = fixture.token;
        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION)
            .expect("step should start");

        // The ceiling cannot fire prematurely: immediately after the start the
        // worker is legitimately in flight and no failure is fabricated.
        assert!(runtime.poll_message().is_none());
        assert!(runtime.has_active_step());
        assert!(runtime.last_error().is_none());

        // The worker is genuinely stuck inside the first backend call.
        wait_for_wedged_call_count(&backend, 1);

        // Once the documented ceiling has elapsed, polling converts the silent
        // wedge into exactly one honest internal failure and ends logical
        // result ownership without freeing the still-running physical thread.
        let mut wedged_message = None;
        for _ in 0..500 {
            if let Some(message) = runtime.poll_message() {
                wedged_message = Some(message);
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        let wedged_message =
            wedged_message.expect("the wedged worker must produce one honest terminal failure");
        assert_eq!(wedged_message.token(), wedged_token);
        assert_eq!(wedged_message.expected_structure_revision(), TEST_REVISION);
        let error = expect_failure(wedged_message);
        match &error {
            VerletStepError::Internal(detail) => {
                assert!(
                    detail.contains("unresponsive"),
                    "the failure must honestly report the unresponsive worker: {detail}"
                );
                assert!(
                    detail.contains("stall ceiling"),
                    "the failure must name the expired stall ceiling: {detail}"
                );
                assert!(
                    detail.contains("detached"),
                    "the failure must honestly disclose the detachment: {detail}"
                );
            }
            other => panic!("expected internal unresponsive-worker failure, got {other}"),
        }
        assert!(!runtime.has_active_step());
        assert!(
            runtime.worker_thread_busy(),
            "logical detachment must not pretend the wedged OS thread is no longer physically busy"
        );
        assert!(
            lock_unpoisoned(&runtime.worker_state).worker.is_some(),
            "the unresponsive worker's join handle must remain physically tracked"
        );

        // Fail closed: even though the logical terminal already surfaced, a new
        // calculation must not overlap the still-running backend/native worker.
        let conflict = runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION + 1)
            .expect_err("start must fail closed while the detached worker is physically running");
        match conflict {
            StartVerletStepError::StepAlreadyActive {
                active_token,
                active_phase,
            } => {
                assert_eq!(active_token, wedged_token);
                assert_eq!(active_phase, VerletPhase::InitialSinglePoint);
            }
            other => panic!("expected physical-worker conflict, got {other}"),
        }
        assert_eq!(
            backend.call_count(),
            1,
            "the refused start must not create overlapping backend work"
        );

        // The honest failure is fresh operational evidence: it is recorded as
        // the latest error/diagnostics even though it is not scientific data.
        assert!(
            runtime
                .last_error()
                .is_some_and(|line| line.contains("unresponsive"))
        );
        assert!(
            runtime
                .last_diagnostics()
                .iter()
                .any(|line| line.contains("unresponsive"))
        );

        // Exactly once: no further terminal for the wedged token can surface
        // from the runtime's own bookkeeping.
        assert!(runtime.poll_message().is_none());

        // Releasing the gate lets the logically detached thread escape its
        // wedged first backend call. At this instant no other worker exists, so
        // the first gate pass is an unambiguous positive signal that the
        // detached thread itself is awake and progressing. Its cancellation was
        // requested when supervision detached it logically, so it then winds
        // down at the next cooperative checkpoint and sends whatever late
        // terminal that produces. Physical exit — not merely gate passage or
        // terminal emission — is what may reopen the start gate.
        release.store(true, Ordering::SeqCst);
        wait_for_wedged_gate_pass_count(&backend, 1);
        wait_for_worker_thread_idle(&runtime);

        // Once the OS thread has exited, start-time reaping prunes the retained
        // join handle without surfacing any duplicate terminal, so a fresh step
        // may start. Every drain from here on — including the ones that consume
        // the detached thread's late message — is accounted for token-exactly.
        // The fresh worker's own terminal is used purely as a liveness marker:
        // this test does not depend on how far the fresh worker progressed,
        // because under heavy parallel test load the fresh worker may itself be
        // retired by the short configured ceiling before or during its run.
        // Either way its token surfaces exactly one terminal, which is all that
        // is asserted.
        let fresh_token = remint_snapshot_with_fresh_token(&mut fixture);
        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION + 1)
            .expect("a fresh step should start after the detached worker physically exited");

        let mut surfaced_terminal_tokens = Vec::new();
        for _ in 0..1_000 {
            for message in runtime.drain_messages() {
                surfaced_terminal_tokens.push(message.token());
            }
            if surfaced_terminal_tokens.contains(&fresh_token) {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        thread::sleep(Duration::from_millis(100));
        for message in runtime.drain_messages() {
            surfaced_terminal_tokens.push(message.token());
        }

        assert!(
            surfaced_terminal_tokens.contains(&fresh_token),
            "the fresh worker's terminal must surface normally"
        );
        assert_eq!(
            surfaced_terminal_tokens
                .iter()
                .filter(|token| **token == fresh_token)
                .count(),
            1,
            "the fresh worker must surface exactly one terminal"
        );
        assert!(
            !surfaced_terminal_tokens.contains(&wedged_token),
            "the detached worker's late output must never surface a second terminal for the wedged token"
        );
        assert!(
            runtime.detached_worker_tokens.contains(&wedged_token),
            "the wedged token must remain armed for late-output discarding"
        );
    }

    #[test]
    fn cancellation_unresponsive_worker_is_detached_after_grace_and_reported_honestly() {
        let fixture = snapshot_fixture();
        let backend = Arc::new(WedgedIgnoringCancelBackend::new());
        let release = backend.release_flag();
        let backend_trait: Arc<dyn QuantumBackend> = backend.clone();
        // A generous stall ceiling isolates the cancellation grace as the only
        // possible trigger.
        let mut runtime = BackendVerletRuntime::new(backend_trait, test_descriptor())
            .with_worker_stall_ceiling(Duration::from_secs(600))
            .with_cancellation_response_grace(Duration::from_millis(120));
        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION)
            .expect("step should start");
        wait_for_wedged_call_count(&backend, 1);

        assert!(runtime.cancel_active());
        // The grace cannot have elapsed microseconds after the request, so no
        // wedge is declared early and the cooperative cancellation is still
        // given its chance.
        assert!(runtime.poll_message().is_none());
        assert!(runtime.has_active_step());

        let mut wedged_message = None;
        for _ in 0..500 {
            if let Some(message) = runtime.poll_message() {
                wedged_message = Some(message);
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        let wedged_message = wedged_message
            .expect("a cancellation-unresponsive worker must produce one honest failure");
        assert_eq!(wedged_message.token(), fixture.token);
        let error = expect_failure(wedged_message);
        match &error {
            VerletStepError::Internal(detail) => {
                assert!(
                    detail.contains("cancellation response grace"),
                    "the failure must name the expired cancellation response grace: {detail}"
                );
                assert!(
                    detail.contains("unresponsive"),
                    "the failure must honestly report the unresponsive worker: {detail}"
                );
            }
            other => panic!("expected internal unresponsive-worker failure, got {other}"),
        }
        assert!(!runtime.has_active_step());

        // Even though cancellation was requested, the runtime's failure to
        // wind down is fresh operational health evidence rather than superseded
        // scientific bookkeeping, so it is honestly recorded.
        assert!(
            runtime
                .last_error()
                .is_some_and(|line| line.contains("unresponsive"))
        );

        release.store(true, Ordering::SeqCst);
    }

    #[test]
    fn wedged_worker_past_ceiling_blocks_new_starts_until_physical_exit_and_reap() {
        let mut fixture = snapshot_fixture();
        let backend = Arc::new(WedgedIgnoringCancelBackend::new());
        let release = backend.release_flag();
        let backend_trait: Arc<dyn QuantumBackend> = backend.clone();
        let mut runtime = BackendVerletRuntime::new(backend_trait, test_descriptor())
            .with_worker_stall_ceiling(Duration::from_millis(100));
        let wedged_token = fixture.token;
        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION)
            .expect("first step should start");
        wait_for_wedged_call_count(&backend, 1);

        // Without any polling, the ceiling definitely elapses. The start attempt
        // must evaluate unresponsive-worker supervision and queue its exactly-one
        // terminal, but still fail closed because the physical OS thread remains
        // inside the wedged backend call.
        thread::sleep(Duration::from_millis(200));
        let fresh_token = remint_snapshot_with_fresh_token(&mut fixture);
        let conflict = runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION + 1)
            .expect_err("the physically running wedged worker must block overlap");
        match conflict {
            StartVerletStepError::StepAlreadyActive {
                active_token,
                active_phase,
            } => {
                assert_eq!(active_token, wedged_token);
                assert_eq!(active_phase, VerletPhase::InitialSinglePoint);
            }
            other => panic!("expected physical-worker conflict, got {other}"),
        }
        assert!(runtime.worker_thread_busy());
        assert!(!runtime.has_active_step());
        assert_eq!(
            backend.call_count(),
            1,
            "the failed start must not overlap another backend calculation"
        );

        // The no-overlap gate opens only after the physical thread exits. Start
        // performs the reap itself, pruning the retained join handle without
        // turning the detached worker's late output into a duplicate terminal.
        release.store(true, Ordering::SeqCst);
        wait_for_wedged_gate_pass_count(&backend, 1);
        wait_for_worker_thread_idle(&runtime);
        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION + 1)
            .expect(
                "once reaped, the physically finished detached worker must not block a fresh start",
            );
        assert!(
            lock_unpoisoned(&runtime.worker_state)
                .worker
                .as_ref()
                .is_some_and(|worker| worker.token() == fresh_token),
            "the fresh worker must replace the reaped detached worker"
        );

        // Exactly one terminal ever surfaces for the wedged token — the
        // synthesized honest internal failure — while the fresh worker reaches
        // its own terminal normally. The detached physical outcome remains
        // token-discarded no matter when it interleaves with these drains.
        let mut wedged_terminals = Vec::new();
        let mut fresh_terminal_seen = false;
        for _ in 0..1_000 {
            for message in runtime.drain_messages() {
                let token = message.token();
                if token == wedged_token {
                    wedged_terminals.push(message);
                }
                if token == fresh_token {
                    fresh_terminal_seen = true;
                }
            }
            if fresh_terminal_seen && !wedged_terminals.is_empty() {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        assert!(
            fresh_terminal_seen,
            "the fresh worker must complete after the detached worker was reaped"
        );
        assert_eq!(
            wedged_terminals.len(),
            1,
            "exactly one terminal may ever surface for the wedged token"
        );
        let error = expect_failure(
            wedged_terminals
                .into_iter()
                .next()
                .expect("length was checked"),
        );
        match &error {
            VerletStepError::Internal(detail) => {
                assert!(
                    detail.contains("unresponsive"),
                    "honest wedge diagnosis: {detail}"
                )
            }
            other => panic!("expected internal unresponsive-worker failure, got {other}"),
        }
    }

    #[test]
    fn worker_within_ceiling_is_never_detached_and_completes_normally() {
        let fixture = snapshot_fixture();
        let backend = Arc::new(WedgedIgnoringCancelBackend::new());
        let release = backend.release_flag();
        let backend_trait: Arc<dyn QuantumBackend> = backend.clone();
        // Conservative-direction pin: with a ceiling comfortably above the
        // actual work time, enforcement must never fire for in-flight work even
        // when that work blocks inside a single backend call.
        let mut runtime = BackendVerletRuntime::new(backend_trait, test_descriptor())
            .with_worker_stall_ceiling(Duration::from_secs(600))
            .with_cancellation_response_grace(Duration::from_secs(600));
        runtime
            .start_snapshot(fixture.snapshot.clone(), TEST_REVISION)
            .expect("step should start");
        wait_for_wedged_call_count(&backend, 1);

        for _ in 0..20 {
            assert!(runtime.poll_message().is_none());
            thread::sleep(Duration::from_millis(2));
        }
        assert!(runtime.has_active_step());
        assert!(runtime.last_error().is_none());
        assert!(runtime.detached_worker_tokens.is_empty());

        release.store(true, Ordering::SeqCst);
        let message = wait_for_terminal_message(&mut runtime);
        assert_eq!(message.token(), fixture.token);
        expect_success(message);
        assert!(runtime.detached_worker_tokens.is_empty());
        assert!(runtime.last_error().is_none());
    }
}
