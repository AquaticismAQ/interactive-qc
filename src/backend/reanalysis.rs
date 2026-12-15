//! Asynchronous single-point reanalysis coordination.
//!
//! This module is a deliberately small companion to
//! [`crate::backend::verlet::BackendVerletRuntime`]. It runs exactly one
//! blocking [`QuantumBackend::calculate_single_point`] call on a worker thread
//! and reports one terminal success or terminal failure back over an
//! `std::sync::mpsc` channel. It does not integrate dynamics, mutate a chemical
//! scene, update connectivity, infer availability, or interpret the caller's
//! generation/structure-revision values.
//!
//! # Identity and staleness
//!
//! The caller supplies an opaque generation and structure revision when a job
//! starts. The runtime adds its own attempt number so a retry for the same
//! generation and revision still has a distinct exact [`ReanalysisJobId`]. All
//! three values are used only for identity, attribution, logging and
//! cancellation matching; the runtime never compares them with a scene. The
//! terminal message carries the exact immutable [`SinglePointRequest`] given to
//! the worker so the parent can perform its own bitwise scene-match check before
//! using the result.
//!
//! # Cancellation and terminal publication
//!
//! Cancellation is cooperative through the same [`AtomicBool`] passed to the
//! backend. A cancellation request before the backend call, or one observed by
//! the backend itself, therefore propagates into the blocking calculation. The
//! worker also performs one final cancellation checkpoint after computation and
//! before terminal publication. In addition, the coordinator applies the same
//! rule at the observation boundary: if a cancellation request was accepted
//! before the worker outcome was classified, a completed success is surfaced as
//! cancellation rather than as committable scientific output.
//!
//! Terminal messages are tokened and carry the exact immutable request and
//! construction/probe provenance. The parent remains responsible for rejecting
//! a terminal as stale when its exact job identity, generation, structure
//! revision or immutable request no longer matches live state. A late physical
//! outcome after a supervision terminal is never renamed as a second terminal:
//! it is explicitly marked [`ReanalysisMessageKind::LateAfterTerminal`].
//!
//! # Worker lifecycle, watchdog and panic honesty
//!
//! At most one OS worker is owned at a time. Backend panics are caught at the
//! worker boundary and converted into terminal [`ReanalysisJobError::Internal`]
//! failures carrying the current phase. A wall-clock watchdog converts a wedged
//! worker into one honest [`ReanalysisJobError::WatchdogTimeout`] terminal
//! failure, and a defensive join/channel fallback synthesizes one
//! [`ReanalysisJobError::WorkerLost`] failure if the worker/result-channel
//! invariant is broken. Rust cannot kill a wedged thread portably. To avoid
//! hidden overlapping quantum calculations, a replacement start is refused
//! while the physically running OS worker has not exited, even after its
//! watchdog terminal has been emitted.
//!
//! Dropping the runtime requests cancellation and drops the join handle, which
//! detaches the worker rather than blocking indefinitely. A wedged in-process
//! backend implementation can therefore outlive the runtime as a detached
//! thread; subprocess backends must enforce their own timeout and child
//! supervision inside their adapters.

use std::any::Any;
use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use bevy::prelude::Resource;

use crate::backend::{
    BackendDescriptor, BackendError, QuantumBackend, SinglePointOutput, SinglePointRequest,
};
use crate::i18n::{tr, tr_args};

/// Default wall-clock supervision deadline for one reanalysis worker.
///
/// The pinned production adapters normally impose their own 120 s subprocess
/// deadline. This later deadline exists for adapter/thread failures that prevent
/// even that subprocess supervision from completing. It is operational
/// supervision only, not a scientific or backend timeout, and it cannot
/// force-cancel the in-process worker. Embedders that intentionally configure a
/// longer backend calculation deadline should also configure a longer
/// supervision watchdog.
pub const REANALYSIS_WATCHDOG_TIMEOUT: Duration = Duration::from_secs(180);

/// Exact identity of one asynchronous single-point reanalysis attempt.
///
/// `generation` and `structure_revision` are opaque caller-supplied values. The
/// runtime-assigned `attempt` makes a retry distinct even when those two caller
/// values are unchanged. Equality of the whole value is the cancellation and
/// terminal-attribution token; no component is interpreted scientifically or
/// compared with a scene here.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ReanalysisJobId {
    generation: u64,
    structure_revision: u64,
    attempt: u64,
}

impl ReanalysisJobId {
    /// Opaque caller-supplied calculation/analysis generation.
    pub const fn generation(self) -> u64 {
        self.generation
    }

    /// Opaque caller-supplied structure revision.
    pub const fn structure_revision(self) -> u64 {
        self.structure_revision
    }

    /// Runtime-assigned attempt number distinguishing retries.
    pub const fn attempt(self) -> u64 {
        self.attempt
    }
}

impl fmt::Display for ReanalysisJobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "generation {}, structure revision {}, attempt {}",
            self.generation, self.structure_revision, self.attempt
        )
    }
}

/// Ordered phase of one standalone single-point reanalysis job.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ReanalysisPhase {
    /// Cooperative pre-call checkpoint and blocking backend single-point call.
    BackendCall,
    /// Shape/finiteness/bond-order validation and explicit convergence check.
    OutputValidation,
    /// Final cancellation checkpoint and terminal-message publication.
    Completion,
}

impl ReanalysisPhase {
    /// Stable human-readable phase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BackendCall => "backend single point",
            Self::OutputValidation => "output validation",
            Self::Completion => "completion",
        }
    }

    const fn atomic_value(self) -> u8 {
        match self {
            Self::BackendCall => 0,
            Self::OutputValidation => 1,
            Self::Completion => 2,
        }
    }

    const fn from_atomic_value(value: u8) -> Self {
        match value {
            0 => Self::BackendCall,
            1 => Self::OutputValidation,
            // The atomic is private to this module. Mapping an impossible value
            // to completion is a conservative diagnostic fallback rather than
            // panicking while already reporting worker state.
            _ => Self::Completion,
        }
    }
}

impl fmt::Display for ReanalysisPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::BackendCall => tr("reanalysis-phase-backend-call"),
            Self::OutputValidation => tr("reanalysis-phase-output-validation"),
            Self::Completion => tr("reanalysis-phase-completion"),
        };
        f.write_str(&text)
    }
}

/// Whether a worker outcome is the job's one authoritative terminal message or
/// an explicitly stale late physical outcome.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ReanalysisMessageKind {
    /// The one terminal outcome for this job. Exactly one message of this kind
    /// is produced for every successfully spawned job while its runtime remains
    /// alive to observe worker outcomes.
    Terminal,
    /// A real worker outcome that arrived only after a terminal supervision
    /// outcome (normally the watchdog) had already been emitted. This is useful
    /// diagnostic evidence but is stale by construction and must not be
    /// committed as a fresh analysis.
    LateAfterTerminal,
}

/// Failure of one asynchronous single-point reanalysis job.
///
/// Errors returned by [`QuantumBackend::calculate_single_point`] are retained
/// as typed [`BackendError`] values in [`Self::Backend`]; they are never reduced
/// to strings or replaced by a less specific classification. Output produced
/// successfully but rejected by this runtime's validation/convergence gate uses
/// the separate output-validation variants.
#[derive(Clone, Debug)]
pub enum ReanalysisJobError {
    /// The backend itself returned an error. The source is exact and may be
    /// unavailable, unsupported-scene, process, timeout, cancellation,
    /// non-convergence, invalid-output, backend-failure or adapter evidence.
    Backend {
        /// Phase in which the backend call failed.
        phase: ReanalysisPhase,
        /// Exact backend error returned by the adapter.
        source: BackendError,
    },
    /// A successful-looking backend return value failed exact atom-count,
    /// finite-value or bond-order representation validation.
    InvalidOutput {
        /// Output-validation phase.
        phase: ReanalysisPhase,
        /// Exact validation error.
        source: BackendError,
    },
    /// The backend returned output whose explicit convergence flag was false.
    /// Such output is never reported as successful reanalysis evidence.
    OutputNonConverged {
        /// Output-validation phase.
        phase: ReanalysisPhase,
        /// Non-authoritative diagnostics carried by the rejected output.
        output_diagnostics: Vec<String>,
    },
    /// Cooperative cancellation was observed by the worker outside the exact
    /// backend error channel. This is control-flow bookkeeping, not scientific
    /// evidence of a backend failure.
    Cancelled {
        /// Phase at which cancellation was observed.
        phase: ReanalysisPhase,
    },
    /// No terminal outcome was produced within the supervision deadline. The
    /// worker remains constrained by cooperative cancellation only and cannot
    /// be force-cancelled while running inside the process.
    WatchdogTimeout {
        /// Most recently published worker phase when supervision fired.
        phase: ReanalysisPhase,
        /// Supervision deadline that expired.
        timeout: Duration,
    },
    /// The worker thread/channel invariant was broken before a terminal worker
    /// outcome could be produced. The detail says exactly what supervision
    /// observed; no backend result is inferred.
    WorkerLost {
        /// Most recently published worker phase.
        phase: ReanalysisPhase,
        /// Honest worker-loss diagnostic detail.
        message: String,
    },
    /// Worker implementation failure, including a caught backend panic or a
    /// panic in the worker coordination shell.
    Internal {
        /// Most recently published worker phase.
        phase: ReanalysisPhase,
        /// Honest internal diagnostic detail.
        message: String,
    },
}

impl fmt::Display for ReanalysisJobError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::Backend { phase, source } => {
                let phase = phase.to_string();
                let source = source.to_string();
                tr_args(
                    "reanalysis-error-backend",
                    &crate::i18n_args!("phase" => phase, "source" => source),
                )
            }
            Self::InvalidOutput { phase, source } => {
                let phase = phase.to_string();
                let source = source.to_string();
                tr_args(
                    "reanalysis-error-invalid-output",
                    &crate::i18n_args!("phase" => phase, "source" => source),
                )
            }
            Self::OutputNonConverged { phase, .. } => {
                let phase = phase.to_string();
                tr_args(
                    "reanalysis-error-output-nonconverged",
                    &crate::i18n_args!("phase" => phase),
                )
            }
            Self::Cancelled { phase } => {
                let phase = phase.to_string();
                tr_args(
                    "reanalysis-error-cancelled",
                    &crate::i18n_args!("phase" => phase),
                )
            }
            Self::WatchdogTimeout { phase, timeout } => {
                let phase = phase.to_string();
                let timeout = format!("{timeout:?}");
                tr_args(
                    "reanalysis-error-watchdog-timeout",
                    &crate::i18n_args!("phase" => phase, "timeout" => timeout),
                )
            }
            Self::WorkerLost { phase, message } => {
                let phase = phase.to_string();
                tr_args(
                    "reanalysis-error-worker-lost",
                    &crate::i18n_args!("phase" => phase, "message" => message.as_str()),
                )
            }
            Self::Internal { phase, message } => {
                let phase = phase.to_string();
                tr_args(
                    "reanalysis-error-internal",
                    &crate::i18n_args!("phase" => phase, "message" => message.as_str()),
                )
            }
        };
        f.write_str(&text)
    }
}

impl std::error::Error for ReanalysisJobError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Backend { source, .. } | Self::InvalidOutput { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl ReanalysisJobError {
    /// Phase associated with this terminal failure.
    pub const fn phase(&self) -> ReanalysisPhase {
        match self {
            Self::Backend { phase, .. }
            | Self::InvalidOutput { phase, .. }
            | Self::OutputNonConverged { phase, .. }
            | Self::Cancelled { phase }
            | Self::WatchdogTimeout { phase, .. }
            | Self::WorkerLost { phase, .. }
            | Self::Internal { phase, .. } => *phase,
        }
    }

    /// Whether this outcome represents cooperative cancellation rather than a
    /// scientific/backend failure. This includes an exact
    /// [`BackendError::Cancelled`] returned through the backend error channel.
    pub fn is_cancellation(&self) -> bool {
        matches!(
            self,
            Self::Cancelled { .. }
                | Self::Backend {
                    source: BackendError::Cancelled,
                    ..
                }
        )
    }

    /// Diagnostics copied from rejected non-converged output, when present.
    /// These strings remain non-authoritative backend diagnostics rather than
    /// validation or availability proof.
    pub fn output_diagnostics(&self) -> &[String] {
        match self {
            Self::OutputNonConverged {
                output_diagnostics, ..
            } => output_diagnostics,
            _ => &[],
        }
    }
}

/// Complete successful result of one standalone single-point reanalysis.
///
/// Success is constructed only after the output passes
/// [`SinglePointOutput::validate_for_atom_count`] for the exact request atom
/// count and explicitly reports `converged == true`.
#[derive(Clone, Debug)]
pub struct ReanalysisSuccess {
    job_id: ReanalysisJobId,
    request: SinglePointRequest,
    output: SinglePointOutput,
    backend_descriptor: BackendDescriptor,
    kind: ReanalysisMessageKind,
}

impl ReanalysisSuccess {
    /// Exact attempt identity.
    pub const fn job_id(&self) -> ReanalysisJobId {
        self.job_id
    }

    /// Whether this is the one terminal outcome or stale late physical evidence.
    pub const fn kind(&self) -> ReanalysisMessageKind {
        self.kind
    }

    /// Exact immutable request supplied by the caller. The parent can compare
    /// this value bitwise/structurally with live scene state before reuse.
    pub const fn request(&self) -> &SinglePointRequest {
        &self.request
    }

    /// Validated converged single-point output.
    pub const fn output(&self) -> &SinglePointOutput {
        &self.output
    }

    /// Runtime-fixed backend/method provenance. This is descriptor provenance,
    /// not a fresh availability or scientific-validation claim.
    pub const fn backend_descriptor(&self) -> &BackendDescriptor {
        &self.backend_descriptor
    }
}

/// Terminal failure context for one standalone single-point reanalysis.
#[derive(Clone, Debug)]
pub struct ReanalysisFailure {
    job_id: ReanalysisJobId,
    request: SinglePointRequest,
    error: ReanalysisJobError,
    backend_descriptor: BackendDescriptor,
    kind: ReanalysisMessageKind,
}

impl ReanalysisFailure {
    /// Exact attempt identity.
    pub const fn job_id(&self) -> ReanalysisJobId {
        self.job_id
    }

    /// Whether this is the one terminal outcome or stale late physical evidence.
    pub const fn kind(&self) -> ReanalysisMessageKind {
        self.kind
    }

    /// Exact immutable request supplied by the caller, retained even when the
    /// job failed before or during the backend call.
    pub const fn request(&self) -> &SinglePointRequest {
        &self.request
    }

    /// Typed failure detail.
    pub const fn error(&self) -> &ReanalysisJobError {
        &self.error
    }

    /// Runtime-fixed backend/method provenance associated with the attempt.
    pub const fn backend_descriptor(&self) -> &BackendDescriptor {
        &self.backend_descriptor
    }
}

/// Terminal worker message for one reanalysis job.
///
/// Exactly one terminal message is intended for each runtime-assigned attempt.
/// Stale messages are never silently discarded or overwritten: they remain in
/// channel order with exact identity and request context for the parent to
/// reject using its own authoritative state.
#[derive(Clone, Debug)]
pub enum ReanalysisJobMessage {
    /// The backend output passed validation and explicitly converged.
    Succeeded(Box<ReanalysisSuccess>),
    /// No usable validated converged output was produced.
    Failed(Box<ReanalysisFailure>),
}

impl ReanalysisJobMessage {
    /// Exact attempt identity carried by this message.
    pub const fn job_id(&self) -> ReanalysisJobId {
        match self {
            Self::Succeeded(success) => success.job_id(),
            Self::Failed(failure) => failure.job_id(),
        }
    }

    /// Whether this is the one terminal outcome or stale late physical evidence.
    pub const fn kind(&self) -> ReanalysisMessageKind {
        match self {
            Self::Succeeded(success) => success.kind(),
            Self::Failed(failure) => failure.kind(),
        }
    }

    /// Whether this is the job's one authoritative terminal message.
    pub const fn is_terminal(&self) -> bool {
        matches!(self.kind(), ReanalysisMessageKind::Terminal)
    }

    /// Whether this is a late physical worker outcome after terminal
    /// supervision. Such a message is stale by construction.
    pub const fn is_late_after_terminal(&self) -> bool {
        matches!(self.kind(), ReanalysisMessageKind::LateAfterTerminal)
    }

    /// Opaque caller-supplied generation carried by this message.
    pub const fn generation(&self) -> u64 {
        self.job_id().generation()
    }

    /// Opaque caller-supplied structure revision carried by this terminal
    /// message.
    pub const fn structure_revision(&self) -> u64 {
        self.job_id().structure_revision()
    }

    /// Exact immutable request context, present for both success and failure.
    pub const fn request(&self) -> &SinglePointRequest {
        match self {
            Self::Succeeded(success) => success.request(),
            Self::Failed(failure) => failure.request(),
        }
    }

    /// Runtime-fixed backend/method provenance carried by this message. This is
    /// construction/probe provenance, not revalidated availability evidence.
    pub const fn backend_descriptor(&self) -> &BackendDescriptor {
        match self {
            Self::Succeeded(success) => success.backend_descriptor(),
            Self::Failed(failure) => failure.backend_descriptor(),
        }
    }

    /// Whether this message is a validated converged success.
    pub const fn is_success(&self) -> bool {
        matches!(self, Self::Succeeded(_))
    }

    /// Successful result context, when present.
    pub fn success(&self) -> Option<&ReanalysisSuccess> {
        match self {
            Self::Succeeded(success) => Some(success.as_ref()),
            Self::Failed(_) => None,
        }
    }

    /// Failure context, when present.
    pub fn failure(&self) -> Option<&ReanalysisFailure> {
        match self {
            Self::Succeeded(_) => None,
            Self::Failed(failure) => Some(failure.as_ref()),
        }
    }

    /// Validated converged output, when present.
    pub fn output(&self) -> Option<&SinglePointOutput> {
        self.success().map(ReanalysisSuccess::output)
    }

    /// Failure detail, when present.
    pub fn error(&self) -> Option<&ReanalysisJobError> {
        self.failure().map(ReanalysisFailure::error)
    }
}

/// Error returned when a single-point reanalysis job cannot be started.
#[derive(Debug)]
pub enum StartReanalysisJobError {
    /// The runtime still owns a logically unfinished worker. A finished worker
    /// is reaped before this check, so this is genuine one-active-job evidence
    /// rather than a stale join-handle artifact.
    JobAlreadyActive {
        /// Identity of the currently active worker.
        active_job_id: ReanalysisJobId,
        /// Most recently published phase of that worker.
        active_phase: ReanalysisPhase,
    },
    /// A terminal outcome has already been emitted, but the OS worker is still
    /// running. This most commonly follows watchdog supervision of an
    /// unresponsive worker. Starting another backend invocation now would hide
    /// overlapping quantum calculations, so the runtime refuses.
    WorkerStillRunning {
        /// Identity of the physically running worker.
        active_job_id: ReanalysisJobId,
    },
    /// The operating system refused to create the worker thread.
    SpawnFailed {
        /// Operating-system thread-spawn error.
        source: io::Error,
    },
    /// The runtime's attempt counter is exhausted. This is unreachable in any
    /// practical embedding but explicit because identity reuse is never silent.
    AttemptCounterExhausted,
}

impl fmt::Display for StartReanalysisJobError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::JobAlreadyActive {
                active_job_id,
                active_phase,
            } => {
                let active_job_id = active_job_id.to_string();
                let active_phase = active_phase.to_string();
                tr_args(
                    "reanalysis-error-start-job-already-active",
                    &crate::i18n_args!(
                        "active-job-id" => active_job_id,
                        "active-phase" => active_phase,
                    ),
                )
            }
            Self::WorkerStillRunning { active_job_id } => {
                let active_job_id = active_job_id.to_string();
                tr_args(
                    "reanalysis-error-start-worker-still-running",
                    &crate::i18n_args!("active-job-id" => active_job_id),
                )
            }
            Self::SpawnFailed { source } => {
                let source = source.to_string();
                tr_args(
                    "reanalysis-error-start-spawn-failed",
                    &crate::i18n_args!("source" => source),
                )
            }
            Self::AttemptCounterExhausted => tr("reanalysis-error-start-attempt-counter-exhausted"),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for StartReanalysisJobError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::SpawnFailed { source } => Some(source),
            _ => None,
        }
    }
}

/// Private test seam for deterministic terminal-publication ordering. The
/// production runtime installs no hooks.
#[derive(Default)]
struct ReanalysisWorkerHooks {
    before_terminal_send: Option<Box<dyn FnOnce() + Send>>,
    after_terminal_send: Option<Box<dyn FnOnce() + Send>>,
}

/// Handle/state for the one worker currently owned by the runtime.
///
/// Dropping the handle requests cancellation as a defensive lifecycle action.
/// Dropping its join handle detaches the OS thread; normal runtime reaping joins
/// workers whose terminal publication or OS-thread completion has been observed.
struct RunningReanalysisJob {
    job_id: ReanalysisJobId,
    request: SinglePointRequest,
    backend_descriptor: BackendDescriptor,
    cancel: Arc<AtomicBool>,
    /// Whether a public cancellation method accepted cancellation for this
    /// worker. This is protected by the runtime state mutex, unlike the atomic
    /// cooperative control flag shared with the backend worker.
    caller_cancellation_requested: bool,
    phase: Arc<AtomicU8>,
    join_handle: Option<JoinHandle<()>>,
    deadline: Instant,
    terminal_emitted: bool,
}

impl RunningReanalysisJob {
    fn spawn(
        backend: Arc<dyn QuantumBackend>,
        backend_descriptor: BackendDescriptor,
        job_id: ReanalysisJobId,
        request: SinglePointRequest,
        deadline: Instant,
        sender: mpsc::Sender<ReanalysisWorkerEnvelope>,
        hooks: ReanalysisWorkerHooks,
    ) -> io::Result<Self> {
        let cancel = Arc::new(AtomicBool::new(false));
        let phase = Arc::new(AtomicU8::new(ReanalysisPhase::BackendCall.atomic_value()));
        let input = ReanalysisWorkerInput {
            backend,
            backend_descriptor: backend_descriptor.clone(),
            job_id,
            request: request.clone(),
            sender,
            cancel: Arc::clone(&cancel),
            phase: Arc::clone(&phase),
            deadline,
            hooks,
        };
        let thread_name = format!(
            "reanalysis-g{}-r{}-a{}",
            job_id.generation(),
            job_id.structure_revision(),
            job_id.attempt()
        );
        let join_handle = thread::Builder::new()
            .name(thread_name)
            .spawn(move || run_reanalysis_worker(input))?;

        Ok(Self {
            job_id,
            request,
            backend_descriptor,
            cancel,
            caller_cancellation_requested: false,
            phase,
            join_handle: Some(join_handle),
            deadline,
            terminal_emitted: false,
        })
    }

    /// Exact attempt identity.
    const fn job_id(&self) -> ReanalysisJobId {
        self.job_id
    }

    /// Most recently published worker phase.
    fn phase(&self) -> ReanalysisPhase {
        ReanalysisPhase::from_atomic_value(self.phase.load(Ordering::SeqCst))
    }

    /// Requests cooperative cancellation. This is idempotent. A `true` return
    /// from the runtime cancellation methods means only that the request was
    /// recorded for a matching owned job before terminal classification; it
    /// never rewrites an already classified terminal message.
    fn request_cancellation(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    /// Records an accepted caller cancellation and propagates it to the
    /// cooperative backend control flag. The caller-attribution bit itself is
    /// coordinator state and is not needed by the worker.
    fn request_caller_cancellation(&mut self) {
        self.caller_cancellation_requested = true;
        self.request_cancellation();
    }

    /// Whether cooperative cancellation has been requested.
    fn cancel_requested(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    /// Cancellation facts to retain beside a classified outcome.
    fn cancellation_attribution(&self) -> CancellationAttribution {
        CancellationAttribution {
            any_requested: self.cancel_requested(),
            caller_requested: self.caller_cancellation_requested,
        }
    }

    /// Whether the OS thread has finished.
    fn is_finished(&self) -> bool {
        self.join_handle
            .as_ref()
            .is_none_or(JoinHandle::is_finished)
    }

    /// Whether this worker still represents a computation whose terminal
    /// outcome has not yet been classified. Physical thread exit alone does not
    /// end this interval: the outcome envelope may still be waiting in the
    /// channel, and cancellation accepted here must still prevent committable
    /// success at classification time.
    fn logically_active(&self) -> bool {
        !self.terminal_emitted
    }

    fn join(mut self) -> thread::Result<()> {
        let Some(join_handle) = self.join_handle.take() else {
            return Ok(());
        };
        join_handle.join()
    }
}

impl Drop for RunningReanalysisJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
    }
}

impl fmt::Debug for RunningReanalysisJob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RunningReanalysisJob")
            .field("job_id", &self.job_id)
            .field("phase", &self.phase())
            .field("cancel_requested", &self.cancel_requested())
            .field("terminal_emitted", &self.terminal_emitted)
            .field("is_finished", &self.is_finished())
            .finish_non_exhaustive()
    }
}

type ReanalysisWorkerOutcome = Result<SinglePointOutput, ReanalysisJobError>;

/// Physical worker outcome plus the immutable attribution needed to classify it
/// even after its OS thread has been joined.
struct ReanalysisWorkerEnvelope {
    job_id: ReanalysisJobId,
    request: SinglePointRequest,
    backend_descriptor: BackendDescriptor,
    outcome: ReanalysisWorkerOutcome,
    deadline: Instant,
    completed_at: Instant,
}

/// Cancellation facts captured when a physical or supervision outcome is
/// classified. `any_requested` is the coherence fact for the cooperative
/// control flag, including supervision-initiated cancellation. `caller_requested`
/// is narrower staleness evidence: it is set only when one of the public
/// cancellation methods accepts a request for the job. A watchdog or defensive
/// handle drop may request cooperative cancellation without making the attempt
/// caller-cancelled for diagnostics freshness.
#[derive(Clone, Copy, Debug, Default)]
struct CancellationAttribution {
    any_requested: bool,
    caller_requested: bool,
}

/// Publicly visible message plus cancellation attribution captured when the
/// physical or supervision outcome was classified. The snapshot is necessary
/// because dropping a reaped worker handle defensively requests cancellation;
/// that defensive drop must not reattribute an already completed job.
struct PendingReanalysisMessage {
    message: ReanalysisJobMessage,
    cancellation: CancellationAttribution,
}

/// Metadata retained for the brief interval between joining a finished worker
/// and proving whether its physical outcome was present in the result channel.
struct ReapedJobMetadata {
    job_id: ReanalysisJobId,
    phase: ReanalysisPhase,
    deadline: Instant,
    cancellation_requested: bool,
    caller_cancellation_requested: bool,
    terminal_emitted: bool,
}

/// Record of joining a finished worker. The physical channel is checked again
/// before this becomes a worker-loss terminal.
struct ReapedJoinRecord {
    job_id: ReanalysisJobId,
    request: SinglePointRequest,
    backend_descriptor: BackendDescriptor,
    phase: ReanalysisPhase,
    cancellation_requested: bool,
    caller_cancellation_requested: bool,
    join_panicked: bool,
}

/// Mutable lifecycle state protected as one unit so worker ownership, terminal
/// attribution, pending ordering and watchdog decisions cannot diverge.
struct ReanalysisRuntimeState {
    worker: Option<RunningReanalysisJob>,
    reaped_job: Option<ReapedJobMetadata>,
    terminal_job_ids: HashSet<ReanalysisJobId>,
    pending_messages: VecDeque<PendingReanalysisMessage>,
    channel_disconnect_observed: bool,
}

impl ReanalysisRuntimeState {
    fn new() -> Self {
        Self {
            worker: None,
            reaped_job: None,
            terminal_job_ids: HashSet::new(),
            pending_messages: VecDeque::new(),
            channel_disconnect_observed: false,
        }
    }
}

/// Asynchronous coordinator for one blocking single-point reanalysis job.
///
/// The runtime owns one backend object and at most one logically active worker.
/// It provides no availability evidence beyond the descriptor supplied at
/// construction (or returned by [`Self::probed`]). It also does not decide
/// whether a result is current for a scene; exact identity and immutable request
/// context are exposed for the parent to make that decision.
///
/// `last_diagnostics`, `last_error` and `last_provenance` are freshness-pinned:
/// they are updated only for a terminal outcome of the most recently started
/// job, and only when no public cancellation request was accepted for that job
/// before outcome classification. Supervision's own cooperative cancellation of
/// a wedged or invariant-broken worker does not by itself suppress the resulting
/// non-cancellation operational failure; that failure is current runtime-health
/// evidence rather than caller-abandoned scientific work. Older, late or
/// caller-cancellation-attributed messages are still returned by
/// [`Self::poll_message`] in channel order, but they do not overwrite genuine
/// fresh diagnostics or provenance.
///
/// Drop requests cancellation and detaches the worker. It deliberately does not
/// join indefinitely; see the module documentation for the wedged-backend
/// limitation.
#[derive(Resource)]
pub struct BackendReanalysisRuntime {
    backend: Arc<dyn QuantumBackend>,
    backend_descriptor: BackendDescriptor,
    sender: mpsc::Sender<ReanalysisWorkerEnvelope>,
    receiver: Mutex<mpsc::Receiver<ReanalysisWorkerEnvelope>>,
    state: Mutex<ReanalysisRuntimeState>,
    watchdog_timeout: Duration,
    last_diagnostics: Vec<String>,
    last_error: Option<String>,
    last_provenance: Option<BackendDescriptor>,
    latest_started_job_id: Option<ReanalysisJobId>,
    next_attempt: u64,
}

impl BackendReanalysisRuntime {
    /// Constructs a coordinator from already established backend provenance.
    ///
    /// The descriptor is trusted exactly as supplied. Use [`Self::probed`] when
    /// construction should perform the backend's blocking probe instead.
    pub fn new(backend: Arc<dyn QuantumBackend>, backend_descriptor: BackendDescriptor) -> Self {
        Self::with_watchdog_timeout(backend, backend_descriptor, REANALYSIS_WATCHDOG_TIMEOUT)
    }

    /// Constructs a coordinator with an explicit worker supervision watchdog.
    ///
    /// A zero duration is accepted and means that a job is immediately eligible
    /// for watchdog supervision on the next poll. This is occasionally useful
    /// for deterministic supervision tests but is not a useful production
    /// setting. The watchdog is independent of any adapter-internal subprocess
    /// timeout.
    pub fn with_watchdog_timeout(
        backend: Arc<dyn QuantumBackend>,
        backend_descriptor: BackendDescriptor,
        watchdog_timeout: Duration,
    ) -> Self {
        let (sender, receiver) = mpsc::channel();
        Self {
            backend,
            backend_descriptor,
            sender,
            receiver: Mutex::new(receiver),
            state: Mutex::new(ReanalysisRuntimeState::new()),
            watchdog_timeout,
            last_diagnostics: Vec::new(),
            last_error: None,
            last_provenance: None,
            latest_started_job_id: None,
            next_attempt: 1,
        }
    }

    /// Configured wall-clock worker supervision deadline.
    pub const fn watchdog_timeout(&self) -> Duration {
        self.watchdog_timeout
    }

    /// Probes the backend and constructs a coordinator with the exact reported
    /// descriptor. This performs the backend's blocking probe synchronously and
    /// preserves its error rather than fabricating availability.
    pub fn probed(backend: Arc<dyn QuantumBackend>) -> Result<Self, BackendError> {
        let backend_descriptor = backend.probe()?;
        Ok(Self::new(backend, backend_descriptor))
    }

    /// Runtime-fixed backend provenance supplied or probed at construction.
    pub const fn backend_descriptor(&self) -> &BackendDescriptor {
        &self.backend_descriptor
    }

    /// Starts one immutable request as a standalone single-point reanalysis.
    ///
    /// `generation` and `structure_revision` are opaque caller-supplied staleness
    /// inputs. The returned identity additionally contains a runtime-assigned
    /// attempt number and is the exact token for later cancellation or terminal
    /// attribution. A finished previous worker is reaped first without consuming
    /// its queued messages. A genuinely unfinished worker causes
    /// [`StartReanalysisJobError::JobAlreadyActive`]; a worker whose terminal has
    /// been emitted but whose OS thread is still running causes
    /// [`StartReanalysisJobError::WorkerStillRunning`] so backend work never
    /// overlaps invisibly.
    pub fn start_job(
        &mut self,
        generation: u64,
        structure_revision: u64,
        request: SinglePointRequest,
    ) -> Result<ReanalysisJobId, StartReanalysisJobError> {
        self.start_job_with_worker_hooks(
            generation,
            structure_revision,
            request,
            ReanalysisWorkerHooks::default(),
        )
    }

    fn start_job_with_worker_hooks(
        &mut self,
        generation: u64,
        structure_revision: u64,
        request: SinglePointRequest,
        hooks: ReanalysisWorkerHooks,
    ) -> Result<ReanalysisJobId, StartReanalysisJobError> {
        let mut state = lock_unpoisoned(&self.state);
        self.supervise_locked(&mut state);

        if let Some(worker) = state.worker.as_ref() {
            return Err(if worker.terminal_emitted {
                StartReanalysisJobError::WorkerStillRunning {
                    active_job_id: worker.job_id(),
                }
            } else {
                StartReanalysisJobError::JobAlreadyActive {
                    active_job_id: worker.job_id(),
                    active_phase: worker.phase(),
                }
            });
        }

        let attempt = self.next_attempt;
        let next_attempt = attempt
            .checked_add(1)
            .ok_or(StartReanalysisJobError::AttemptCounterExhausted)?;
        let job_id = ReanalysisJobId {
            generation,
            structure_revision,
            attempt,
        };
        let deadline = Instant::now() + self.watchdog_timeout;
        let running = RunningReanalysisJob::spawn(
            Arc::clone(&self.backend),
            self.backend_descriptor.clone(),
            job_id,
            request,
            deadline,
            self.sender.clone(),
            hooks,
        )
        .map_err(|source| StartReanalysisJobError::SpawnFailed { source })?;
        self.next_attempt = next_attempt;
        state.worker = Some(running);
        drop(state);
        self.latest_started_job_id = Some(job_id);
        Ok(job_id)
    }

    /// Requests cooperative cancellation of the active unfinished worker,
    /// regardless of identity. Returns `false` when no cancellable active worker
    /// exists. A `true` return means the request was accepted before terminal
    /// classification; a completed success for that worker will not be surfaced
    /// as committable scientific output.
    pub fn cancel_active(&self) -> bool {
        let mut state = lock_unpoisoned(&self.state);
        state
            .worker
            .as_mut()
            .filter(|worker| worker.logically_active())
            .map(|worker| {
                worker.request_caller_cancellation();
                true
            })
            .unwrap_or(false)
    }

    /// Requests cooperative cancellation only when the active unfinished worker
    /// has exactly `job_id`. The same observation-boundary semantics as
    /// [`Self::cancel_active`] apply.
    pub fn cancel_job(&self, job_id: ReanalysisJobId) -> bool {
        let mut state = lock_unpoisoned(&self.state);
        state
            .worker
            .as_mut()
            .filter(|worker| worker.logically_active() && worker.job_id() == job_id)
            .map(|worker| {
                worker.request_caller_cancellation();
                true
            })
            .unwrap_or(false)
    }

    /// Identity of the job whose terminal outcome has not yet been classified,
    /// if any. Physical worker exit alone does not end this interval.
    pub fn active_job_id(&self) -> Option<ReanalysisJobId> {
        let state = lock_unpoisoned(&self.state);
        state
            .worker
            .as_ref()
            .filter(|worker| worker.logically_active())
            .map(RunningReanalysisJob::job_id)
    }

    /// Latest phase of the job whose terminal outcome has not yet been
    /// classified, if any.
    pub fn active_phase(&self) -> Option<ReanalysisPhase> {
        let state = lock_unpoisoned(&self.state);
        state
            .worker
            .as_ref()
            .filter(|worker| worker.logically_active())
            .map(RunningReanalysisJob::phase)
    }

    /// Whether the owned OS worker thread is still running, including an
    /// unresponsive worker whose terminal supervision outcome has already been
    /// emitted. When this returns true, starting another job would overlap real
    /// backend work and is therefore refused.
    pub fn worker_thread_busy(&self) -> bool {
        let state = lock_unpoisoned(&self.state);
        state
            .worker
            .as_ref()
            .is_some_and(|worker| !worker.is_finished())
    }

    /// Whether a logically unfinished worker exists.
    pub fn has_active_job(&self) -> bool {
        self.active_job_id().is_some()
    }

    /// Identity of the most recently started attempt, including retries. This is
    /// exposed for diagnostics only; the runtime does not infer scene freshness.
    pub const fn latest_started_job_id(&self) -> Option<ReanalysisJobId> {
        self.latest_started_job_id
    }

    /// Polls at most one classified worker/supervision message.
    ///
    /// Exactly one [`ReanalysisMessageKind::Terminal`] message is ever produced
    /// per successfully spawned job while this runtime remains alive. A physical
    /// outcome after a supervision terminal is returned separately as
    /// [`ReanalysisMessageKind::LateAfterTerminal`]. If cancellation was accepted
    /// before that terminal outcome was classified, a completed success is
    /// rewritten to cancellation here rather than exposed as committable output.
    pub fn poll_message(&mut self) -> Option<ReanalysisJobMessage> {
        let mut state = lock_unpoisoned(&self.state);
        self.supervise_locked(&mut state);
        let pending = state.pending_messages.pop_front()?;
        drop(state);
        Some(self.observe_classified_message(pending))
    }

    /// Drains all currently available terminal worker messages in channel order.
    pub fn drain_messages(&mut self) -> Vec<ReanalysisJobMessage> {
        let mut messages = Vec::new();
        while let Some(message) = self.poll_message() {
            messages.push(message);
        }
        messages
    }

    /// Diagnostics from the most recently observed terminal message that is
    /// fresh, latest-start evidence and was not caller-cancelled before
    /// classification. Superseded, late and caller-cancelled terminals never
    /// overwrite this accessor.
    pub fn last_diagnostics(&self) -> &[String] {
        &self.last_diagnostics
    }

    /// Most recent fresh terminal failure string, or `None` after fresh success
    /// or a neutral cancellation outcome. Superseded, late and caller-cancelled
    /// terminals never overwrite this accessor.
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// Runtime backend provenance for the most recent fresh terminal outcome.
    /// This is construction/probe provenance only, not revalidated availability.
    pub fn last_provenance(&self) -> Option<&BackendDescriptor> {
        self.last_provenance.as_ref()
    }

    /// Advances supervision, ingests all currently available physical outcomes
    /// in channel order, reaps a finished worker, and applies the watchdog.
    fn supervise_locked(&self, state: &mut ReanalysisRuntimeState) {
        self.ingest_available_envelopes(state);

        let reaped_join = reap_finished_worker(state);
        // A worker can send after the first drain but before thread completion.
        // Joining a finished thread synchronizes with it, so this second drain
        // observes such a send before deciding that the worker was lost.
        self.ingest_available_envelopes(state);

        if let Some(reaped) = reaped_join {
            let terminal_emitted = state
                .reaped_job
                .as_ref()
                .is_some_and(|metadata| metadata.terminal_emitted);
            state.reaped_job = None;
            if !terminal_emitted && !state.terminal_job_ids.contains(&reaped.job_id) {
                let detail = if reaped.join_panicked {
                    "worker thread panicked or terminated outside the protected calculation before sending its terminal outcome".to_owned()
                } else {
                    "worker thread finished without sending its terminal outcome; the result channel invariant was broken".to_owned()
                };
                push_terminal_failure_message(
                    state,
                    reaped.job_id,
                    reaped.request,
                    reaped.backend_descriptor,
                    ReanalysisJobError::WorkerLost {
                        phase: reaped.phase,
                        message: detail,
                    },
                    CancellationAttribution {
                        any_requested: reaped.cancellation_requested,
                        caller_requested: reaped.caller_cancellation_requested,
                    },
                );
            }
        }

        self.enforce_watchdog_locked(state);
    }

    /// Moves all currently queued physical worker outcomes into public pending
    /// messages, preserving channel order. A physical outcome after the job's
    /// deadline causes the timeout terminal to be queued first and the physical
    /// outcome to follow as explicitly late.
    fn ingest_available_envelopes(&self, state: &mut ReanalysisRuntimeState) {
        loop {
            let received = {
                let receiver = lock_unpoisoned(&self.receiver);
                receiver.try_recv()
            };
            match received {
                Ok(envelope) => handle_worker_envelope(state, envelope, self.watchdog_timeout),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    observe_channel_disconnect(state);
                    break;
                }
            }
        }
    }

    /// Applies the wall-clock supervision deadline to the owned worker. The
    /// worker is retained after the timeout so a replacement cannot overlap it.
    fn enforce_watchdog_locked(&self, state: &mut ReanalysisRuntimeState) {
        let now = Instant::now();
        let (job_id, request, backend_descriptor, phase, caller_cancellation_requested) = {
            let Some(worker) = state.worker.as_mut() else {
                return;
            };
            if worker.terminal_emitted || now < worker.deadline {
                return;
            }
            let caller_cancellation_requested = worker.caller_cancellation_requested;
            worker.request_cancellation();
            worker.terminal_emitted = true;
            (
                worker.job_id(),
                worker.request.clone(),
                worker.backend_descriptor.clone(),
                worker.phase(),
                caller_cancellation_requested,
            )
        };

        push_terminal_failure_message(
            state,
            job_id,
            request,
            backend_descriptor,
            ReanalysisJobError::WatchdogTimeout {
                phase,
                timeout: self.watchdog_timeout,
            },
            CancellationAttribution {
                any_requested: true,
                caller_requested: caller_cancellation_requested,
            },
        );
    }

    /// Applies observation-time cancellation coherence and freshness-pinned
    /// diagnostics/provenance accounting to one classified message.
    fn observe_classified_message(
        &mut self,
        pending: PendingReanalysisMessage,
    ) -> ReanalysisJobMessage {
        let caller_cancellation_requested = pending.cancellation.caller_requested;
        let message = apply_cancellation_coherence(pending);
        let job_id = message.job_id();
        let superseded_by_newer_work = self
            .latest_started_job_id
            .is_some_and(|latest_job_id| latest_job_id != job_id);

        if !message.is_terminal() || superseded_by_newer_work || caller_cancellation_requested {
            return message;
        }

        self.last_provenance = Some(match &message {
            ReanalysisJobMessage::Succeeded(success) => success.backend_descriptor().clone(),
            ReanalysisJobMessage::Failed(failure) => failure.backend_descriptor().clone(),
        });
        match &message {
            ReanalysisJobMessage::Succeeded(success) => {
                self.last_error = None;
                self.last_diagnostics = success.output().diagnostics().to_vec();
            }
            ReanalysisJobMessage::Failed(failure) => {
                if failure.error().is_cancellation() {
                    self.last_error = None;
                    self.last_diagnostics = vec![
                        "single-point reanalysis was cooperatively cancelled before completion; no scientific output was produced".to_owned(),
                    ];
                } else {
                    let error_message = failure.error().to_string();
                    self.last_error = Some(error_message.clone());
                    self.last_diagnostics = vec![error_message];
                }
            }
        }
        message
    }
}

impl Drop for BackendReanalysisRuntime {
    fn drop(&mut self) {
        if let Some(worker) = lock_unpoisoned(&self.state).worker.as_ref() {
            worker.request_cancellation();
        }
        // The worker handle and its join handle are dropped with the runtime.
        // JoinHandle drop detaches rather than blocking for a possibly wedged
        // backend; portable Rust cannot kill that thread.
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Joins an already-finished worker and retains enough metadata to classify an
/// outcome observed in the post-join channel drain. No blocking join is
/// performed for an unfinished worker.
fn reap_finished_worker(state: &mut ReanalysisRuntimeState) -> Option<ReapedJoinRecord> {
    if !state
        .worker
        .as_ref()
        .is_some_and(RunningReanalysisJob::is_finished)
    {
        return None;
    }

    let worker = state
        .worker
        .take()
        .expect("worker finish state was just checked");
    let job_id = worker.job_id();
    let request = worker.request.clone();
    let backend_descriptor = worker.backend_descriptor.clone();
    let phase = worker.phase();
    let deadline = worker.deadline;
    let terminal_emitted = worker.terminal_emitted;
    // Capture attribution before join/drop: dropping the handle defensively
    // requests cancellation and must not reattribute an already completed job.
    let cancellation_requested = worker.cancel_requested();
    let caller_cancellation_requested = worker.caller_cancellation_requested;
    let join_result = worker.join();

    debug_assert!(
        state.reaped_job.is_none(),
        "only one reaped reanalysis worker can be unresolved at a time"
    );
    state.reaped_job = Some(ReapedJobMetadata {
        job_id,
        phase,
        deadline,
        cancellation_requested,
        caller_cancellation_requested,
        terminal_emitted,
    });

    Some(ReapedJoinRecord {
        job_id,
        request,
        backend_descriptor,
        phase,
        cancellation_requested,
        caller_cancellation_requested,
        join_panicked: join_result.is_err(),
    })
}

fn cancellation_attribution(
    state: &ReanalysisRuntimeState,
    job_id: ReanalysisJobId,
) -> CancellationAttribution {
    state
        .worker
        .as_ref()
        .filter(|worker| worker.job_id() == job_id)
        .map(RunningReanalysisJob::cancellation_attribution)
        .or_else(|| {
            state
                .reaped_job
                .as_ref()
                .filter(|metadata| metadata.job_id == job_id)
                .map(|metadata| CancellationAttribution {
                    any_requested: metadata.cancellation_requested,
                    caller_requested: metadata.caller_cancellation_requested,
                })
        })
        .unwrap_or_default()
}

fn deadline_and_phase(
    state: &ReanalysisRuntimeState,
    job_id: ReanalysisJobId,
) -> Option<(Instant, ReanalysisPhase)> {
    state
        .worker
        .as_ref()
        .filter(|worker| worker.job_id() == job_id)
        .map(|worker| (worker.deadline, worker.phase()))
        .or_else(|| {
            state
                .reaped_job
                .as_ref()
                .filter(|metadata| metadata.job_id == job_id)
                .map(|metadata| (metadata.deadline, metadata.phase))
        })
}

fn mark_terminal_emitted(state: &mut ReanalysisRuntimeState, job_id: ReanalysisJobId) {
    if let Some(worker) = state
        .worker
        .as_mut()
        .filter(|worker| worker.job_id() == job_id)
    {
        worker.terminal_emitted = true;
    }
    if let Some(metadata) = state
        .reaped_job
        .as_mut()
        .filter(|metadata| metadata.job_id == job_id)
    {
        metadata.terminal_emitted = true;
    }
}

/// Classifies one physical worker outcome. Exactly one terminal is emitted for
/// a job; subsequent physical outcomes for that job are explicit late evidence
/// rather than replacement results.
fn handle_worker_envelope(
    state: &mut ReanalysisRuntimeState,
    envelope: ReanalysisWorkerEnvelope,
    watchdog_timeout: Duration,
) {
    let job_id = envelope.job_id;
    let cancellation = cancellation_attribution(state, job_id);
    let locally_terminal_emitted = state
        .worker
        .as_ref()
        .filter(|worker| worker.job_id() == job_id)
        .map(|worker| worker.terminal_emitted)
        .or_else(|| {
            state
                .reaped_job
                .as_ref()
                .filter(|metadata| metadata.job_id == job_id)
                .map(|metadata| metadata.terminal_emitted)
        })
        .unwrap_or(false);
    let terminal_already_emitted =
        locally_terminal_emitted || state.terminal_job_ids.contains(&job_id);

    if terminal_already_emitted {
        push_late_physical_message(
            state,
            job_id,
            envelope.request,
            envelope.backend_descriptor,
            envelope.outcome,
            cancellation,
        );
        return;
    }

    let deadline = deadline_and_phase(state, job_id)
        .map(|(deadline, _)| deadline)
        .unwrap_or(envelope.deadline);
    if envelope.completed_at > deadline {
        if let Some(worker) = state
            .worker
            .as_mut()
            .filter(|worker| worker.job_id() == job_id)
        {
            worker.request_cancellation();
        }
        mark_terminal_emitted(state, job_id);
        let phase = deadline_and_phase(state, job_id)
            .map(|(_, phase)| phase)
            .unwrap_or(ReanalysisPhase::Completion);
        push_terminal_failure_message(
            state,
            job_id,
            envelope.request.clone(),
            envelope.backend_descriptor.clone(),
            ReanalysisJobError::WatchdogTimeout {
                phase,
                timeout: watchdog_timeout,
            },
            CancellationAttribution {
                any_requested: true,
                caller_requested: cancellation.caller_requested,
            },
        );
        push_late_physical_message(
            state,
            job_id,
            envelope.request,
            envelope.backend_descriptor,
            envelope.outcome,
            cancellation,
        );
        return;
    }

    mark_terminal_emitted(state, job_id);
    push_terminal_physical_message(
        state,
        job_id,
        envelope.request,
        envelope.backend_descriptor,
        envelope.outcome,
        cancellation,
    );
}

fn physical_outcome_message(
    job_id: ReanalysisJobId,
    request: SinglePointRequest,
    backend_descriptor: BackendDescriptor,
    outcome: ReanalysisWorkerOutcome,
    kind: ReanalysisMessageKind,
) -> ReanalysisJobMessage {
    match outcome {
        Ok(output) => ReanalysisJobMessage::Succeeded(Box::new(ReanalysisSuccess {
            job_id,
            request,
            output,
            backend_descriptor,
            kind,
        })),
        Err(error) => ReanalysisJobMessage::Failed(Box::new(ReanalysisFailure {
            job_id,
            request,
            error,
            backend_descriptor,
            kind,
        })),
    }
}

fn push_terminal_physical_message(
    state: &mut ReanalysisRuntimeState,
    job_id: ReanalysisJobId,
    request: SinglePointRequest,
    backend_descriptor: BackendDescriptor,
    outcome: ReanalysisWorkerOutcome,
    cancellation: CancellationAttribution,
) {
    let message = physical_outcome_message(
        job_id,
        request,
        backend_descriptor,
        outcome,
        ReanalysisMessageKind::Terminal,
    );
    push_terminal_message(state, message, cancellation);
}

fn push_late_physical_message(
    state: &mut ReanalysisRuntimeState,
    job_id: ReanalysisJobId,
    request: SinglePointRequest,
    backend_descriptor: BackendDescriptor,
    outcome: ReanalysisWorkerOutcome,
    cancellation: CancellationAttribution,
) {
    let message = physical_outcome_message(
        job_id,
        request,
        backend_descriptor,
        outcome,
        ReanalysisMessageKind::LateAfterTerminal,
    );
    state.pending_messages.push_back(PendingReanalysisMessage {
        message,
        cancellation,
    });
}

fn push_terminal_failure_message(
    state: &mut ReanalysisRuntimeState,
    job_id: ReanalysisJobId,
    request: SinglePointRequest,
    backend_descriptor: BackendDescriptor,
    error: ReanalysisJobError,
    cancellation: CancellationAttribution,
) {
    let message = ReanalysisJobMessage::Failed(Box::new(ReanalysisFailure {
        job_id,
        request,
        error,
        backend_descriptor,
        kind: ReanalysisMessageKind::Terminal,
    }));
    push_terminal_message(state, message, cancellation);
}

fn push_terminal_message(
    state: &mut ReanalysisRuntimeState,
    message: ReanalysisJobMessage,
    cancellation: CancellationAttribution,
) {
    let job_id = message.job_id();
    if !state.terminal_job_ids.insert(job_id) {
        debug_assert!(
            false,
            "reanalysis supervision attempted to emit a duplicate terminal for {job_id}"
        );
        return;
    }
    state.pending_messages.push_back(PendingReanalysisMessage {
        message,
        cancellation,
    });
}

/// Applies the observation-boundary cancellation rule. Only terminal successes
/// are rewritten; late outcomes are non-committable evidence by kind, and
/// genuine failure detail is more useful than replacing it with control-flow
/// bookkeeping.
fn apply_cancellation_coherence(pending: PendingReanalysisMessage) -> ReanalysisJobMessage {
    let PendingReanalysisMessage {
        message,
        cancellation,
    } = pending;
    if !cancellation.any_requested || !message.is_terminal() {
        return message;
    }

    match message {
        ReanalysisJobMessage::Succeeded(success) => {
            let ReanalysisSuccess {
                job_id,
                request,
                output: _,
                backend_descriptor,
                kind,
            } = *success;
            ReanalysisJobMessage::Failed(Box::new(ReanalysisFailure {
                job_id,
                request,
                error: ReanalysisJobError::Cancelled {
                    phase: ReanalysisPhase::Completion,
                },
                backend_descriptor,
                kind,
            }))
        }
        failure => failure,
    }
}

/// Records a receiver-level channel disconnection once. This is not expected
/// while the runtime holds its sender, but the fallback is explicit if the
/// invariant is ever broken.
fn observe_channel_disconnect(state: &mut ReanalysisRuntimeState) {
    if state.channel_disconnect_observed {
        return;
    }
    state.channel_disconnect_observed = true;

    let attribution = state.worker.as_mut().and_then(|worker| {
        if worker.terminal_emitted {
            None
        } else {
            let caller_cancellation_requested = worker.caller_cancellation_requested;
            worker.request_cancellation();
            worker.terminal_emitted = true;
            Some((
                worker.job_id(),
                worker.request.clone(),
                worker.backend_descriptor.clone(),
                worker.phase(),
                caller_cancellation_requested,
            ))
        }
    });
    if let Some((job_id, request, backend_descriptor, phase, caller_cancellation_requested)) =
        attribution
    {
        push_terminal_failure_message(
            state,
            job_id,
            request,
            backend_descriptor,
            ReanalysisJobError::WorkerLost {
                phase,
                message: "single-point reanalysis result channel disconnected before the worker's terminal outcome".to_owned(),
            },
            CancellationAttribution {
                any_requested: true,
                caller_requested: caller_cancellation_requested,
            },
        );
    }
}

struct ReanalysisWorkerInput {
    backend: Arc<dyn QuantumBackend>,
    backend_descriptor: BackendDescriptor,
    job_id: ReanalysisJobId,
    request: SinglePointRequest,
    sender: mpsc::Sender<ReanalysisWorkerEnvelope>,
    cancel: Arc<AtomicBool>,
    phase: Arc<AtomicU8>,
    deadline: Instant,
    hooks: ReanalysisWorkerHooks,
}

fn run_reanalysis_worker(input: ReanalysisWorkerInput) {
    let ReanalysisWorkerInput {
        backend,
        backend_descriptor,
        job_id,
        request,
        sender,
        cancel,
        phase,
        deadline,
        hooks,
    } = input;
    let ReanalysisWorkerHooks {
        mut before_terminal_send,
        after_terminal_send,
    } = hooks;

    let caught = catch_unwind(AssertUnwindSafe(|| {
        let outcome = compute_reanalysis_single_point(
            backend.as_ref(),
            &request,
            cancel.as_ref(),
            phase.as_ref(),
        );

        // Private deterministic test seam; production hooks are absent. It runs
        // after computation and before the final cancellation checkpoint so
        // tests can order cancellation exactly at the publication boundary.
        if let Some(hook) = before_terminal_send.take() {
            hook();
        }

        match outcome {
            Ok(_) if cancel.load(Ordering::SeqCst) => Err(ReanalysisJobError::Cancelled {
                phase: ReanalysisPhase::Completion,
            }),
            outcome => outcome,
        }
    }));

    let outcome = match caught {
        Ok(outcome) => outcome,
        Err(payload) => Err(ReanalysisJobError::Internal {
            phase: ReanalysisPhase::from_atomic_value(phase.load(Ordering::SeqCst)),
            message: format!(
                "worker panicked during single-point reanalysis: {}",
                describe_panic_payload(payload.as_ref())
            ),
        }),
    };

    // If the receiver is gone the runtime is being dropped. There is no parent
    // state to roll back, and the send failure is not a scientific error.
    let _ = sender.send(ReanalysisWorkerEnvelope {
        job_id,
        request,
        backend_descriptor,
        outcome,
        deadline,
        completed_at: Instant::now(),
    });

    if let Some(hook) = after_terminal_send {
        hook();
    }
}

fn compute_reanalysis_single_point(
    backend: &dyn QuantumBackend,
    request: &SinglePointRequest,
    cancel: &AtomicBool,
    phase: &AtomicU8,
) -> Result<SinglePointOutput, ReanalysisJobError> {
    set_phase(phase, ReanalysisPhase::BackendCall);
    if cancel.load(Ordering::SeqCst) {
        return Err(ReanalysisJobError::Cancelled {
            phase: ReanalysisPhase::BackendCall,
        });
    }

    let output = backend
        .calculate_single_point(request, cancel)
        .map_err(|source| ReanalysisJobError::Backend {
            phase: ReanalysisPhase::BackendCall,
            source,
        })?;

    set_phase(phase, ReanalysisPhase::OutputValidation);
    output
        .validate_for_atom_count(request.atoms().len())
        .map_err(|source| ReanalysisJobError::InvalidOutput {
            phase: ReanalysisPhase::OutputValidation,
            source,
        })?;
    if !output.converged() {
        return Err(ReanalysisJobError::OutputNonConverged {
            phase: ReanalysisPhase::OutputValidation,
            output_diagnostics: output.diagnostics().to_vec(),
        });
    }

    set_phase(phase, ReanalysisPhase::Completion);
    Ok(output)
}

fn set_phase(phase: &AtomicU8, value: ReanalysisPhase) {
    phase.store(value.atomic_value(), Ordering::SeqCst);
}

fn describe_panic_payload(payload: &(dyn Any + Send + 'static)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{BackendGeometryAtom, BackendKind};
    use crate::domain::{AtomId, Position};
    use std::collections::VecDeque;
    use std::mem::discriminant;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Barrier, Condvar};

    #[test]
    fn localized_phase_and_error_wrappers_preserve_exact_default_english_wording() {
        assert_eq!(
            ReanalysisPhase::BackendCall.to_string(),
            "backend single point"
        );
        assert_eq!(
            ReanalysisPhase::OutputValidation.to_string(),
            "output validation"
        );
        assert_eq!(ReanalysisPhase::Completion.to_string(), "completion");
        assert_eq!(
            ReanalysisJobError::Backend {
                phase: ReanalysisPhase::BackendCall,
                source: BackendError::Unavailable("detail".to_owned()),
            }
            .to_string(),
            "backend failure during backend single point: backend unavailable: detail"
        );
        assert_eq!(
            ReanalysisJobError::OutputNonConverged {
                phase: ReanalysisPhase::OutputValidation,
                output_diagnostics: vec!["diagnostic".to_owned()],
            }
            .to_string(),
            "backend output during output validation explicitly reported converged=false; no usable reanalysis output was produced"
        );
        assert_eq!(
            ReanalysisJobError::Cancelled {
                phase: ReanalysisPhase::Completion,
            }
            .to_string(),
            "single-point reanalysis was cancelled before or during completion"
        );
        assert_eq!(
            ReanalysisJobError::WorkerLost {
                phase: ReanalysisPhase::BackendCall,
                message: "detail".to_owned(),
            }
            .to_string(),
            "single-point reanalysis worker was lost during backend single point: detail"
        );
    }

    fn test_descriptor() -> BackendDescriptor {
        BackendDescriptor::new(
            BackendKind::Pyscf,
            Some("fake-backend-1".to_owned()),
            "fake-method",
            Some("fake-method-version-1".to_owned()),
            None,
        )
    }

    fn test_request(atom_count: usize) -> SinglePointRequest {
        let atoms = (1..=atom_count)
            .map(|index| {
                // Negative zero in the first x coordinate is deliberate: terminal
                // request equality tests must preserve IEEE bits rather than only
                // approximate numeric equality.
                let x = if index == 1 { -0.0 } else { 0.0 };
                BackendGeometryAtom::new(
                    AtomId::new(index as u64).expect("nonzero test atom id"),
                    1,
                    "H",
                    Position::new(x, 0.0, index as f64 * 0.7).expect("finite test position"),
                )
            })
            .collect();
        SinglePointRequest::new(atoms, 0, 1)
    }

    fn output_for(
        atom_count: usize,
        converged: bool,
        diagnostics: Vec<String>,
    ) -> SinglePointOutput {
        SinglePointOutput::new(
            -1.25,
            vec![[0.0, 0.0, 0.0]; atom_count],
            None,
            converged,
            Some("fake-backend-1".to_owned()),
            "fake-method",
            Some("fake-method-version-1".to_owned()),
            diagnostics,
        )
    }

    fn valid_output(atom_count: usize, diagnostics: Vec<String>) -> SinglePointOutput {
        output_for(atom_count, true, diagnostics)
    }

    /// Deterministic one-shot gate used to keep a scripted backend physically
    /// inside its blocking calculation across a watchdog deadline.
    struct ScriptGate {
        open: Mutex<bool>,
        condvar: Condvar,
    }

    impl ScriptGate {
        fn new() -> Self {
            Self {
                open: Mutex::new(false),
                condvar: Condvar::new(),
            }
        }

        fn open(&self) {
            *self.open.lock().expect("script gate mutex") = true;
            self.condvar.notify_all();
        }

        fn wait(&self) {
            let mut open = self.open.lock().expect("script gate mutex");
            while !*open {
                open = self.condvar.wait(open).expect("script gate wait");
            }
        }
    }

    enum ScriptStep {
        Output(SinglePointOutput),
        Error(BackendError),
        Panic(String),
        WaitForGateThenOutput {
            gate: Arc<ScriptGate>,
            output: SinglePointOutput,
        },
    }

    struct ScriptedBackend {
        descriptor: BackendDescriptor,
        steps: Mutex<VecDeque<ScriptStep>>,
        calls: AtomicUsize,
    }

    impl ScriptedBackend {
        fn new(steps: Vec<ScriptStep>) -> Self {
            Self {
                descriptor: test_descriptor(),
                steps: Mutex::new(VecDeque::from(steps)),
                calls: AtomicUsize::new(0),
            }
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl QuantumBackend for ScriptedBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Pyscf
        }

        fn probe(&self) -> Result<BackendDescriptor, BackendError> {
            Ok(self.descriptor.clone())
        }

        fn calculate_single_point(
            &self,
            _request: &SinglePointRequest,
            _cancel: &AtomicBool,
        ) -> Result<SinglePointOutput, BackendError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let step = self
                .steps
                .lock()
                .expect("scripted backend mutex should not be poisoned")
                .pop_front()
                .expect("scripted backend received an unscripted call");
            match step {
                ScriptStep::Output(output) => Ok(output),
                ScriptStep::Error(error) => Err(error),
                ScriptStep::Panic(message) => panic!("{message}"),
                ScriptStep::WaitForGateThenOutput { gate, output } => {
                    gate.wait();
                    Ok(output)
                }
            }
        }
    }

    /// Backend that deterministically blocks inside `calculate_single_point`
    /// until the test releases it, then reports whether the cooperative
    /// cancellation flag was visible at that exact point.
    struct CancellationProbeBackend {
        descriptor: BackendDescriptor,
        entered: Arc<Barrier>,
        release: Arc<Barrier>,
        observed_cancel: Mutex<mpsc::Sender<bool>>,
        outcome_when_cancelled: BackendError,
    }

    impl CancellationProbeBackend {
        fn new(
            entered: Arc<Barrier>,
            release: Arc<Barrier>,
            observed_cancel: mpsc::Sender<bool>,
            outcome_when_cancelled: BackendError,
        ) -> Self {
            Self {
                descriptor: test_descriptor(),
                entered,
                release,
                observed_cancel: Mutex::new(observed_cancel),
                outcome_when_cancelled,
            }
        }
    }

    impl QuantumBackend for CancellationProbeBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Pyscf
        }

        fn probe(&self) -> Result<BackendDescriptor, BackendError> {
            Ok(self.descriptor.clone())
        }

        fn calculate_single_point(
            &self,
            request: &SinglePointRequest,
            cancel: &AtomicBool,
        ) -> Result<SinglePointOutput, BackendError> {
            self.entered.wait();
            self.release.wait();
            let observed = cancel.load(Ordering::SeqCst);
            self.observed_cancel
                .lock()
                .expect("observed-cancel mutex should not be poisoned")
                .send(observed)
                .expect("test receiver should observe cancellation state");
            if observed {
                Err(self.outcome_when_cancelled.clone())
            } else {
                Ok(valid_output(
                    request.atoms().len(),
                    vec!["probe success".to_owned()],
                ))
            }
        }
    }

    fn wait_until(mut condition: impl FnMut() -> bool) -> bool {
        for _ in 0..2_500 {
            if condition() {
                return true;
            }
            thread::sleep(Duration::from_millis(2));
        }
        false
    }

    fn wait_for_message(runtime: &mut BackendReanalysisRuntime) -> ReanalysisJobMessage {
        for _ in 0..2_500 {
            if let Some(message) = runtime.poll_message() {
                return message;
            }
            thread::sleep(Duration::from_millis(2));
        }
        panic!("timed out waiting for a reanalysis message")
    }

    fn controlled_hook() -> (
        mpsc::Receiver<()>,
        mpsc::Sender<()>,
        Box<dyn FnOnce() + Send>,
    ) {
        let (signal_tx, signal_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let hook: Box<dyn FnOnce() + Send> = Box::new(move || {
            let _ = signal_tx.send(());
            let _ = release_rx.recv();
        });
        (signal_rx, release_tx, hook)
    }

    fn start_with_terminal_gate(
        runtime: &mut BackendReanalysisRuntime,
        generation: u64,
        structure_revision: u64,
        request: SinglePointRequest,
    ) -> (ReanalysisJobId, mpsc::Receiver<()>, mpsc::Sender<()>) {
        let (terminal_rx, terminal_release_tx, after_hook) = controlled_hook();
        let hooks = ReanalysisWorkerHooks {
            before_terminal_send: None,
            after_terminal_send: Some(after_hook),
        };
        let job_id = runtime
            .start_job_with_worker_hooks(generation, structure_revision, request, hooks)
            .expect("test job should start");
        (job_id, terminal_rx, terminal_release_tx)
    }

    fn finish_terminal_gated_job(
        runtime: &mut BackendReanalysisRuntime,
        terminal_rx: mpsc::Receiver<()>,
        terminal_release_tx: mpsc::Sender<()>,
    ) -> ReanalysisJobMessage {
        terminal_rx
            .recv()
            .expect("worker should publish before the terminal gate");
        terminal_release_tx
            .send(())
            .expect("terminal gate worker should still be waiting");
        let message = runtime
            .poll_message()
            .expect("terminal publication should be visible after the gate");
        assert!(
            wait_until(|| !runtime.worker_thread_busy()),
            "the post-send test gate must let the physical worker exit before it is reused"
        );
        message
    }

    fn run_scripted_job(
        step: ScriptStep,
        request: SinglePointRequest,
    ) -> (
        BackendReanalysisRuntime,
        ReanalysisJobMessage,
        ReanalysisJobId,
    ) {
        let backend = Arc::new(ScriptedBackend::new(vec![step]));
        let mut runtime = BackendReanalysisRuntime::new(backend, test_descriptor());
        let (job_id, terminal_rx, terminal_release_tx) =
            start_with_terminal_gate(&mut runtime, 41, 42, request);
        let message = finish_terminal_gated_job(&mut runtime, terminal_rx, terminal_release_tx);
        (runtime, message, job_id)
    }

    fn assert_backend_error_exact(actual: &BackendError, expected: &BackendError) {
        assert_eq!(
            discriminant(actual),
            discriminant(expected),
            "backend error variant was not preserved"
        );
        assert_eq!(
            actual.to_string(),
            expected.to_string(),
            "backend error payload was not preserved exactly"
        );
    }

    /// Installs an already-finished foreign thread as if it were the owned
    /// worker. Production worker construction always sends exactly one envelope;
    /// this negative-space fixture violates that invariant without relying on a
    /// data race or an operating-system kill.
    fn install_finished_worker_without_envelope(
        runtime: &mut BackendReanalysisRuntime,
        job_id: ReanalysisJobId,
        request: SinglePointRequest,
    ) {
        let join_handle = thread::Builder::new()
            .name(format!(
                "reanalysis-test-lost-g{}-r{}-a{}",
                job_id.generation(),
                job_id.structure_revision(),
                job_id.attempt()
            ))
            .spawn(|| {})
            .expect("finished test worker should spawn");
        assert!(
            wait_until(|| join_handle.is_finished()),
            "empty foreign test worker should finish before installation"
        );
        let backend_descriptor = runtime.backend_descriptor().clone();
        {
            let mut state = lock_unpoisoned(&runtime.state);
            state.worker = Some(RunningReanalysisJob {
                job_id,
                request,
                backend_descriptor,
                cancel: Arc::new(AtomicBool::new(false)),
                caller_cancellation_requested: false,
                phase: Arc::new(AtomicU8::new(ReanalysisPhase::BackendCall.atomic_value())),
                join_handle: Some(join_handle),
                deadline: Instant::now() + Duration::from_secs(60),
                terminal_emitted: false,
            });
        }
        runtime.latest_started_job_id = Some(job_id);
    }

    #[test]
    fn success_carries_exact_identity_request_output_and_provenance() {
        let request = test_request(2);
        let expected_request = request.clone();
        let output = valid_output(2, vec!["seeded success diagnostic".to_owned()]);
        let (runtime, message, job_id) =
            run_scripted_job(ScriptStep::Output(output.clone()), request);

        assert_eq!(job_id.generation(), 41);
        assert_eq!(job_id.structure_revision(), 42);
        assert_eq!(job_id.attempt(), 1);
        assert_eq!(message.job_id(), job_id);
        assert!(message.is_success());
        assert_eq!(message.request(), &expected_request);
        assert_eq!(
            message.request().atoms()[0]
                .position()
                .x()
                .value()
                .to_bits(),
            (-0.0_f64).to_bits(),
            "the terminal request must preserve IEEE bits for parent scene matching"
        );
        let success = message.success().expect("success context should exist");
        assert_eq!(success.output(), &output);
        assert_eq!(success.backend_descriptor(), runtime.backend_descriptor());
        assert_eq!(
            runtime.last_diagnostics(),
            &["seeded success diagnostic".to_owned()]
        );
        assert_eq!(runtime.last_error(), None);
        assert_eq!(
            runtime.last_provenance(),
            Some(runtime.backend_descriptor())
        );
        assert!(!runtime.has_active_job());
        assert_eq!(runtime.active_job_id(), None);
    }

    #[test]
    fn wrong_shaped_output_is_rejected_as_failure_not_success() {
        let request = test_request(1);
        let expected_request = request.clone();
        let wrong_shape = valid_output(2, vec!["must not be trusted".to_owned()]);
        let (runtime, message, _) = run_scripted_job(ScriptStep::Output(wrong_shape), request);

        assert!(!message.is_success());
        assert_eq!(message.request(), &expected_request);
        let failure = message.failure().expect("failure context should exist");
        match failure.error() {
            ReanalysisJobError::InvalidOutput { phase, source } => {
                assert_eq!(*phase, ReanalysisPhase::OutputValidation);
                assert!(
                    matches!(source, BackendError::InvalidOutput(detail) if detail.contains("gradient has 2 rows for 1 atoms")),
                    "unexpected validation source: {source}"
                );
            }
            other => panic!("expected invalid-output failure, got {other:?}"),
        }
        assert!(
            runtime
                .last_error()
                .is_some_and(|error| error.contains("invalid backend output"))
        );
    }

    #[test]
    fn explicitly_nonconverged_output_is_rejected_as_failure_not_success() {
        let request = test_request(1);
        let output = output_for(1, false, vec!["scf oscillator failed".to_owned()]);
        let (runtime, message, _) = run_scripted_job(ScriptStep::Output(output), request);

        assert!(!message.is_success());
        let failure = message.failure().expect("failure context should exist");
        match failure.error() {
            ReanalysisJobError::OutputNonConverged {
                phase,
                output_diagnostics,
            } => {
                assert_eq!(*phase, ReanalysisPhase::OutputValidation);
                assert_eq!(output_diagnostics, &["scf oscillator failed".to_owned()]);
            }
            other => panic!("expected output-nonconvergence failure, got {other:?}"),
        }
        assert!(
            runtime
                .last_error()
                .is_some_and(|error| error.contains("converged=false"))
        );
    }

    #[test]
    fn backend_errors_are_preserved_exactly_in_terminal_failures() {
        let cases = vec![
            BackendError::Unavailable("missing executable".to_owned()),
            BackendError::UnsupportedScene("unsupported element".to_owned()),
            BackendError::Process("process io failed".to_owned()),
            BackendError::Timeout("adapter deadline".to_owned()),
            BackendError::Cancelled,
            BackendError::NonConverged("scf failed to converge".to_owned()),
            BackendError::InvalidOutput("adapter malformed row".to_owned()),
            BackendError::BackendFailed("backend reported failure".to_owned()),
            BackendError::Adapter("adapter invariant".to_owned()),
        ];

        for expected in cases {
            let request = test_request(1);
            let expected_request = request.clone();
            let (_, message, _) = run_scripted_job(ScriptStep::Error(expected.clone()), request);
            let failure = message.failure().expect("failure context should exist");
            match failure.error() {
                ReanalysisJobError::Backend { phase, source } => {
                    assert_eq!(*phase, ReanalysisPhase::BackendCall);
                    assert_backend_error_exact(source, &expected);
                }
                other => panic!("expected exact backend failure, got {other:?}"),
            }
            assert_eq!(message.request(), &expected_request);
        }
    }

    #[test]
    fn cancellation_before_backend_call_short_circuits_without_calling_backend() {
        let backend = ScriptedBackend::new(Vec::new());
        let request = test_request(1);
        let cancel = AtomicBool::new(true);
        let phase = AtomicU8::new(ReanalysisPhase::BackendCall.atomic_value());

        let error = compute_reanalysis_single_point(&backend, &request, &cancel, &phase)
            .expect_err("pre-cancelled work must not enter the backend");

        assert!(
            matches!(
                error,
                ReanalysisJobError::Cancelled {
                    phase: ReanalysisPhase::BackendCall
                }
            ),
            "unexpected pre-call cancellation error: {error:?}"
        );
        assert_eq!(backend.call_count(), 0);
    }

    #[test]
    fn cancellation_during_backend_call_reaches_backend_and_is_exactly_propagated() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let (observed_tx, observed_rx) = mpsc::channel();
        let backend = Arc::new(CancellationProbeBackend::new(
            Arc::clone(&entered),
            Arc::clone(&release),
            observed_tx,
            BackendError::Cancelled,
        ));
        let mut runtime = BackendReanalysisRuntime::new(backend, test_descriptor());
        let (job_id, terminal_rx, terminal_release_tx) =
            start_with_terminal_gate(&mut runtime, 7, 8, test_request(1));

        entered.wait();
        assert!(runtime.cancel_active());
        release.wait();
        let message = finish_terminal_gated_job(&mut runtime, terminal_rx, terminal_release_tx);

        assert!(
            observed_rx
                .recv()
                .expect("backend should report cancellation state")
        );
        assert_eq!(message.job_id(), job_id);
        let failure = message.failure().expect("failure context should exist");
        match failure.error() {
            ReanalysisJobError::Backend { source, .. } => {
                assert_backend_error_exact(source, &BackendError::Cancelled);
            }
            other => panic!("expected backend cancellation to be preserved, got {other:?}"),
        }
        assert!(failure.error().is_cancellation());
        assert!(
            runtime.last_diagnostics().is_empty(),
            "cancellation-attributed terminal must not create fresh diagnostics"
        );
        assert_eq!(runtime.last_error(), None);
        assert!(runtime.last_provenance().is_none());
    }

    #[test]
    fn exact_token_cancellation_mismatch_does_not_cancel_active_job() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let (observed_tx, observed_rx) = mpsc::channel();
        let backend = Arc::new(CancellationProbeBackend::new(
            Arc::clone(&entered),
            Arc::clone(&release),
            observed_tx,
            BackendError::Cancelled,
        ));
        let mut runtime = BackendReanalysisRuntime::new(backend, test_descriptor());
        let (job_id, terminal_rx, terminal_release_tx) =
            start_with_terminal_gate(&mut runtime, 7, 8, test_request(1));

        entered.wait();
        for wrong_id in [
            ReanalysisJobId {
                generation: job_id.generation(),
                structure_revision: job_id.structure_revision(),
                attempt: job_id.attempt() + 1,
            },
            ReanalysisJobId {
                generation: job_id.generation() + 1,
                structure_revision: job_id.structure_revision(),
                attempt: job_id.attempt(),
            },
            ReanalysisJobId {
                generation: job_id.generation(),
                structure_revision: job_id.structure_revision() + 1,
                attempt: job_id.attempt(),
            },
        ] {
            assert_ne!(wrong_id, job_id);
            assert!(
                !runtime.cancel_job(wrong_id),
                "cancellation must require exact generation/revision/attempt identity"
            );
        }
        release.wait();
        let message = finish_terminal_gated_job(&mut runtime, terminal_rx, terminal_release_tx);

        assert!(
            !observed_rx
                .recv()
                .expect("backend should report cancellation state")
        );
        assert!(
            message.is_success(),
            "mismatched exact-token cancellation must not affect the active job"
        );
        assert_eq!(
            runtime.last_diagnostics(),
            &["probe success".to_owned()],
            "an uncancelled genuine success must still update diagnostics"
        );
    }

    #[test]
    fn runtime_is_send_and_sync_for_resource_use() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<BackendReanalysisRuntime>();
    }

    #[test]
    fn attempt_counter_exhaustion_is_explicit_and_does_not_wrap_identity() {
        let backend = Arc::new(ScriptedBackend::new(Vec::new()));
        let mut runtime = BackendReanalysisRuntime::new(backend.clone(), test_descriptor());
        runtime.next_attempt = u64::MAX;

        let error = runtime
            .start_job(1, 1, test_request(1))
            .expect_err("attempt exhaustion must be explicit");
        assert!(
            matches!(error, StartReanalysisJobError::AttemptCounterExhausted),
            "unexpected exhaustion error: {error:?}"
        );
        assert_eq!(backend.call_count(), 0);
        assert_eq!(runtime.next_attempt, u64::MAX);
    }

    #[test]
    fn one_active_job_is_enforced_until_worker_completion() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let (observed_tx, _observed_rx) = mpsc::channel();
        let backend = Arc::new(CancellationProbeBackend::new(
            Arc::clone(&entered),
            Arc::clone(&release),
            observed_tx,
            BackendError::Cancelled,
        ));
        let mut runtime = BackendReanalysisRuntime::new(backend, test_descriptor());
        let (first_id, terminal_rx, terminal_release_tx) =
            start_with_terminal_gate(&mut runtime, 9, 10, test_request(1));

        entered.wait();
        assert_eq!(runtime.active_job_id(), Some(first_id));
        assert_eq!(runtime.active_phase(), Some(ReanalysisPhase::BackendCall));
        let error = runtime
            .start_job(11, 12, test_request(1))
            .expect_err("a second job must not start while the first is active");
        match error {
            StartReanalysisJobError::JobAlreadyActive {
                active_job_id,
                active_phase,
            } => {
                assert_eq!(active_job_id, first_id);
                assert_eq!(active_phase, ReanalysisPhase::BackendCall);
            }
            other => panic!("expected already-active start error, got {other:?}"),
        }

        release.wait();
        let first = finish_terminal_gated_job(&mut runtime, terminal_rx, terminal_release_tx);
        assert_eq!(first.job_id(), first_id);
        assert!(first.is_success());
    }

    #[test]
    fn classified_terminal_does_not_permit_overlap_while_physical_thread_is_still_running() {
        let first_output = valid_output(1, vec!["first terminal".to_owned()]);
        let second_output = valid_output(1, vec!["second terminal".to_owned()]);
        let backend = Arc::new(ScriptedBackend::new(vec![
            ScriptStep::Output(first_output),
            ScriptStep::Output(second_output.clone()),
        ]));
        let mut runtime = BackendReanalysisRuntime::new(backend, test_descriptor());
        let (first_id, terminal_rx, terminal_release_tx) =
            start_with_terminal_gate(&mut runtime, 60, 70, test_request(1));

        terminal_rx
            .recv()
            .expect("first terminal should be sent before the post-send gate");
        let first = runtime
            .poll_message()
            .expect("first terminal should classify while the post-send worker is still gated");
        assert_eq!(first.job_id(), first_id);
        assert!(first.is_terminal());
        assert!(
            runtime.worker_thread_busy(),
            "the deterministic post-send gate must keep the OS worker alive"
        );
        assert_eq!(
            runtime.active_job_id(),
            None,
            "the terminal is logically complete even though the physical thread is not"
        );
        assert!(
            !runtime.cancel_job(first_id),
            "classification is the cancellation boundary even while the OS thread is still winding down"
        );
        assert!(
            !runtime.cancel_active(),
            "no logically active job remains after terminal classification"
        );

        let overlap_error = runtime.start_job(61, 71, test_request(1)).expect_err(
            "a physically running worker must block overlap even after terminal classification",
        );
        assert!(
            matches!(
                overlap_error,
                StartReanalysisJobError::WorkerStillRunning { active_job_id }
                    if active_job_id == first_id
            ),
            "unexpected overlap error: {overlap_error:?}"
        );

        terminal_release_tx
            .send(())
            .expect("post-send worker should be waiting");
        assert!(
            wait_until(|| !runtime.worker_thread_busy()),
            "released physical worker should exit"
        );
        let second_id = runtime
            .start_job(61, 71, test_request(1))
            .expect("worker should be reaped once the OS thread has exited");
        assert_ne!(second_id, first_id);
        let second = wait_for_message(&mut runtime);
        assert_eq!(second.job_id(), second_id);
        assert_eq!(second.output(), Some(&second_output));
    }

    #[test]
    fn queued_terminal_is_preserved_when_finished_worker_is_reaped_for_retry() {
        let first_output = valid_output(1, vec!["old terminal".to_owned()]);
        let second_output = valid_output(1, vec!["new terminal".to_owned()]);
        let backend = Arc::new(ScriptedBackend::new(vec![
            ScriptStep::Output(first_output),
            ScriptStep::Output(second_output),
        ]));
        let mut runtime = BackendReanalysisRuntime::new(backend, test_descriptor());

        let (first_id, first_rx, first_release) =
            start_with_terminal_gate(&mut runtime, 50, 60, test_request(1));
        first_rx
            .recv()
            .expect("first terminal should be queued before reaping");
        first_release
            .send(())
            .expect("first terminal gate worker should be waiting");
        assert!(
            wait_until(|| !runtime.worker_thread_busy()),
            "the first physical worker must exit before the no-overlap runtime can retry"
        );

        // Starting the retry reaps the first already-published worker without
        // consuming its queued terminal. The same caller generation/revision is
        // deliberately reused so the runtime attempt number is exercised.
        let (second_id, second_rx, second_release) =
            start_with_terminal_gate(&mut runtime, 50, 60, test_request(1));
        assert_ne!(first_id, second_id);
        assert_eq!(first_id.generation(), second_id.generation());
        assert_eq!(
            first_id.structure_revision(),
            second_id.structure_revision()
        );
        assert_ne!(first_id.attempt(), second_id.attempt());

        second_rx.recv().expect("second terminal should be queued");
        second_release
            .send(())
            .expect("second terminal gate worker should be waiting");

        let first = runtime
            .poll_message()
            .expect("first queued terminal must survive worker reaping");
        assert_eq!(first.job_id(), first_id);
        assert!(first.is_success());
        assert!(
            runtime.last_diagnostics().is_empty(),
            "the older superseded terminal must not update fresh diagnostics"
        );
        let second = runtime
            .poll_message()
            .expect("second terminal should follow in channel order");
        assert_eq!(second.job_id(), second_id);
        assert!(second.is_success());
        assert_eq!(runtime.last_diagnostics(), &["new terminal".to_owned()]);
    }

    #[test]
    fn backend_panic_is_surfaced_as_terminal_internal_failure() {
        let request = test_request(1);
        let expected_request = request.clone();
        let (runtime, message, job_id) = run_scripted_job(
            ScriptStep::Panic("intentional fake backend panic".to_owned()),
            request,
        );

        assert_eq!(message.job_id(), job_id);
        assert_eq!(message.request(), &expected_request);
        let failure = message.failure().expect("failure context should exist");
        match failure.error() {
            ReanalysisJobError::Internal { phase, message } => {
                assert_eq!(*phase, ReanalysisPhase::BackendCall);
                assert!(
                    message.contains("intentional fake backend panic"),
                    "panic payload was not surfaced: {message}"
                );
            }
            other => panic!("expected internal panic failure, got {other:?}"),
        }
        assert!(
            runtime
                .last_error()
                .is_some_and(|error| error.contains("worker panicked"))
        );
    }

    #[test]
    fn superseded_terminal_does_not_overwrite_genuine_diagnostics() {
        let backend = Arc::new(ScriptedBackend::new(vec![
            ScriptStep::Output(valid_output(1, vec!["baseline genuine".to_owned()])),
            ScriptStep::Output(valid_output(1, vec!["old superseded".to_owned()])),
            ScriptStep::Output(valid_output(1, vec!["new genuine".to_owned()])),
        ]));
        let mut runtime = BackendReanalysisRuntime::new(backend, test_descriptor());

        let (_, baseline_rx, baseline_release) =
            start_with_terminal_gate(&mut runtime, 1, 1, test_request(1));
        let baseline = finish_terminal_gated_job(&mut runtime, baseline_rx, baseline_release);
        assert!(baseline.is_success());
        assert_eq!(runtime.last_diagnostics(), &["baseline genuine".to_owned()]);

        let (old_id, old_rx, old_release) =
            start_with_terminal_gate(&mut runtime, 2, 2, test_request(1));
        old_rx.recv().expect("old terminal should be queued");
        old_release
            .send(())
            .expect("old terminal gate worker should be waiting");
        assert!(
            wait_until(|| !runtime.worker_thread_busy()),
            "the old physical worker must exit before the replacement starts"
        );
        let (new_id, new_rx, new_release) =
            start_with_terminal_gate(&mut runtime, 3, 3, test_request(1));
        new_rx.recv().expect("new terminal should be queued");
        new_release
            .send(())
            .expect("new terminal gate worker should be waiting");

        let old = runtime
            .poll_message()
            .expect("old terminal must still be returned exactly once");
        assert_eq!(old.job_id(), old_id);
        assert!(old.is_success());
        assert_eq!(
            runtime.last_diagnostics(),
            &["baseline genuine".to_owned()],
            "stale terminal diagnostics must not overwrite genuine evidence"
        );

        let new = runtime
            .poll_message()
            .expect("new terminal must still be returned exactly once");
        assert_eq!(new.job_id(), new_id);
        assert!(new.is_success());
        assert_eq!(runtime.last_diagnostics(), &["new genuine".to_owned()]);
    }

    #[test]
    fn cancellation_attributed_failure_does_not_overwrite_genuine_diagnostics() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let (observed_tx, observed_rx) = mpsc::channel();
        let backend = Arc::new(CancellationProbeBackend::new(
            Arc::clone(&entered),
            Arc::clone(&release),
            observed_tx,
            BackendError::Timeout("cancelled attempt timed out".to_owned()),
        ));
        let mut runtime = BackendReanalysisRuntime::new(backend, test_descriptor());

        // First job: uncancelled genuine success establishes diagnostics.
        let (_, first_rx, first_release_hook) =
            start_with_terminal_gate(&mut runtime, 1, 1, test_request(1));
        entered.wait();
        release.wait();
        let first = finish_terminal_gated_job(&mut runtime, first_rx, first_release_hook);
        assert!(first.is_success());
        assert!(!observed_rx.recv().expect("first cancellation state"));
        assert_eq!(runtime.last_diagnostics(), &["probe success".to_owned()]);

        // Second job: cancellation is requested and the backend returns a real
        // timeout. That terminal is preserved exactly, but it is superseded
        // lifecycle evidence and must not overwrite the genuine diagnostics.
        let (_, second_rx, second_release_hook) =
            start_with_terminal_gate(&mut runtime, 2, 2, test_request(1));
        entered.wait();
        let second_id = runtime
            .active_job_id()
            .expect("second job should be active before release");
        assert!(runtime.cancel_job(second_id));
        release.wait();
        let second = finish_terminal_gated_job(&mut runtime, second_rx, second_release_hook);
        assert!(observed_rx.recv().expect("second cancellation state"));
        let failure = second.failure().expect("second job should fail");
        match failure.error() {
            ReanalysisJobError::Backend { source, .. } => {
                assert_backend_error_exact(
                    source,
                    &BackendError::Timeout("cancelled attempt timed out".to_owned()),
                );
            }
            other => panic!("expected exact timeout failure, got {other:?}"),
        }
        assert_eq!(
            runtime.last_diagnostics(),
            &["probe success".to_owned()],
            "cancellation-attributed failure diagnostics must not overwrite genuine evidence"
        );
        assert_eq!(runtime.last_error(), None);
    }

    #[test]
    fn caller_cancelled_watchdog_terminal_does_not_overwrite_genuine_diagnostics() {
        let gate = Arc::new(ScriptGate::new());
        let backend = Arc::new(ScriptedBackend::new(vec![
            ScriptStep::Output(valid_output(1, vec!["genuine baseline".to_owned()])),
            ScriptStep::WaitForGateThenOutput {
                gate: Arc::clone(&gate),
                output: valid_output(1, vec!["cancelled worker output".to_owned()]),
            },
        ]));
        let mut runtime = BackendReanalysisRuntime::with_watchdog_timeout(
            backend.clone(),
            test_descriptor(),
            Duration::from_secs(60),
        );

        let (_, first_rx, first_release) =
            start_with_terminal_gate(&mut runtime, 4, 4, test_request(1));
        let first = finish_terminal_gated_job(&mut runtime, first_rx, first_release);
        assert!(first.is_success());
        assert_eq!(runtime.last_diagnostics(), &["genuine baseline".to_owned()]);

        // The short deadline is needed only for the deliberately gated second
        // job. Applying it after the uncancelled baseline keeps that baseline
        // independent of scheduler latency in the parallel test process.
        runtime.watchdog_timeout = Duration::from_millis(20);
        let second_id = runtime
            .start_job(5, 5, test_request(1))
            .expect("second caller-cancelled watchdog job should start");
        assert!(
            wait_until(|| backend.call_count() >= 2),
            "second worker should enter the script gate"
        );
        assert!(runtime.cancel_job(second_id));
        let timeout = wait_for_message(&mut runtime);
        assert_eq!(timeout.job_id(), second_id);
        assert!(
            matches!(
                timeout.error(),
                Some(ReanalysisJobError::WatchdogTimeout { .. })
            ),
            "the gated worker should produce watchdog supervision: {timeout:?}"
        );
        assert_eq!(
            runtime.last_diagnostics(),
            &["genuine baseline".to_owned()],
            "caller-cancellation attribution must suppress even operational diagnostics freshness"
        );
        assert_eq!(runtime.last_error(), None);

        gate.open();
        assert!(
            wait_until(|| !runtime.worker_thread_busy()),
            "released caller-cancelled worker should finish"
        );
        let late = wait_for_message(&mut runtime);
        assert_eq!(late.job_id(), second_id);
        assert_eq!(late.kind(), ReanalysisMessageKind::LateAfterTerminal);
        assert_eq!(
            runtime.last_diagnostics(),
            &["genuine baseline".to_owned()],
            "the late physical outcome must not refresh diagnostics either"
        );
    }

    #[test]
    fn cancellation_before_terminal_send_replaces_only_unpublished_success() {
        let output = valid_output(1, vec!["unpublished success".to_owned()]);
        let backend = Arc::new(ScriptedBackend::new(vec![ScriptStep::Output(output)]));
        let mut runtime = BackendReanalysisRuntime::new(backend, test_descriptor());
        let (before_rx, before_release, before_hook) = controlled_hook();
        let (after_rx, after_release, after_hook) = controlled_hook();
        let hooks = ReanalysisWorkerHooks {
            before_terminal_send: Some(before_hook),
            after_terminal_send: Some(after_hook),
        };
        let job_id = runtime
            .start_job_with_worker_hooks(70, 80, test_request(1), hooks)
            .expect("test job should start");

        before_rx
            .recv()
            .expect("worker should reach the pre-publication gate");
        assert!(runtime.cancel_job(job_id));
        before_release
            .send(())
            .expect("pre-publication worker should be waiting");
        after_rx.recv().expect("terminal should be published");
        after_release
            .send(())
            .expect("post-publication worker should be waiting");
        let message = runtime
            .poll_message()
            .expect("cancelled terminal should be visible");

        let failure = message.failure().expect("failure context should exist");
        assert!(
            matches!(
                failure.error(),
                ReanalysisJobError::Cancelled {
                    phase: ReanalysisPhase::Completion
                }
            ),
            "unpublished success must become completion cancellation: {:?}",
            failure.error()
        );
    }

    #[test]
    fn cancellation_after_send_but_before_classification_replaces_unobserved_success() {
        let output = valid_output(1, vec!["already published".to_owned()]);
        let backend = Arc::new(ScriptedBackend::new(vec![ScriptStep::Output(output)]));
        let mut runtime = BackendReanalysisRuntime::new(backend, test_descriptor());
        let (job_id, terminal_rx, terminal_release_tx) =
            start_with_terminal_gate(&mut runtime, 90, 91, test_request(1));

        terminal_rx
            .recv()
            .expect("terminal success should already have been sent");
        assert!(
            runtime.cancel_job(job_id),
            "the owned worker is still in the deterministic post-send gate, so the request is recorded"
        );
        terminal_release_tx
            .send(())
            .expect("post-send worker should be waiting");
        let message = runtime
            .poll_message()
            .expect("already-published terminal must be returned");

        let failure = message
            .failure()
            .expect("cancellation before classification must not expose committable output");
        assert!(
            matches!(
                failure.error(),
                ReanalysisJobError::Cancelled {
                    phase: ReanalysisPhase::Completion
                }
            ),
            "sent-but-unclassified success must become completion cancellation: {:?}",
            failure.error()
        );
        assert!(message.output().is_none());
        assert!(
            runtime.last_diagnostics().is_empty(),
            "the cancellation-attributed terminal is nevertheless not fresh diagnostics"
        );
    }

    #[test]
    fn cancellation_after_physical_exit_but_before_classification_replaces_unobserved_success() {
        let output = valid_output(1, vec!["sent before cancellation".to_owned()]);
        let backend = Arc::new(ScriptedBackend::new(vec![ScriptStep::Output(output)]));
        let mut runtime = BackendReanalysisRuntime::new(backend, test_descriptor());
        let (job_id, terminal_rx, terminal_release_tx) =
            start_with_terminal_gate(&mut runtime, 92, 93, test_request(1));

        terminal_rx
            .recv()
            .expect("terminal success should already have been sent");
        terminal_release_tx
            .send(())
            .expect("post-send worker should be waiting");
        assert!(
            wait_until(|| !runtime.worker_thread_busy()),
            "the physical worker must have exited before cancellation is accepted"
        );
        assert_eq!(
            runtime.active_job_id(),
            Some(job_id),
            "physical exit alone must not end the pre-classification cancellation interval"
        );
        assert!(
            runtime.cancel_job(job_id),
            "cancellation must remain acceptable until the coordinator classifies the outcome"
        );

        let message = runtime
            .poll_message()
            .expect("the queued physical terminal must still be returned exactly once");
        let failure = message
            .failure()
            .expect("pre-classification cancellation must not expose committable output");
        assert!(
            matches!(
                failure.error(),
                ReanalysisJobError::Cancelled {
                    phase: ReanalysisPhase::Completion
                }
            ),
            "physically finished but unclassified success must become completion cancellation: {:?}",
            failure.error()
        );
        assert!(message.output().is_none());
        assert_eq!(runtime.active_job_id(), None);
    }

    #[test]
    fn watchdog_terminal_is_exactly_once_and_blocks_overlap_until_worker_exit() {
        let gate = Arc::new(ScriptGate::new());
        let first_output = valid_output(1, vec!["wedged backend output".to_owned()]);
        let second_output = valid_output(1, vec!["replacement success".to_owned()]);
        let backend = Arc::new(ScriptedBackend::new(vec![
            ScriptStep::WaitForGateThenOutput {
                gate: Arc::clone(&gate),
                output: first_output,
            },
            ScriptStep::Output(second_output.clone()),
        ]));
        let mut runtime = BackendReanalysisRuntime::with_watchdog_timeout(
            backend.clone(),
            test_descriptor(),
            Duration::from_millis(25),
        );
        let first_request = test_request(1);
        let first_id = runtime
            .start_job(11, 101, first_request.clone())
            .expect("first watchdog test job should start");
        assert!(
            wait_until(|| backend.call_count() >= 1),
            "the first backend worker should be inside the gate before supervision starts"
        );

        let timeout_message = wait_for_message(&mut runtime);
        assert_eq!(timeout_message.job_id(), first_id);
        assert_eq!(timeout_message.kind(), ReanalysisMessageKind::Terminal);
        assert_eq!(timeout_message.request(), &first_request);
        match timeout_message
            .error()
            .expect("watchdog supervision should be a terminal failure")
        {
            ReanalysisJobError::WatchdogTimeout { phase, timeout } => {
                assert_eq!(*phase, ReanalysisPhase::BackendCall);
                assert_eq!(*timeout, Duration::from_millis(25));
            }
            other => panic!("expected watchdog timeout, got {other:?}"),
        }
        assert_eq!(runtime.active_job_id(), None);
        assert!(
            runtime.worker_thread_busy(),
            "the gated OS worker must still be physically running after the watchdog"
        );

        let overlap_error = runtime
            .start_job(12, 102, test_request(1))
            .expect_err("a replacement must not overlap the wedged physical worker");
        assert!(
            matches!(
                overlap_error,
                StartReanalysisJobError::WorkerStillRunning { active_job_id }
                    if active_job_id == first_id
            ),
            "unexpected overlap-refusal error: {overlap_error:?}"
        );
        assert!(
            runtime.poll_message().is_none(),
            "repeated supervision of the same wedged worker must not duplicate the terminal"
        );

        gate.open();
        assert!(
            wait_until(|| !runtime.worker_thread_busy()),
            "released watchdog worker should finish"
        );
        // The first job captured the short deadline at start. Give the
        // replacement a generous deadline so scheduler latency in the parallel
        // test process cannot turn this ordering regression test into a second
        // accidental watchdog test.
        runtime.watchdog_timeout = Duration::from_secs(60);
        let second_id = runtime
            .start_job(12, 102, test_request(1))
            .expect("the finished physical worker should be reaped for a later job");
        assert_ne!(first_id, second_id);

        let late = wait_for_message(&mut runtime);
        assert_eq!(late.job_id(), first_id);
        assert_eq!(late.kind(), ReanalysisMessageKind::LateAfterTerminal);
        assert!(late.is_late_after_terminal());
        assert!(!late.is_terminal());
        assert_eq!(late.request(), &first_request);
        assert!(
            matches!(
                late.error(),
                Some(ReanalysisJobError::Cancelled {
                    phase: ReanalysisPhase::Completion
                })
            ),
            "watchdog cancellation must prevent the late physical outcome from being a success: {late:?}"
        );

        let second = wait_for_message(&mut runtime);
        assert_eq!(second.job_id(), second_id);
        assert_eq!(second.kind(), ReanalysisMessageKind::Terminal);
        assert_eq!(second.output(), Some(&second_output));
        assert_eq!(
            runtime.last_diagnostics(),
            &["replacement success".to_owned()]
        );
        assert!(
            runtime.poll_message().is_none(),
            "one watchdog terminal, one late outcome and one replacement terminal are the complete sequence"
        );
    }

    #[test]
    fn outcome_completed_after_deadline_yields_one_timeout_terminal_then_late_success() {
        let gate = Arc::new(ScriptGate::new());
        let expected_output = valid_output(1, vec!["late physical success".to_owned()]);
        let backend = Arc::new(ScriptedBackend::new(vec![
            ScriptStep::WaitForGateThenOutput {
                gate: Arc::clone(&gate),
                output: expected_output.clone(),
            },
        ]));
        let mut runtime = BackendReanalysisRuntime::with_watchdog_timeout(
            backend.clone(),
            test_descriptor(),
            Duration::from_millis(20),
        );
        let request = test_request(1);
        let job_id = runtime
            .start_job(21, 201, request.clone())
            .expect("deadline-completion test job should start");
        assert!(
            wait_until(|| backend.call_count() >= 1),
            "backend worker should enter the gate"
        );
        assert!(
            wait_until(|| {
                let state = lock_unpoisoned(&runtime.state);
                state
                    .worker
                    .as_ref()
                    .is_some_and(|worker| Instant::now() > worker.deadline)
            }),
            "the test deadline did not pass before release"
        );

        // The runtime was deliberately not polled while the deadline passed.
        // Therefore no supervision cancellation had been requested when the
        // physical success completed; it must be preserved, but only as late
        // non-committable evidence behind the one watchdog terminal.
        gate.open();
        assert!(
            wait_until(|| !runtime.worker_thread_busy()),
            "released deadline worker should finish"
        );

        let timeout_message = wait_for_message(&mut runtime);
        assert_eq!(timeout_message.job_id(), job_id);
        assert_eq!(timeout_message.kind(), ReanalysisMessageKind::Terminal);
        assert_eq!(timeout_message.request(), &request);
        assert!(
            matches!(
                timeout_message.error(),
                Some(ReanalysisJobError::WatchdogTimeout { .. })
            ),
            "the first classified message must be the watchdog terminal: {timeout_message:?}"
        );
        let watchdog_error = runtime
            .last_error()
            .expect("a non-caller-cancelled watchdog is fresh runtime-health evidence")
            .to_owned();
        assert!(watchdog_error.contains("watchdog"));
        assert_eq!(
            runtime.last_provenance(),
            Some(runtime.backend_descriptor())
        );

        let late = wait_for_message(&mut runtime);
        assert_eq!(late.job_id(), job_id);
        assert_eq!(late.kind(), ReanalysisMessageKind::LateAfterTerminal);
        assert!(!late.is_terminal());
        assert_eq!(late.request(), &request);
        assert_eq!(late.output(), Some(&expected_output));
        assert_eq!(
            runtime.last_error(),
            Some(watchdog_error.as_str()),
            "late physical evidence must not overwrite the fresh watchdog diagnostic"
        );
        assert!(
            runtime.poll_message().is_none(),
            "one timeout terminal plus one explicit late physical outcome is the complete sequence"
        );
    }

    #[test]
    fn finished_worker_without_envelope_is_reaped_as_exactly_one_worker_lost_terminal() {
        let backend = Arc::new(ScriptedBackend::new(Vec::new()));
        let mut runtime = BackendReanalysisRuntime::new(backend, test_descriptor());
        let job_id = ReanalysisJobId {
            generation: 31,
            structure_revision: 301,
            attempt: 77,
        };
        let request = test_request(1);
        install_finished_worker_without_envelope(&mut runtime, job_id, request.clone());

        let message = wait_for_message(&mut runtime);
        assert_eq!(message.job_id(), job_id);
        assert_eq!(message.kind(), ReanalysisMessageKind::Terminal);
        assert_eq!(message.request(), &request);
        match message
            .error()
            .expect("missing worker output should be a terminal failure")
        {
            ReanalysisJobError::WorkerLost { phase, message } => {
                assert_eq!(*phase, ReanalysisPhase::BackendCall);
                assert!(
                    message.contains("finished without sending"),
                    "worker-loss detail should identify the broken send invariant: {message}"
                );
            }
            other => panic!("expected worker-loss failure, got {other:?}"),
        }
        assert!(
            runtime
                .last_error()
                .is_some_and(|error| error.contains("worker was lost")),
            "a non-cancelled worker-loss invariant failure is fresh operational evidence"
        );
        assert_eq!(
            runtime.last_provenance(),
            Some(runtime.backend_descriptor())
        );
        assert!(
            runtime.poll_message().is_none(),
            "worker-loss supervision must consume the job's one terminal slot"
        );
    }

    #[test]
    fn result_channel_disconnect_is_reported_as_worker_loss_exactly_once() {
        let backend = Arc::new(ScriptedBackend::new(Vec::new()));
        let mut runtime = BackendReanalysisRuntime::new(backend, test_descriptor());
        let job_id = ReanalysisJobId {
            generation: 32,
            structure_revision: 302,
            attempt: 78,
        };
        let request = test_request(1);
        install_finished_worker_without_envelope(&mut runtime, job_id, request.clone());

        // The production type keeps a root sender for its whole lifetime, so a
        // receiver-level disconnect should be impossible. Replace and drop it
        // here specifically to exercise the defensive invariant fallback.
        let (orphan_sender, _orphan_receiver) = mpsc::channel();
        let original_sender = std::mem::replace(&mut runtime.sender, orphan_sender);
        drop(original_sender);

        let message = wait_for_message(&mut runtime);
        assert_eq!(message.job_id(), job_id);
        assert_eq!(message.kind(), ReanalysisMessageKind::Terminal);
        assert_eq!(message.request(), &request);
        match message
            .error()
            .expect("channel invariant failure should be a terminal failure")
        {
            ReanalysisJobError::WorkerLost { phase, message } => {
                assert_eq!(*phase, ReanalysisPhase::BackendCall);
                assert!(
                    message.contains("result channel disconnected"),
                    "channel-loss detail should be explicit: {message}"
                );
            }
            other => panic!("expected channel worker-loss failure, got {other:?}"),
        }
        assert!(
            runtime.poll_message().is_none(),
            "the disconnected-channel fallback must be latched rather than duplicating terminals"
        );
    }

    #[test]
    fn drop_requests_cancellation_and_detaches_instead_of_hanging() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let (observed_tx, observed_rx) = mpsc::channel();
        let backend = Arc::new(CancellationProbeBackend::new(
            Arc::clone(&entered),
            Arc::clone(&release),
            observed_tx,
            BackendError::Cancelled,
        ));

        {
            let mut runtime = BackendReanalysisRuntime::new(backend, test_descriptor());
            runtime
                .start_job(100, 101, test_request(1))
                .expect("test job should start");
            entered.wait();
            drop(runtime);
            // If drop incorrectly joined the active worker this test would
            // deadlock here because the backend is still waiting at `release`.
        }

        release.wait();
        assert!(
            observed_rx
                .recv()
                .expect("detached worker should observe the cancellation flag"),
            "runtime drop must request cooperative cancellation"
        );
    }
}
