//! Standalone asynchronous single-point analysis jobs.
//!
//! This module is deliberately independent of the velocity-Verlet integration
//! worker. It exists for computations that need one immutable electronic-
//! structure analysis without committing a dynamics step, such as a future
//! paused reanalysis/connectivity refresh or a manual bond-formation recompute.
//! The worker has no scene access and performs no authoritative commit: every
//! result is returned with the exact job token plus caller-supplied calculation
//! generation and structure revision so the caller remains responsible for
//! staleness decisions.
//!
//! Supervision semantics are intentionally conservative:
//!
//! * at most one worker-thread job is owned by a runtime at a time;
//! * cancellation is cooperative through the [`AtomicBool`] already accepted by
//!   [`QuantumBackend::calculate_single_point`];
//! * success, backend failure and worker panic each produce exactly one
//!   terminal [`SinglePointJobMessage`] for the started job;
//! * cancellation is coherent at the observation boundary: when a cancellation
//!   request was accepted before the worker outcome was classified, a
//!   completed success is surfaced as cancellation rather than as committable
//!   scientific output;
//! * the wall-clock watchdog is supervision only. It requests cancellation and
//!   reports an explicit timeout, but it cannot force-kill an already-running
//!   in-process backend call. To avoid hidden overlapping quantum calculations,
//!   the runtime refuses to start a replacement while that unresponsive OS
//!   worker is still running;
//! * a physical outcome arriving after a watchdog/supervision terminal is
//!   returned as [`SinglePointMessageKind::LateAfterTerminal`], never as a
//!   second committable terminal and never silently discarded; and
//! * dropping the runtime requests cancellation and detaches the OS worker
//!   rather than joining it. Drop therefore cannot block on a quantum chemistry
//!   subprocess, but also cannot force that detached worker to stop.
//!
//! `catch_unwind` covers ordinary unwinding panics in the in-process worker. It
//! fundamentally cannot report `panic = "abort"` or a foreign runtime abort,
//! because the whole process is already terminating. The runtime also keeps the
//! multi-producer channel open for its own lifetime, so receiver-level
//! disconnection is not expected while the runtime exists; if that invariant or
//! the worker-send invariant is ever broken, polling synthesizes one explicitly
//! labelled worker-loss failure rather than hanging or inventing scientific
//! output.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::backend::{BackendError, QuantumBackend, SinglePointOutput, SinglePointRequest};
use crate::i18n::{tr, tr_args};

/// Default wall-clock supervision deadline for one asynchronous analysis job.
///
/// The pinned production adapters normally impose their own 120 s subprocess
/// deadline. This later deadline exists for adapter/thread failures that prevent
/// even that subprocess supervision from completing. It is not a scientific or
/// backend timeout and does not force-cancel the in-process worker. Callers that
/// intentionally configure a longer backend calculation deadline should also
/// configure a longer supervision watchdog rather than treating this default as
/// part of the scientific method.
pub const SINGLE_POINT_ANALYSIS_WATCHDOG_TIMEOUT: Duration = Duration::from_secs(180);

/// Runtime-local monotonic token for one standalone single-point analysis job.
///
/// Tokens start at one and increase for every successfully spawned job in one
/// runtime. They are intentionally independent of dynamics-step calculation
/// tokens: no integration-step ordering or retry semantics are implied.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SinglePointJobToken(u64);

impl SinglePointJobToken {
    /// Raw monotonic nonzero value.
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for SinglePointJobToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "single-point-job-{}", self.0)
    }
}

/// Whether a worker outcome is the job's one authoritative terminal message or
/// an explicitly stale late physical outcome.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SinglePointMessageKind {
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

/// Terminal computation outcome for one single-point analysis job.
#[derive(Clone, Debug)]
pub enum SinglePointJobOutcome {
    /// The backend returned output that passed shape/finiteness validation and
    /// explicitly reported convergence. This is still only output for the
    /// immutable input attribution carried by the message; it is not evidence
    /// that the caller's current scene is unchanged.
    Succeeded(SinglePointOutput),
    /// No usable scientific output was produced. Cancellation is control flow,
    /// while backend and supervision failures are honestly labelled.
    Failed(SinglePointJobError),
}

impl SinglePointJobOutcome {
    /// Whether this outcome is a validated successful backend output.
    pub const fn is_success(&self) -> bool {
        matches!(self, Self::Succeeded(_))
    }

    /// Successful output, when present.
    pub const fn output(&self) -> Option<&SinglePointOutput> {
        match self {
            Self::Succeeded(output) => Some(output),
            Self::Failed(_) => None,
        }
    }

    /// Failure detail, when present.
    pub const fn error(&self) -> Option<&SinglePointJobError> {
        match self {
            Self::Succeeded(_) => None,
            Self::Failed(error) => Some(error),
        }
    }
}

/// Failure detail for one standalone single-point analysis job.
#[derive(Clone, Debug)]
pub enum SinglePointJobError {
    /// Exact backend error, or an output-contract validation error produced
    /// before the output was allowed to become a success.
    Backend(BackendError),
    /// Cooperative cancellation was observed before completion, including the
    /// final post-backend checkpoint. Cancellation is lifecycle control flow,
    /// not scientific evidence of backend failure.
    Cancelled,
    /// The in-process worker panicked and the panic was caught while unwinding.
    WorkerPanic(String),
    /// The worker thread/channel invariant was broken before a terminal worker
    /// outcome could be produced. The detail says exactly what supervision
    /// observed; no backend result is inferred.
    WorkerLost(String),
    /// No terminal outcome was produced within the supervision deadline. The
    /// worker remains constrained by cooperative cancellation only and cannot
    /// be force-cancelled while running inside the process.
    WatchdogTimeout {
        /// Supervision deadline that expired.
        timeout: Duration,
    },
}

impl fmt::Display for SinglePointJobError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::Backend(source) => {
                let source = source.to_string();
                tr_args(
                    "single-point-error-backend",
                    &crate::i18n_args!("source" => source),
                )
            }
            Self::Cancelled => tr("single-point-error-cancelled"),
            Self::WorkerPanic(message) => tr_args(
                "single-point-error-worker-panic",
                &crate::i18n_args!("message" => message.as_str()),
            ),
            Self::WorkerLost(message) => tr_args(
                "single-point-error-worker-lost",
                &crate::i18n_args!("message" => message.as_str()),
            ),
            Self::WatchdogTimeout { timeout } => {
                let timeout = format!("{timeout:?}");
                tr_args(
                    "single-point-error-watchdog-timeout",
                    &crate::i18n_args!("timeout" => timeout),
                )
            }
        };
        f.write_str(&text)
    }
}

impl std::error::Error for SinglePointJobError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Backend(source) => Some(source),
            _ => None,
        }
    }
}

impl SinglePointJobError {
    /// Whether this failure represents cooperative cancellation rather than a
    /// scientific/backend failure.
    pub const fn is_cancellation(&self) -> bool {
        matches!(self, Self::Cancelled)
    }
}

/// Tokened and revisioned message produced by the asynchronous worker runtime.
///
/// The calculation generation and structure revision are opaque caller-owned
/// attribution values. The runtime intentionally does not compare them with a
/// scene or controller because it has no access to either. Callers must compare
/// all three attribution fields before committing anything. A message can be
/// perfectly valid for its immutable input and still be stale for the caller's
/// current scene.
#[derive(Clone, Debug)]
pub struct SinglePointJobMessage {
    job_token: SinglePointJobToken,
    calculation_generation: u64,
    structure_revision: u64,
    kind: SinglePointMessageKind,
    outcome: SinglePointJobOutcome,
}

impl SinglePointJobMessage {
    /// Runtime-local monotonic job token.
    pub const fn job_token(&self) -> SinglePointJobToken {
        self.job_token
    }

    /// Caller-supplied calculation generation captured when the job started.
    pub const fn calculation_generation(&self) -> u64 {
        self.calculation_generation
    }

    /// Caller-supplied structure revision captured when the job started.
    pub const fn structure_revision(&self) -> u64 {
        self.structure_revision
    }

    /// Whether this is the one terminal message or a stale late outcome.
    pub const fn kind(&self) -> SinglePointMessageKind {
        self.kind
    }

    /// Whether this is the job's one authoritative terminal message.
    pub const fn is_terminal(&self) -> bool {
        matches!(self.kind, SinglePointMessageKind::Terminal)
    }

    /// Whether this is a late physical worker outcome after terminal
    /// supervision. Such a message is stale by construction.
    pub const fn is_late_after_terminal(&self) -> bool {
        matches!(self.kind, SinglePointMessageKind::LateAfterTerminal)
    }

    /// Computation or supervision outcome carried by this message.
    pub const fn outcome(&self) -> &SinglePointJobOutcome {
        &self.outcome
    }
}

/// Error returned when a single-point analysis job cannot be started.
#[derive(Debug)]
pub enum StartSinglePointJobError {
    /// The runtime still owns an unfinished worker whose terminal outcome has
    /// not yet been produced.
    JobAlreadyActive {
        /// Token of the active job.
        active_token: SinglePointJobToken,
    },
    /// A terminal outcome has already been emitted, but the OS worker is still
    /// running. This most commonly follows watchdog supervision of an
    /// unresponsive worker. Starting another backend invocation now would hide
    /// overlapping quantum calculations, so the runtime refuses.
    WorkerStillRunning {
        /// Token of the physically running worker.
        active_token: SinglePointJobToken,
    },
    /// The runtime-local token counter is exhausted. This is practically
    /// unreachable but is explicit rather than wrapping tokens.
    TokenExhausted,
    /// The operating system refused to create the worker thread.
    SpawnFailed {
        /// Operating-system thread-spawn error.
        source: io::Error,
    },
}

impl fmt::Display for StartSinglePointJobError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::JobAlreadyActive { active_token } => {
                let active_token = active_token.to_string();
                tr_args(
                    "single-point-error-start-job-already-active",
                    &crate::i18n_args!("active-token" => active_token),
                )
            }
            Self::WorkerStillRunning { active_token } => {
                let active_token = active_token.to_string();
                tr_args(
                    "single-point-error-start-worker-still-running",
                    &crate::i18n_args!("active-token" => active_token),
                )
            }
            Self::TokenExhausted => tr("single-point-error-start-token-exhausted"),
            Self::SpawnFailed { source } => {
                let source = source.to_string();
                tr_args(
                    "single-point-error-start-spawn-failed",
                    &crate::i18n_args!("source" => source),
                )
            }
        };
        f.write_str(&text)
    }
}

impl std::error::Error for StartSinglePointJobError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::SpawnFailed { source } => Some(source),
            _ => None,
        }
    }
}

/// Runtime token and caller-owned staleness attribution for one analysis job.
///
/// These values are copied together into the worker and every resulting message;
/// grouping them keeps the spawn boundary from depending on positional argument order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SinglePointJobAttribution {
    token: SinglePointJobToken,
    calculation_generation: u64,
    structure_revision: u64,
}

/// Physical worker outcome plus the timestamp used for watchdog attribution.
struct SinglePointWorkerEnvelope {
    job_token: SinglePointJobToken,
    calculation_generation: u64,
    structure_revision: u64,
    outcome: SinglePointJobOutcome,
    completed_at: Instant,
}

/// Publicly visible message plus the cancellation attribution captured when
/// its worker outcome was classified. Keeping this attribution beside the
/// pending message is what makes cancellation coherent at the observation
/// boundary without letting the defensive worker-handle drop retroactively
/// mark every finished job as cancelled.
struct PendingSinglePointMessage {
    message: SinglePointJobMessage,
    cancellation_requested: bool,
}

/// Private deterministic test seam. Production jobs install no hooks.
#[derive(Default)]
struct SinglePointWorkerHooks {
    after_terminal_send: Option<Box<dyn FnOnce() + Send>>,
}

/// Mutable runtime state protected as one unit so terminal attribution,
/// pending ordering and worker ownership cannot diverge.
struct SinglePointRuntimeState {
    worker: Option<RunningSinglePointJob>,
    reaped_jobs: BTreeMap<SinglePointJobToken, ReapedJobMetadata>,
    terminal_tokens: BTreeSet<SinglePointJobToken>,
    pending_messages: VecDeque<PendingSinglePointMessage>,
    next_token_raw: u64,
    channel_disconnect_observed: bool,
}

impl SinglePointRuntimeState {
    fn new() -> Self {
        Self {
            worker: None,
            reaped_jobs: BTreeMap::new(),
            terminal_tokens: BTreeSet::new(),
            pending_messages: VecDeque::new(),
            next_token_raw: 1,
            channel_disconnect_observed: false,
        }
    }
}

/// Deadline and cancellation metadata retained after a finished OS thread is
/// joined but before its already queued physical outcome is classified.
struct ReapedJobMetadata {
    deadline: Instant,
    cancellation_requested: bool,
}

/// Record of joining a finished worker. The physical channel is checked again
/// before this becomes a worker-loss terminal.
struct ReapedJoinRecord {
    token: SinglePointJobToken,
    calculation_generation: u64,
    structure_revision: u64,
    cancellation_requested: bool,
    join_panicked: bool,
}

/// Handle/state for the one worker thread currently owned by the runtime.
///
/// Dropping this handle never joins. Rust detaches a dropped [`JoinHandle`];
/// the runtime's own drop implementation requests cancellation first.
struct RunningSinglePointJob {
    token: SinglePointJobToken,
    calculation_generation: u64,
    structure_revision: u64,
    cancel: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<()>>,
    deadline: Instant,
    terminal_emitted: bool,
}

impl RunningSinglePointJob {
    fn spawn(
        backend: Arc<dyn QuantumBackend>,
        request: SinglePointRequest,
        attribution: SinglePointJobAttribution,
        deadline: Instant,
        sender: mpsc::Sender<SinglePointWorkerEnvelope>,
        hooks: SinglePointWorkerHooks,
    ) -> io::Result<Self> {
        let cancel = Arc::new(AtomicBool::new(false));
        let input = SinglePointWorkerInput {
            backend,
            request,
            attribution,
            sender,
            cancel: Arc::clone(&cancel),
            hooks,
        };
        let thread_name = format!("single-point-analysis-{}", attribution.token.get());
        let join_handle = thread::Builder::new()
            .name(thread_name)
            .spawn(move || run_single_point_worker(input))?;

        Ok(Self {
            token: attribution.token,
            calculation_generation: attribution.calculation_generation,
            structure_revision: attribution.structure_revision,
            cancel,
            join_handle: Some(join_handle),
            deadline,
            terminal_emitted: false,
        })
    }

    /// Requests cooperative cancellation. This is idempotent and nonblocking.
    fn request_cancellation(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    /// Whether the OS thread has finished. A finished worker can still have an
    /// undrained physical channel outcome.
    fn is_finished(&self) -> bool {
        self.join_handle
            .as_ref()
            .is_none_or(JoinHandle::is_finished)
    }

    fn join(mut self) -> thread::Result<()> {
        let Some(join_handle) = self.join_handle.take() else {
            return Ok(());
        };
        join_handle.join()
    }
}

impl Drop for RunningSinglePointJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
    }
}

/// Standalone asynchronous single-point analysis coordinator.
///
/// The runtime clones/owns the supplied backend object but has no chemical
/// scene, no simulation controller and no connectivity state. It therefore
/// cannot and does not commit results. It starts at most one worker-thread job
/// at a time. Even after a watchdog terminal is emitted, a replacement start is
/// refused until the unresponsive OS worker exits; this makes the no-overlap
/// guarantee honest rather than merely logical bookkeeping.
pub struct SinglePointAnalysisRuntime {
    backend: Arc<dyn QuantumBackend>,
    sender: mpsc::Sender<SinglePointWorkerEnvelope>,
    receiver: Mutex<mpsc::Receiver<SinglePointWorkerEnvelope>>,
    state: Mutex<SinglePointRuntimeState>,
    watchdog_timeout: Duration,
}

impl SinglePointAnalysisRuntime {
    /// Constructs a runtime using [`SINGLE_POINT_ANALYSIS_WATCHDOG_TIMEOUT`].
    pub fn new(backend: Arc<dyn QuantumBackend>) -> Self {
        Self::with_watchdog_timeout(backend, SINGLE_POINT_ANALYSIS_WATCHDOG_TIMEOUT)
    }

    /// Constructs a runtime with an explicit supervision watchdog.
    ///
    /// A zero duration is accepted and means that a job is immediately eligible
    /// for watchdog supervision on the next poll. This is occasionally useful
    /// for deterministic supervision tests but is not a useful production
    /// setting. The watchdog is independent of any adapter-internal subprocess
    /// timeout.
    pub fn with_watchdog_timeout(
        backend: Arc<dyn QuantumBackend>,
        watchdog_timeout: Duration,
    ) -> Self {
        let (sender, receiver) = mpsc::channel();
        Self {
            backend,
            sender,
            receiver: Mutex::new(receiver),
            state: Mutex::new(SinglePointRuntimeState::new()),
            watchdog_timeout,
        }
    }

    /// Starts one immutable single-point request.
    ///
    /// `calculation_generation` and `structure_revision` are opaque caller-
    /// supplied staleness attribution values. They are copied into every
    /// message for this job and are never interpreted or updated here.
    ///
    /// An already finished worker is reaped before checking the one-worker
    /// invariant. If a terminal outcome was emitted for a worker that still has
    /// not exited (most importantly an unresponsive worker after watchdog
    /// supervision), this method returns
    /// [`StartSinglePointJobError::WorkerStillRunning`] rather than overlapping
    /// another backend invocation.
    pub fn start_job(
        &mut self,
        request: SinglePointRequest,
        calculation_generation: u64,
        structure_revision: u64,
    ) -> Result<SinglePointJobToken, StartSinglePointJobError> {
        self.start_job_with_worker_hooks(
            request,
            calculation_generation,
            structure_revision,
            SinglePointWorkerHooks::default(),
        )
    }

    fn start_job_with_worker_hooks(
        &mut self,
        request: SinglePointRequest,
        calculation_generation: u64,
        structure_revision: u64,
        hooks: SinglePointWorkerHooks,
    ) -> Result<SinglePointJobToken, StartSinglePointJobError> {
        let mut state = lock_unpoisoned(&self.state);
        self.supervise_locked(&mut state);

        if let Some(worker) = state.worker.as_ref() {
            return Err(if worker.terminal_emitted {
                StartSinglePointJobError::WorkerStillRunning {
                    active_token: worker.token,
                }
            } else {
                StartSinglePointJobError::JobAlreadyActive {
                    active_token: worker.token,
                }
            });
        }

        let raw_token = state.next_token_raw;
        if raw_token == u64::MAX {
            return Err(StartSinglePointJobError::TokenExhausted);
        }
        let token = SinglePointJobToken(raw_token);
        let attribution = SinglePointJobAttribution {
            token,
            calculation_generation,
            structure_revision,
        };
        let started = Instant::now();
        let deadline = started + self.watchdog_timeout;
        let running = RunningSinglePointJob::spawn(
            Arc::clone(&self.backend),
            request,
            attribution,
            deadline,
            self.sender.clone(),
            hooks,
        )
        .map_err(|source| StartSinglePointJobError::SpawnFailed { source })?;

        state.next_token_raw = raw_token
            .checked_add(1)
            .expect("token exhaustion was checked before spawn");
        state.worker = Some(running);
        Ok(token)
    }

    /// Requests cancellation of the active unfinished worker, regardless of
    /// token. Returns `false` when no cancellable active worker exists.
    ///
    /// This is cooperative and nonblocking. The later terminal message remains
    /// tokened and observable; cancellation does not erase attribution.
    pub fn cancel_active(&self) -> bool {
        let state = lock_unpoisoned(&self.state);
        state
            .worker
            .as_ref()
            .filter(|worker| !worker.terminal_emitted && !worker.is_finished())
            .map(|worker| {
                worker.request_cancellation();
                true
            })
            .unwrap_or(false)
    }

    /// Requests cancellation only when the active unfinished worker has exactly
    /// `token`.
    pub fn cancel_job(&self, token: SinglePointJobToken) -> bool {
        let state = lock_unpoisoned(&self.state);
        state
            .worker
            .as_ref()
            .filter(|worker| {
                !worker.terminal_emitted && !worker.is_finished() && worker.token == token
            })
            .map(|worker| {
                worker.request_cancellation();
                true
            })
            .unwrap_or(false)
    }

    /// Token of the unfinished job whose terminal outcome has not yet been
    /// emitted, if any.
    pub fn active_token(&self) -> Option<SinglePointJobToken> {
        let state = lock_unpoisoned(&self.state);
        state
            .worker
            .as_ref()
            .filter(|worker| !worker.terminal_emitted && !worker.is_finished())
            .map(|worker| worker.token)
    }

    /// Whether an unfinished job whose terminal outcome has not yet been
    /// emitted exists.
    pub fn has_active_job(&self) -> bool {
        self.active_token().is_some()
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

    /// Polls at most one message without blocking.
    ///
    /// Messages are returned in channel/supervision order. Exactly one
    /// [`SinglePointMessageKind::Terminal`] message is ever produced per
    /// successfully spawned job while this runtime remains alive. A late
    /// physical worker outcome after a supervision terminal is returned
    /// separately as [`SinglePointMessageKind::LateAfterTerminal`] so callers
    /// can log or inspect it without treating it as a fresh committable result.
    pub fn poll_message(&mut self) -> Option<SinglePointJobMessage> {
        let mut state = lock_unpoisoned(&self.state);
        self.supervise_locked(&mut state);
        state
            .pending_messages
            .pop_front()
            .map(apply_cancellation_coherence)
    }

    /// Drains all currently available messages in channel/supervision order.
    pub fn drain_messages(&mut self) -> Vec<SinglePointJobMessage> {
        let mut messages = Vec::new();
        while let Some(message) = self.poll_message() {
            messages.push(message);
        }
        messages
    }

    /// Advances supervision, ingests all currently available physical outcomes
    /// in channel order, reaps a finished worker, and applies the watchdog.
    fn supervise_locked(&self, state: &mut SinglePointRuntimeState) {
        self.ingest_available_envelopes(state);

        let reaped_join = reap_finished_worker(state);
        // A worker can send after the first drain but before thread completion.
        // Joining a finished thread synchronizes with it, so this second drain
        // observes such a send before deciding that the worker was lost.
        self.ingest_available_envelopes(state);

        if let Some(reaped) = reaped_join
            && !state.terminal_tokens.contains(&reaped.token)
        {
            state.reaped_jobs.remove(&reaped.token);
            let detail = if reaped.join_panicked {
                "worker thread panicked or terminated outside the protected calculation before sending its terminal outcome".to_owned()
            } else {
                "worker thread finished without sending its terminal outcome; the result channel invariant was broken".to_owned()
            };
            push_terminal_message(
                state,
                reaped.token,
                reaped.calculation_generation,
                reaped.structure_revision,
                SinglePointJobOutcome::Failed(SinglePointJobError::WorkerLost(detail)),
                reaped.cancellation_requested,
            );
        }

        self.enforce_watchdog_locked(state);
    }

    /// Moves all currently queued physical worker outcomes into public pending
    /// messages, preserving channel order. A physical outcome after the job's
    /// deadline causes the timeout terminal to be queued first and the physical
    /// outcome to follow as explicitly late.
    fn ingest_available_envelopes(&self, state: &mut SinglePointRuntimeState) {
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
    fn enforce_watchdog_locked(&self, state: &mut SinglePointRuntimeState) {
        let now = Instant::now();
        let (token, calculation_generation, structure_revision) = {
            let Some(worker) = state.worker.as_mut() else {
                return;
            };
            if worker.terminal_emitted || now < worker.deadline {
                return;
            }
            worker.request_cancellation();
            worker.terminal_emitted = true;
            (
                worker.token,
                worker.calculation_generation,
                worker.structure_revision,
            )
        };

        push_terminal_message(
            state,
            token,
            calculation_generation,
            structure_revision,
            SinglePointJobOutcome::Failed(SinglePointJobError::WatchdogTimeout {
                timeout: self.watchdog_timeout,
            }),
            true,
        );
    }
}

impl Drop for SinglePointAnalysisRuntime {
    fn drop(&mut self) {
        if let Some(worker) = lock_unpoisoned(&self.state).worker.as_ref() {
            worker.request_cancellation();
        }
        // Dropping the join handle detaches the OS thread. There is deliberately
        // no join here: drop must never block on a backend subprocess.
    }
}

impl fmt::Debug for SinglePointAnalysisRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = lock_unpoisoned(&self.state);
        let active_token = state
            .worker
            .as_ref()
            .filter(|worker| !worker.terminal_emitted && !worker.is_finished())
            .map(|worker| worker.token);
        let worker_thread_busy = state
            .worker
            .as_ref()
            .is_some_and(|worker| !worker.is_finished());
        f.debug_struct("SinglePointAnalysisRuntime")
            .field("active_token", &active_token)
            .field("worker_thread_busy", &worker_thread_busy)
            .field("watchdog_timeout", &self.watchdog_timeout)
            .field("pending_message_count", &state.pending_messages.len())
            .finish_non_exhaustive()
    }
}

/// Joins an already-finished worker and retains deadline metadata until its
/// queued physical outcome is classified. No blocking join is performed for an
/// unfinished worker.
fn reap_finished_worker(state: &mut SinglePointRuntimeState) -> Option<ReapedJoinRecord> {
    if !state
        .worker
        .as_ref()
        .is_some_and(RunningSinglePointJob::is_finished)
    {
        return None;
    }

    let worker = state
        .worker
        .take()
        .expect("worker finish state was just checked");
    let token = worker.token;
    let calculation_generation = worker.calculation_generation;
    let structure_revision = worker.structure_revision;
    let deadline = worker.deadline;
    // Capture attribution before join/drop: dropping the handle defensively
    // requests cancellation and must not reattribute an already completed job.
    let cancellation_requested = worker.cancel.load(Ordering::Relaxed);
    let join_result = worker.join();

    if !state.terminal_tokens.contains(&token) {
        state.reaped_jobs.insert(
            token,
            ReapedJobMetadata {
                deadline,
                cancellation_requested,
            },
        );
    }

    Some(ReapedJoinRecord {
        token,
        calculation_generation,
        structure_revision,
        cancellation_requested,
        join_panicked: join_result.is_err(),
    })
}

/// Classifies one physical worker outcome. Exactly one terminal is emitted for
/// a token; subsequent physical outcomes for that token are explicit late
/// evidence rather than replacement results.
fn handle_worker_envelope(
    state: &mut SinglePointRuntimeState,
    envelope: SinglePointWorkerEnvelope,
    watchdog_timeout: Duration,
) {
    let token = envelope.job_token;
    let calculation_generation = envelope.calculation_generation;
    let structure_revision = envelope.structure_revision;
    let outcome = envelope.outcome;
    let cancellation_requested = state
        .worker
        .as_ref()
        .filter(|worker| worker.token == token)
        .map(|worker| worker.cancel.load(Ordering::Relaxed))
        .or_else(|| {
            state
                .reaped_jobs
                .get(&token)
                .map(|metadata| metadata.cancellation_requested)
        })
        .unwrap_or(false);

    if state.terminal_tokens.contains(&token) {
        push_late_message(
            state,
            token,
            calculation_generation,
            structure_revision,
            outcome,
            cancellation_requested,
        );
        return;
    }

    let deadline = state
        .worker
        .as_ref()
        .filter(|worker| worker.token == token)
        .map(|worker| worker.deadline)
        .or_else(|| {
            state
                .reaped_jobs
                .get(&token)
                .map(|metadata| metadata.deadline)
        });

    let completed_after_deadline =
        deadline.is_some_and(|deadline| envelope.completed_at > deadline);
    if completed_after_deadline {
        if let Some(worker) = state.worker.as_mut().filter(|worker| worker.token == token) {
            worker.request_cancellation();
            worker.terminal_emitted = true;
        }
        push_terminal_message(
            state,
            token,
            calculation_generation,
            structure_revision,
            SinglePointJobOutcome::Failed(SinglePointJobError::WatchdogTimeout {
                timeout: watchdog_timeout,
            }),
            true,
        );
        push_late_message(
            state,
            token,
            calculation_generation,
            structure_revision,
            outcome,
            cancellation_requested,
        );
        return;
    }

    if let Some(worker) = state.worker.as_mut().filter(|worker| worker.token == token) {
        worker.terminal_emitted = true;
    }
    state.reaped_jobs.remove(&token);
    push_terminal_message(
        state,
        token,
        calculation_generation,
        structure_revision,
        outcome,
        cancellation_requested,
    );
}

/// Records a receiver-level channel disconnection once. This is not expected
/// while the runtime holds its sender, but the fallback is explicit if the
/// invariant is ever broken.
fn observe_channel_disconnect(state: &mut SinglePointRuntimeState) {
    if state.channel_disconnect_observed {
        return;
    }
    state.channel_disconnect_observed = true;

    let attribution = state.worker.as_mut().and_then(|worker| {
        if worker.terminal_emitted {
            None
        } else {
            worker.request_cancellation();
            worker.terminal_emitted = true;
            Some((
                worker.token,
                worker.calculation_generation,
                worker.structure_revision,
            ))
        }
    });
    if let Some((token, calculation_generation, structure_revision)) = attribution {
        push_terminal_message(
            state,
            token,
            calculation_generation,
            structure_revision,
            SinglePointJobOutcome::Failed(SinglePointJobError::WorkerLost(
                "single-point result channel disconnected before the worker's terminal outcome"
                    .to_owned(),
            )),
            true,
        );
    }
}

fn push_terminal_message(
    state: &mut SinglePointRuntimeState,
    job_token: SinglePointJobToken,
    calculation_generation: u64,
    structure_revision: u64,
    outcome: SinglePointJobOutcome,
    cancellation_requested: bool,
) {
    if !state.terminal_tokens.insert(job_token) {
        debug_assert!(
            false,
            "single-point supervision attempted to emit a duplicate terminal for {job_token}"
        );
        return;
    }
    state.pending_messages.push_back(PendingSinglePointMessage {
        message: SinglePointJobMessage {
            job_token,
            calculation_generation,
            structure_revision,
            kind: SinglePointMessageKind::Terminal,
            outcome,
        },
        cancellation_requested,
    });
}

fn push_late_message(
    state: &mut SinglePointRuntimeState,
    job_token: SinglePointJobToken,
    calculation_generation: u64,
    structure_revision: u64,
    outcome: SinglePointJobOutcome,
    cancellation_requested: bool,
) {
    state.pending_messages.push_back(PendingSinglePointMessage {
        message: SinglePointJobMessage {
            job_token,
            calculation_generation,
            structure_revision,
            kind: SinglePointMessageKind::LateAfterTerminal,
            outcome,
        },
        cancellation_requested,
    });
}

/// Applies the observation-boundary cancellation rule to one classified
/// message. Terminal successes are the only outcomes rewritten: late physical
/// outcomes are non-committable evidence by kind, and genuine failure detail is
/// more useful than replacing it with control-flow bookkeeping.
fn apply_cancellation_coherence(pending: PendingSinglePointMessage) -> SinglePointJobMessage {
    let PendingSinglePointMessage {
        mut message,
        cancellation_requested,
    } = pending;
    if cancellation_requested
        && message.is_terminal()
        && matches!(message.outcome, SinglePointJobOutcome::Succeeded(_))
    {
        message.outcome = SinglePointJobOutcome::Failed(SinglePointJobError::Cancelled);
    }
    message
}

struct SinglePointWorkerInput {
    backend: Arc<dyn QuantumBackend>,
    request: SinglePointRequest,
    attribution: SinglePointJobAttribution,
    sender: mpsc::Sender<SinglePointWorkerEnvelope>,
    cancel: Arc<AtomicBool>,
    hooks: SinglePointWorkerHooks,
}

/// Runs the one job owned by one OS worker thread.
///
/// The send is the final statement and happens at most once. A send failure
/// means the runtime/receiver was dropped; there is no secondary commit to roll
/// back. Ordinary calculation panics are converted into the one terminal
/// outcome instead of escaping the worker unobserved.
fn run_single_point_worker(input: SinglePointWorkerInput) {
    let attribution = input.attribution;
    let job_token = attribution.token;
    let calculation_generation = attribution.calculation_generation;
    let structure_revision = attribution.structure_revision;

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        compute_single_point_outcome(
            input.backend.as_ref(),
            &input.request,
            input.cancel.as_ref(),
        )
    }))
    .unwrap_or_else(|payload| {
        SinglePointJobOutcome::Failed(SinglePointJobError::WorkerPanic(panic_payload_message(
            payload.as_ref(),
        )))
    });

    // Final cancellation checkpoint. Even a backend that completed successfully
    // but did not observe the flag in time is not reported as a committable
    // success after cancellation was requested before completion.
    let outcome = match outcome {
        SinglePointJobOutcome::Succeeded(_) if input.cancel.load(Ordering::Relaxed) => {
            SinglePointJobOutcome::Failed(SinglePointJobError::Cancelled)
        }
        outcome => outcome,
    };

    let _ = input.sender.send(SinglePointWorkerEnvelope {
        job_token,
        calculation_generation,
        structure_revision,
        outcome,
        completed_at: Instant::now(),
    });

    if let Some(hook) = input.hooks.after_terminal_send {
        hook();
    }
}

/// Performs and validates the blocking backend calculation. No positions are
/// integrated and no connectivity or scene state is mutated here.
fn compute_single_point_outcome(
    backend: &dyn QuantumBackend,
    request: &SinglePointRequest,
    cancel: &AtomicBool,
) -> SinglePointJobOutcome {
    if cancel.load(Ordering::Relaxed) {
        return SinglePointJobOutcome::Failed(SinglePointJobError::Cancelled);
    }

    let output = match backend.calculate_single_point(request, cancel) {
        Ok(output) => output,
        Err(BackendError::Cancelled) => {
            return SinglePointJobOutcome::Failed(SinglePointJobError::Cancelled);
        }
        Err(error) => {
            return SinglePointJobOutcome::Failed(SinglePointJobError::Backend(error));
        }
    };

    if let Err(error) = output.validate_for_atom_count(request.atoms().len()) {
        return SinglePointJobOutcome::Failed(SinglePointJobError::Backend(error));
    }

    if !output.converged() {
        let atom_count = request.atoms().len().to_string();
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
        return SinglePointJobOutcome::Failed(SinglePointJobError::Backend(
            BackendError::NonConverged(message),
        ));
    }

    SinglePointJobOutcome::Succeeded(output)
}

fn panic_payload_message(payload: &(dyn Any + Send + 'static)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::Condvar;

    use crate::backend::{BackendDescriptor, BackendGeometryAtom, BackendKind};
    use crate::domain::{AtomId, Position};

    const TEST_GENERATION: u64 = 41;
    const TEST_REVISION: u64 = 7;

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

    enum ScriptedStep {
        Respond(Result<SinglePointOutput, BackendError>),
        WaitForCancelThen(Result<SinglePointOutput, BackendError>),
        WaitForGateThen {
            gate: Arc<ScriptGate>,
            result: Result<SinglePointOutput, BackendError>,
        },
        Panic(&'static str),
    }

    #[derive(Default)]
    struct ScriptedBackendState {
        steps: VecDeque<ScriptedStep>,
        calls: usize,
        requests: Vec<SinglePointRequest>,
        cancel_seen_at_entry: Vec<bool>,
        cancel_observed_calls: usize,
    }

    /// Deterministic backend test double. It records input/cancellation facts
    /// and then follows the exact scripted behavior for each call.
    struct ScriptedBackend {
        state: Mutex<ScriptedBackendState>,
    }

    impl ScriptedBackend {
        fn new(steps: Vec<ScriptedStep>) -> Self {
            Self {
                state: Mutex::new(ScriptedBackendState {
                    steps: steps.into(),
                    ..ScriptedBackendState::default()
                }),
            }
        }

        fn call_count(&self) -> usize {
            self.state.lock().expect("scripted backend state").calls
        }

        fn requests(&self) -> Vec<SinglePointRequest> {
            self.state
                .lock()
                .expect("scripted backend state")
                .requests
                .clone()
        }

        fn cancel_seen_at_entry(&self) -> Vec<bool> {
            self.state
                .lock()
                .expect("scripted backend state")
                .cancel_seen_at_entry
                .clone()
        }

        fn cancel_observed_calls(&self) -> usize {
            self.state
                .lock()
                .expect("scripted backend state")
                .cancel_observed_calls
        }

        fn note_cancel_observed(&self) {
            self.state
                .lock()
                .expect("scripted backend state")
                .cancel_observed_calls += 1;
        }
    }

    impl QuantumBackend for ScriptedBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Xtb
        }

        fn probe(&self) -> Result<BackendDescriptor, BackendError> {
            Ok(BackendDescriptor::new(
                BackendKind::Xtb,
                Some("scripted-backend".to_owned()),
                "scripted-method",
                Some("test".to_owned()),
                None,
            ))
        }

        fn calculate_single_point(
            &self,
            request: &SinglePointRequest,
            cancel: &AtomicBool,
        ) -> Result<SinglePointOutput, BackendError> {
            let (call, step) = {
                let mut state = self.state.lock().expect("scripted backend state");
                state.calls += 1;
                let call = state.calls;
                state.requests.push(request.clone());
                state
                    .cancel_seen_at_entry
                    .push(cancel.load(Ordering::Relaxed));
                let step = state.steps.pop_front().unwrap_or_else(|| {
                    ScriptedStep::Respond(Err(BackendError::Adapter(format!(
                        "scripted backend received unscripted call {call}"
                    ))))
                });
                (call, step)
            };

            match step {
                ScriptedStep::Respond(result) => result,
                ScriptedStep::WaitForCancelThen(result) => {
                    let started = Instant::now();
                    while !cancel.load(Ordering::Relaxed) {
                        if started.elapsed() > Duration::from_secs(2) {
                            return Err(BackendError::Adapter(format!(
                                "scripted backend call {call} was not cancelled within the test timeout"
                            )));
                        }
                        thread::sleep(Duration::from_millis(1));
                    }
                    self.note_cancel_observed();
                    result
                }
                ScriptedStep::WaitForGateThen { gate, result } => {
                    gate.wait();
                    result
                }
                ScriptedStep::Panic(message) => panic!("{message}"),
            }
        }
    }

    fn test_request() -> SinglePointRequest {
        SinglePointRequest::new(
            vec![BackendGeometryAtom::new(
                AtomId::new(1).expect("nonzero atom id"),
                1,
                "H",
                Position::origin(),
            )],
            0,
            1,
        )
    }

    fn valid_output(energy_hartree: f64) -> SinglePointOutput {
        SinglePointOutput::new(
            energy_hartree,
            vec![[0.0, 0.0, 0.0]],
            None,
            true,
            Some("scripted-backend".to_owned()),
            "scripted-method",
            Some("test".to_owned()),
            Vec::new(),
        )
    }

    fn runtime_for(backend: Arc<ScriptedBackend>) -> SinglePointAnalysisRuntime {
        let backend: Arc<dyn QuantumBackend> = backend;
        SinglePointAnalysisRuntime::new(backend)
    }

    fn watchdog_runtime_for(
        backend: Arc<ScriptedBackend>,
        watchdog_timeout: Duration,
    ) -> SinglePointAnalysisRuntime {
        let backend: Arc<dyn QuantumBackend> = backend;
        SinglePointAnalysisRuntime::with_watchdog_timeout(backend, watchdog_timeout)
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

    fn wait_for_backend_call(backend: &ScriptedBackend, call_count: usize) {
        assert!(
            wait_until(|| backend.call_count() >= call_count),
            "backend call {call_count} did not start"
        );
    }

    fn wait_for_message(runtime: &mut SinglePointAnalysisRuntime) -> SinglePointJobMessage {
        for _ in 0..2_500 {
            if let Some(message) = runtime.poll_message() {
                return message;
            }
            thread::sleep(Duration::from_millis(2));
        }
        panic!("timed out waiting for a single-point analysis message")
    }

    fn expect_failure(message: &SinglePointJobMessage) -> &SinglePointJobError {
        match message.outcome() {
            SinglePointJobOutcome::Failed(error) => error,
            SinglePointJobOutcome::Succeeded(_) => {
                panic!("expected a failure outcome, got success")
            }
        }
    }

    fn expect_success(message: &SinglePointJobMessage) -> &SinglePointOutput {
        match message.outcome() {
            SinglePointJobOutcome::Succeeded(output) => output,
            SinglePointJobOutcome::Failed(error) => {
                panic!("expected a success outcome, got {error}")
            }
        }
    }

    #[test]
    fn runtime_is_send_and_sync_for_future_app_integration() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SinglePointAnalysisRuntime>();
    }

    #[test]
    fn success_terminal_carries_output_exact_request_and_attribution() {
        let request = test_request();
        let expected_output = valid_output(-1.25);
        let backend = Arc::new(ScriptedBackend::new(vec![ScriptedStep::Respond(Ok(
            expected_output.clone(),
        ))]));
        let mut runtime = runtime_for(Arc::clone(&backend));

        let token = runtime
            .start_job(request.clone(), TEST_GENERATION, TEST_REVISION)
            .expect("job should start");
        assert_eq!(token.get(), 1);
        assert_eq!(runtime.active_token(), Some(token));

        let message = wait_for_message(&mut runtime);
        assert_eq!(message.job_token(), token);
        assert_eq!(message.calculation_generation(), TEST_GENERATION);
        assert_eq!(message.structure_revision(), TEST_REVISION);
        assert_eq!(message.kind(), SinglePointMessageKind::Terminal);
        assert!(message.is_terminal());
        assert_eq!(expect_success(&message), &expected_output);
        assert_eq!(backend.requests(), vec![request]);
        assert_eq!(backend.cancel_seen_at_entry(), vec![false]);
        assert!(
            runtime.poll_message().is_none(),
            "a successful job must produce exactly one terminal message"
        );
    }

    #[test]
    fn backend_error_is_preserved_as_exactly_one_terminal_failure() {
        let backend = Arc::new(ScriptedBackend::new(vec![ScriptedStep::Respond(Err(
            BackendError::BackendFailed("scripted exact backend failure".to_owned()),
        ))]));
        let mut runtime = runtime_for(backend);
        let token = runtime
            .start_job(test_request(), TEST_GENERATION, TEST_REVISION)
            .expect("job should start");

        let message = wait_for_message(&mut runtime);
        assert_eq!(message.job_token(), token);
        assert!(message.is_terminal());
        match expect_failure(&message) {
            SinglePointJobError::Backend(BackendError::BackendFailed(detail)) => {
                assert_eq!(detail, "scripted exact backend failure");
            }
            other => panic!("expected the exact scripted backend failure, got {other}"),
        }
        assert!(
            runtime.poll_message().is_none(),
            "a failed backend job must not produce a second terminal"
        );
    }

    #[test]
    fn cancellation_is_cooperative_terminal_and_one_active_job_is_enforced() {
        let backend = Arc::new(ScriptedBackend::new(vec![
            ScriptedStep::WaitForCancelThen(Ok(valid_output(-1.0))),
            ScriptedStep::Respond(Ok(valid_output(-2.0))),
        ]));
        let mut runtime = runtime_for(Arc::clone(&backend));
        let first_token = runtime
            .start_job(test_request(), TEST_GENERATION, TEST_REVISION)
            .expect("first job should start");
        wait_for_backend_call(&backend, 1);

        let start_error = runtime
            .start_job(test_request(), TEST_GENERATION, TEST_REVISION)
            .expect_err("a second concurrent job must be rejected");
        assert!(matches!(
            start_error,
            StartSinglePointJobError::JobAlreadyActive { active_token }
                if active_token == first_token
        ));

        assert!(runtime.cancel_job(first_token));
        let message = wait_for_message(&mut runtime);
        assert_eq!(message.job_token(), first_token);
        assert!(message.is_terminal());
        assert!(matches!(
            expect_failure(&message),
            SinglePointJobError::Cancelled
        ));
        assert_eq!(backend.cancel_seen_at_entry(), vec![false]);
        assert_eq!(backend.cancel_observed_calls(), 1);
        assert!(
            runtime.poll_message().is_none(),
            "cancellation must be the one terminal outcome"
        );

        assert!(
            wait_until(|| !runtime.worker_thread_busy()),
            "cancelled worker should finish"
        );
        let second_token = runtime
            .start_job(test_request(), TEST_GENERATION, TEST_REVISION)
            .expect("finished worker must not block a later job");
        assert!(
            second_token.get() > first_token.get(),
            "job tokens must be monotonic"
        );
        let second_message = wait_for_message(&mut runtime);
        assert_eq!(second_message.job_token(), second_token);
        expect_success(&second_message);
    }

    #[test]
    fn backend_cancelled_error_is_normalized_to_control_flow_cancellation() {
        let backend = Arc::new(ScriptedBackend::new(vec![ScriptedStep::Respond(Err(
            BackendError::Cancelled,
        ))]));
        let mut runtime = runtime_for(backend);
        runtime
            .start_job(test_request(), TEST_GENERATION, TEST_REVISION)
            .expect("job should start");

        let message = wait_for_message(&mut runtime);
        assert!(matches!(
            expect_failure(&message),
            SinglePointJobError::Cancelled
        ));
    }

    #[test]
    fn worker_panic_becomes_exactly_one_terminal_panic_message() {
        let backend = Arc::new(ScriptedBackend::new(vec![ScriptedStep::Panic(
            "scripted single-point backend panic",
        )]));
        let mut runtime = runtime_for(backend);
        let token = runtime
            .start_job(test_request(), TEST_GENERATION, TEST_REVISION)
            .expect("job should start");

        let message = wait_for_message(&mut runtime);
        assert_eq!(message.job_token(), token);
        assert!(message.is_terminal());
        match expect_failure(&message) {
            SinglePointJobError::WorkerPanic(detail) => {
                assert!(
                    detail.contains("scripted single-point backend panic"),
                    "panic payload should be preserved, got `{detail}`"
                );
            }
            other => panic!("expected a worker-panic failure, got {other}"),
        }
        assert!(
            runtime.poll_message().is_none(),
            "panic conversion must use the one terminal message slot"
        );
    }

    #[test]
    fn wrong_shape_backend_output_is_rejected_instead_of_committed() {
        let invalid_output = SinglePointOutput::new(
            -1.0,
            Vec::new(),
            None,
            true,
            None,
            "scripted-method",
            None,
            Vec::new(),
        );
        let backend = Arc::new(ScriptedBackend::new(vec![ScriptedStep::Respond(Ok(
            invalid_output,
        ))]));
        let mut runtime = runtime_for(backend);
        runtime
            .start_job(test_request(), TEST_GENERATION, TEST_REVISION)
            .expect("job should start");

        let message = wait_for_message(&mut runtime);
        match expect_failure(&message) {
            SinglePointJobError::Backend(BackendError::InvalidOutput(detail)) => {
                assert!(
                    detail.contains("gradient"),
                    "shape validation detail should be preserved, got `{detail}`"
                );
            }
            other => panic!("expected invalid-output validation failure, got {other}"),
        }
    }

    #[test]
    fn converged_false_output_is_not_reported_as_success() {
        let nonconverged = SinglePointOutput::new(
            -1.0,
            vec![[0.0, 0.0, 0.0]],
            None,
            false,
            Some("scripted-backend".to_owned()),
            "scripted-method",
            Some("test".to_owned()),
            vec!["scripted SCF did not converge".to_owned()],
        );
        let backend = Arc::new(ScriptedBackend::new(vec![ScriptedStep::Respond(Ok(
            nonconverged,
        ))]));
        let mut runtime = runtime_for(backend);
        runtime
            .start_job(test_request(), TEST_GENERATION, TEST_REVISION)
            .expect("job should start");

        let message = wait_for_message(&mut runtime);
        match expect_failure(&message) {
            SinglePointJobError::Backend(BackendError::NonConverged(detail)) => {
                assert!(detail.contains("converged=false"));
                assert!(detail.contains("scripted SCF did not converge"));
            }
            other => panic!("expected non-convergence failure, got {other}"),
        }
    }

    #[test]
    fn stale_success_remains_identifiable_by_generation_revision_and_token() {
        let backend = Arc::new(ScriptedBackend::new(vec![ScriptedStep::Respond(Ok(
            valid_output(-1.0),
        ))]));
        let mut runtime = runtime_for(backend);
        let token = runtime
            .start_job(test_request(), 3, 90)
            .expect("job should start");

        // The worker may finish before the caller observes it. Independently of
        // that timing, the caller can compare the returned attribution with its
        // current generation/revision (here 4/91) instead of silently committing
        // scientific output for an obsolete immutable input.
        let message = wait_for_message(&mut runtime);
        assert_eq!(message.job_token(), token);
        assert!(message.is_terminal());
        expect_success(&message);
        assert_ne!(message.calculation_generation(), 4);
        assert_ne!(message.structure_revision(), 91);
        assert_eq!(message.calculation_generation(), 3);
        assert_eq!(message.structure_revision(), 90);
    }

    #[test]
    fn watchdog_is_terminal_late_outcome_is_stale_and_channel_order_is_preserved() {
        let gate = Arc::new(ScriptGate::new());
        let first_output = valid_output(-1.0);
        let second_output = valid_output(-2.0);
        let backend = Arc::new(ScriptedBackend::new(vec![
            ScriptedStep::WaitForGateThen {
                gate: Arc::clone(&gate),
                result: Ok(first_output),
            },
            ScriptedStep::Respond(Ok(second_output.clone())),
        ]));
        let mut runtime = watchdog_runtime_for(backend, Duration::from_millis(25));
        let first_token = runtime
            .start_job(test_request(), 11, 101)
            .expect("first job should start");

        let timeout_message = wait_for_message(&mut runtime);
        assert_eq!(timeout_message.job_token(), first_token);
        assert!(timeout_message.is_terminal());
        assert_eq!(timeout_message.calculation_generation(), 11);
        assert_eq!(timeout_message.structure_revision(), 101);
        match expect_failure(&timeout_message) {
            SinglePointJobError::WatchdogTimeout { timeout } => {
                assert_eq!(*timeout, Duration::from_millis(25));
            }
            other => panic!("expected watchdog timeout, got {other}"),
        }
        assert_eq!(runtime.active_token(), None);
        assert!(
            runtime.worker_thread_busy(),
            "the gated worker should still be physically running after the watchdog"
        );

        let overlap_error = runtime
            .start_job(test_request(), 12, 102)
            .expect_err("replacement must not overlap the unresponsive worker");
        assert!(matches!(
            overlap_error,
            StartSinglePointJobError::WorkerStillRunning { active_token }
                if active_token == first_token
        ));

        gate.open();
        assert!(
            wait_until(|| !runtime.worker_thread_busy()),
            "released worker should finish"
        );

        // Do not drain the late outcome before starting the next job. This makes
        // the subsequent order sensitive to the actual channel order.
        let second_token = runtime
            .start_job(test_request(), 12, 102)
            .expect("finished unresponsive worker should allow a later job");
        assert!(second_token.get() > first_token.get());

        let mut messages = Vec::new();
        assert!(
            wait_until(|| {
                while let Some(message) = runtime.poll_message() {
                    messages.push(message);
                }
                messages.len() >= 2
            }),
            "expected the late first outcome and the second terminal outcome"
        );
        assert_eq!(messages.len(), 2, "each worker sends at most one outcome");

        let late = &messages[0];
        assert_eq!(late.job_token(), first_token);
        assert_eq!(late.kind(), SinglePointMessageKind::LateAfterTerminal);
        assert!(late.is_late_after_terminal());
        assert_eq!(late.calculation_generation(), 11);
        assert_eq!(late.structure_revision(), 101);
        assert!(
            matches!(expect_failure(late), SinglePointJobError::Cancelled),
            "watchdog cancellation must prevent a late committable success"
        );

        let second = &messages[1];
        assert_eq!(second.job_token(), second_token);
        assert_eq!(second.kind(), SinglePointMessageKind::Terminal);
        assert_eq!(second.calculation_generation(), 12);
        assert_eq!(second.structure_revision(), 102);
        assert_eq!(expect_success(second), &second_output);

        assert!(
            runtime.poll_message().is_none(),
            "no duplicate terminal or hidden extra message may appear"
        );
    }

    #[test]
    fn outcome_completed_after_deadline_yields_timeout_terminal_then_late_success() {
        let gate = Arc::new(ScriptGate::new());
        let expected_output = valid_output(-1.5);
        let backend = Arc::new(ScriptedBackend::new(vec![ScriptedStep::WaitForGateThen {
            gate: Arc::clone(&gate),
            result: Ok(expected_output.clone()),
        }]));
        let mut runtime = watchdog_runtime_for(backend, Duration::from_millis(20));
        let token = runtime
            .start_job(test_request(), 21, 201)
            .expect("job should start");

        // Do not poll while the deadline passes. The first later poll must still
        // place the supervision timeout before the already queued physical
        // outcome instead of letting that outcome silently become a fresh
        // terminal success.
        assert!(
            wait_until(|| {
                let state = lock_unpoisoned(&runtime.state);
                state
                    .worker
                    .as_ref()
                    .is_some_and(|worker| Instant::now() > worker.deadline)
            }),
            "test deadline did not pass"
        );
        gate.open();
        assert!(
            wait_until(|| !runtime.worker_thread_busy()),
            "released worker should finish"
        );

        let timeout_message = wait_for_message(&mut runtime);
        assert_eq!(timeout_message.job_token(), token);
        assert_eq!(timeout_message.kind(), SinglePointMessageKind::Terminal);
        assert!(matches!(
            expect_failure(&timeout_message),
            SinglePointJobError::WatchdogTimeout { .. }
        ));

        let late_message = wait_for_message(&mut runtime);
        assert_eq!(late_message.job_token(), token);
        assert_eq!(
            late_message.kind(),
            SinglePointMessageKind::LateAfterTerminal
        );
        assert_eq!(late_message.calculation_generation(), 21);
        assert_eq!(late_message.structure_revision(), 201);
        assert_eq!(expect_success(&late_message), &expected_output);
        assert!(
            runtime.poll_message().is_none(),
            "one timeout terminal plus one explicit late outcome is the complete sequence"
        );
    }

    #[test]
    fn worker_exit_without_terminal_send_is_reported_as_worker_loss() {
        let backend = Arc::new(ScriptedBackend::new(Vec::new()));
        let mut runtime = runtime_for(backend);
        let token = SinglePointJobToken(77);
        let join_handle = thread::Builder::new()
            .name("single-point-test-lost-worker".to_owned())
            .spawn(|| {})
            .expect("test worker should spawn");
        {
            let mut state = lock_unpoisoned(&runtime.state);
            state.worker = Some(RunningSinglePointJob {
                token,
                calculation_generation: 13,
                structure_revision: 113,
                cancel: Arc::new(AtomicBool::new(false)),
                join_handle: Some(join_handle),
                deadline: Instant::now() + Duration::from_secs(60),
                terminal_emitted: false,
            });
        }

        let message = wait_for_message(&mut runtime);
        assert_eq!(message.job_token(), token);
        assert_eq!(message.calculation_generation(), 13);
        assert_eq!(message.structure_revision(), 113);
        assert!(message.is_terminal());
        match expect_failure(&message) {
            SinglePointJobError::WorkerLost(detail) => {
                assert!(
                    detail.contains("finished without sending"),
                    "worker-loss detail should be explicit, got `{detail}`"
                );
            }
            other => panic!("expected worker-loss failure, got {other}"),
        }
        assert!(
            runtime.poll_message().is_none(),
            "worker-loss supervision must produce exactly one terminal"
        );
    }

    #[test]
    fn drop_requests_cancellation_without_joining_the_worker() {
        let backend = Arc::new(ScriptedBackend::new(vec![ScriptedStep::WaitForCancelThen(
            Err(BackendError::BackendFailed(
                "unobserved dropped-runtime outcome".to_owned(),
            )),
        )]));
        let mut runtime = runtime_for(Arc::clone(&backend));
        runtime
            .start_job(test_request(), TEST_GENERATION, TEST_REVISION)
            .expect("job should start");
        wait_for_backend_call(&backend, 1);

        let drop_started = Instant::now();
        drop(runtime);
        assert!(
            drop_started.elapsed() < Duration::from_secs(1),
            "drop must request cancellation and detach rather than joining the blocked worker"
        );
        assert!(
            wait_until(|| backend.cancel_observed_calls() == 1),
            "dropping the runtime did not propagate cooperative cancellation"
        );
    }
}
