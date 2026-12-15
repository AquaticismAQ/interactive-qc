//! Asynchronous backend construction and probing.
//!
//! Backend discovery and [`QuantumBackend::probe`] execute real subprocesses
//! with explicit wall-clock timeouts. Running them on the Bevy UI thread would
//! freeze the application for the full probe timeout whenever an installation
//! is slow or broken. This module moves that blocking work onto one named OS
//! thread per probe. The worker reports at most one terminal outcome through
//! an `mpsc` channel, and the handle turns worker/channel supervision failures
//! into exactly one returned [`BackendProbeOutcome`].
//!
//! Honesty boundaries are deliberately strict:
//!
//! * there is no installation logic here;
//! * there is no fallback to the other backend when discovery or probing
//!   fails — the exact original [`BackendError`] is reported, while worker
//!   supervision failures are labelled as such rather than disguised;
//! * executable existence or package listings are never treated as probe
//!   success — success is exactly [`BackendVerletRuntime::probed`], which runs
//!   the backend's real probe; and
//! * no backend or method version is fabricated.
//!
//! The probe worker catches panics around the discovery/probe call and converts
//! them into an honest [`BackendError::Adapter`] failure rather than dropping
//! the worker's one outcome slot. `catch_unwind` cannot observe
//! process-aborting failures: if the process is built with
//! `panic = "abort"`, or a foreign runtime inside the backend subprocess
//! machinery aborts the process outright, no outcome can be delivered because
//! the whole process is already terminating. This crate is built with the
//! default unwinding panic strategy, so worker panics are caught as documented.
//!
//! The handle also applies an app-independent wall-clock watchdog. It is a
//! supervision deadline, not a fallback probe: expiry produces one explicitly
//! labelled timeout failure and any late worker outcome is discarded. Because
//! the worker is deliberately detached, the watchdog cannot force-cancel that
//! worker or a subprocess it may still be supervising; it only guarantees that
//! callers cannot remain in a probing state forever.

use std::any::Any;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use bevy::prelude::Resource;

use crate::backend::pyscf::PyscfBackend;
use crate::backend::tblite::TbliteBackend;
use crate::backend::verlet::BackendVerletRuntime;
use crate::backend::xtb::{XtbBackend, XtbConfig};
use crate::backend::{BackendError, BackendKind, QuantumBackend};

/// Wall-clock watchdog for one asynchronous backend construction/probe.
///
/// The default real subprocess probes have shorter explicit limits (45 s for
/// PySCF worker import/probe and 10 s for `xtb --version`). Those child-wait limits
/// do not give the worker a way to interrupt discovery, executable resolution
/// or process creation when one of those OS/filesystem calls itself blocks,
/// so the complete worker operation is not otherwise guaranteed to finish.
/// Sixty seconds leaves substantial room for those uncancellable operations
/// on a loaded machine while still bounding the UI-visible probing state.
/// This is a supervision deadline only: the already
/// detached worker cannot be force-cancelled after it fires, and any late
/// outcome is discarded.
pub const BACKEND_PROBE_WATCHDOG_TIMEOUT: Duration = Duration::from_secs(60);

/// Terminal outcome of one asynchronous backend construction/probe.
///
/// Exactly one outcome is ever returned per [`BackendProbeHandle`]. `Ready`
/// means the backend's real probe executed successfully and the runtime carries
/// the probed provenance; it is still not scientific validation of the backend
/// for any particular system. `Failed` carries the exact backend family that
/// was attempted. Its error is the exact original discovery/probe error when
/// the backend produced one, or an explicitly labelled supervision failure when
/// the worker/channel itself failed or timed out — no fallback backend was
/// constructed or probed instead.
// A probe produces this terminal ownership handoff at most once. The large
// variant is the runtime being transferred, not accidental data bloat; direct
// ownership keeps that one-shot handoff simple and avoids a mandatory heap
// indirection in the public outcome type.
#[allow(clippy::large_enum_variant)]
pub enum BackendProbeOutcome {
    /// The backend was constructed and its real probe succeeded.
    Ready(BackendVerletRuntime),
    /// Construction/discovery or the probe failed honestly.
    Failed {
        /// Backend family that was attempted; never a fallback substitute.
        kind: BackendKind,
        /// Exact original error produced by discovery/probe, or an explicitly
        /// labelled supervision failure when no backend error was produced.
        error: BackendError,
    },
}

impl fmt::Debug for BackendProbeOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ready(runtime) => f
                .debug_struct("Ready")
                .field("backend_descriptor", runtime.backend_descriptor())
                .finish(),
            Self::Failed { kind, error } => f
                .debug_struct("Failed")
                .field("kind", kind)
                .field("error", error)
                .finish(),
        }
    }
}

/// Explicit backend-discovery configuration crossing the probe-worker boundary.
///
/// The xTB temperature override is meaningful only for [`BackendKind::Xtb`]:
/// `None` preserves the historical invocation with no `--etemp` flag, while
/// `Some` is validated by the xTB adapter and passed exactly as that flag.
/// Other backend families ignore it because their construction has no xTB CLI.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BackendDiscoveryOptions {
    /// Optional explicit xTB electronic temperature in kelvin.
    pub xtb_electronic_temperature_override_kelvin: Option<f64>,
}

/// How the probe worker obtains its backend object.
enum ProbeWorkerInput {
    /// Discover and construct the adapter for the requested kind inside the
    /// worker thread, using explicit backend-family options where applicable.
    Discover(BackendDiscoveryOptions),
    /// Probe an already constructed backend supplied by the caller.
    Supplied(Arc<dyn QuantumBackend>),
}

/// Worker message with the wall-clock instant at which discovery/probing had
/// finished. The timestamp lets polling distinguish an outcome completed before
/// the watchdog deadline (but observed after a long caller-side frame) from a
/// genuinely late outcome that must not defeat the deadline.
struct ProbeWorkerMessage {
    outcome: BackendProbeOutcome,
    completed_at: Instant,
}

impl ProbeWorkerMessage {
    fn completed_now(outcome: BackendProbeOutcome) -> Self {
        Self {
            outcome,
            completed_at: Instant::now(),
        }
    }
}

/// Channel state for one probe. `terminal_consumed` is part of the same mutex
/// as the receiver so concurrent polls cannot consume or synthesize more than
/// one terminal outcome.
struct ProbeReceiverState {
    receiver: mpsc::Receiver<ProbeWorkerMessage>,
    terminal_consumed: bool,
}

/// Non-blocking handle for one in-flight backend construction/probe.
///
/// The handle is `Send + Sync` and therefore safe to store as a Bevy
/// `Resource` member. The worker thread is detached: dropping the handle never
/// joins or blocks on a backend subprocess. If the handle is dropped before
/// the worker finishes, the worker's terminal send simply fails and the
/// outcome is discarded.
///
/// Polling is bounded by [`BACKEND_PROBE_WATCHDOG_TIMEOUT`]. Once that
/// deadline passes without an available terminal message, the handle returns
/// one explicit timeout failure. The detached worker itself cannot be
/// force-cancelled at that point; a late send is discarded rather than
/// replacing the timeout.
#[derive(Resource)]
pub struct BackendProbeHandle {
    kind: BackendKind,
    receiver: Mutex<ProbeReceiverState>,
    deadline: Instant,
    watchdog_timeout: Duration,
}

impl BackendProbeHandle {
    /// Starts asynchronous discovery, construction and probing for `kind`.
    ///
    /// This call does not perform any subprocess probing itself; the blocking
    /// work happens entirely inside the spawned `backend-probe-<kind>` thread.
    /// If the OS thread cannot even be spawned, the spawn failure is reported
    /// honestly as a `Failed` outcome through the same channel rather than
    /// panicking or hanging.
    pub fn start(kind: BackendKind) -> Self {
        Self::start_with_options(kind, BackendDiscoveryOptions::default())
    }

    /// Starts asynchronous discovery, construction and probing with explicit
    /// backend-family discovery options. Invalid option values are validated
    /// by the owning adapter inside the worker and reported as ordinary
    /// discovery failures rather than normalized.
    pub fn start_with_options(kind: BackendKind, options: BackendDiscoveryOptions) -> Self {
        Self::spawn_probe_worker(kind, ProbeWorkerInput::Discover(options))
    }

    /// Starts asynchronous probing of an already constructed backend.
    ///
    /// This supports deterministic fake-backend unit tests and callers that
    /// construct adapters through explicit configuration. The backend's own
    /// reported [`QuantumBackend::kind`] determines the outcome kind; the probe
    /// itself still runs on the worker thread, never on the caller.
    pub fn start_with_backend(backend: Arc<dyn QuantumBackend>) -> Self {
        let kind = backend.kind();
        Self::spawn_probe_worker(kind, ProbeWorkerInput::Supplied(backend))
    }

    /// Backend family being constructed/probed. For a discovered backend this
    /// is the requested kind; there is never a fallback substitution.
    pub const fn kind(&self) -> BackendKind {
        self.kind
    }

    /// Polls the terminal outcome without blocking.
    ///
    /// Returns `None` while the worker is still discovering/probing and the
    /// watchdog deadline has not passed. At most one outcome is ever returned:
    /// after it has been consumed, subsequent polls return `None`. Worker
    /// messages carry their completion instant, so an outcome completed before
    /// the deadline remains authoritative even when caller-side scheduling
    /// delays this poll; an outcome completed after the deadline is discarded
    /// and reported as the explicit watchdog timeout instead. Disconnection
    /// before that one outcome is consumed is a supervision failure, while
    /// disconnection after consumption is normal worker shutdown and is not
    /// reported as an error.
    pub fn poll(&self) -> Option<BackendProbeOutcome> {
        let mut state = lock_unpoisoned(&self.receiver);
        if state.terminal_consumed {
            return None;
        }

        match state.receiver.try_recv() {
            Ok(message) => {
                state.terminal_consumed = true;
                if message.completed_at <= self.deadline {
                    Some(message.outcome)
                } else {
                    Some(watchdog_timeout_outcome(self.kind, self.watchdog_timeout))
                }
            }
            Err(mpsc::TryRecvError::Empty) => {
                if Instant::now() < self.deadline {
                    return None;
                }
                state.terminal_consumed = true;
                Some(watchdog_timeout_outcome(self.kind, self.watchdog_timeout))
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                state.terminal_consumed = true;
                Some(BackendProbeOutcome::Failed {
                    kind: self.kind,
                    error: BackendError::Adapter(format!(
                        "{} backend probe worker disconnected before producing its terminal outcome",
                        self.kind.display_name()
                    )),
                })
            }
        }
    }

    fn spawn_probe_worker(kind: BackendKind, input: ProbeWorkerInput) -> Self {
        Self::spawn_probe_worker_with_watchdog(kind, input, BACKEND_PROBE_WATCHDOG_TIMEOUT)
    }

    fn spawn_probe_worker_with_watchdog(
        kind: BackendKind,
        input: ProbeWorkerInput,
        watchdog_timeout: Duration,
    ) -> Self {
        let started = Instant::now();
        let (sender, receiver) = mpsc::channel();
        let worker_sender = sender.clone();
        let thread_name = format!("backend-probe-{}", kind.as_str());
        let spawn_result = thread::Builder::new()
            .name(thread_name)
            .spawn(move || run_probe_worker(kind, input, worker_sender));

        match spawn_result {
            // The join handle is deliberately dropped, detaching the worker:
            // dropping or forgetting this handle must never block the caller
            // on a backend subprocess.
            Ok(_join_handle) => {}
            Err(error) => {
                // The worker never started, so no other sender exists. Report
                // the OS failure through the same single-outcome channel so the
                // caller observes an honest terminal failure instead of hanging.
                let _ = sender.send(ProbeWorkerMessage::completed_now(
                    BackendProbeOutcome::Failed {
                        kind,
                        error: BackendError::Process(format!(
                            "could not spawn the {} probe thread: {error}",
                            kind.display_name()
                        )),
                    },
                ));
            }
        }

        Self {
            kind,
            receiver: Mutex::new(ProbeReceiverState {
                receiver,
                terminal_consumed: false,
            }),
            deadline: started + watchdog_timeout,
            watchdog_timeout,
        }
    }
}

impl fmt::Debug for BackendProbeHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BackendProbeHandle")
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}

/// Discovers and constructs the backend adapter for exactly `kind`.
///
/// PySCF uses [`PyscfBackend::discover`]; xTB uses [`XtbBackend::discover`]
/// (the same authoritative discovery as [`XtbBackend::new`]). Construction and
/// discovery errors are returned honestly and there is never a fallback to the
/// other backend family. A successful return is construction only — it is not
/// availability evidence; the real probe happens in
/// [`BackendVerletRuntime::probed`].
pub fn discover_backend(kind: BackendKind) -> Result<Arc<dyn QuantumBackend>, BackendError> {
    discover_backend_with_options(kind, BackendDiscoveryOptions::default())
}

/// Discovers and constructs the backend adapter for exactly `kind`, applying
/// explicit backend-family options only to the family they describe. There is
/// never a fallback substitution. The xTB adapter itself validates the optional
/// electronic temperature before it can affect invocation provenance.
pub fn discover_backend_with_options(
    kind: BackendKind,
    options: BackendDiscoveryOptions,
) -> Result<Arc<dyn QuantumBackend>, BackendError> {
    match kind {
        BackendKind::Pyscf => {
            PyscfBackend::discover().map(|backend| Arc::new(backend) as Arc<dyn QuantumBackend>)
        }
        BackendKind::Xtb => {
            XtbBackend::discover_with(|config| apply_xtb_discovery_options(config, options))
                .map(|backend| Arc::new(backend) as Arc<dyn QuantumBackend>)
        }
        BackendKind::Tblite => discover_tblite_backend(),
    }
}

/// Applies xTB-specific discovery options to an already discovered xTB
/// configuration. `None` leaves the historically flag-free configuration
/// untouched; `Some` goes through the owning adapter's finite-positive kelvin
/// validation and therefore carries explicit `--etemp` provenance.
fn apply_xtb_discovery_options(
    config: XtbConfig,
    options: BackendDiscoveryOptions,
) -> Result<XtbConfig, BackendError> {
    if let Some(temperature) = options.xtb_electronic_temperature_override_kelvin {
        config.with_electronic_temperature_kelvin(temperature)
    } else {
        Ok(config)
    }
}

fn discover_tblite_backend() -> Result<Arc<dyn QuantumBackend>, BackendError> {
    // Native loading and version compatibility are checked by the real probe;
    // this is construction only, not availability evidence.
    Ok(Arc::new(TbliteBackend::new()) as Arc<dyn QuantumBackend>)
}

fn run_probe_worker(
    kind: BackendKind,
    input: ProbeWorkerInput,
    sender: mpsc::Sender<ProbeWorkerMessage>,
) {
    // A panic in discovery or probing must never leave the caller waiting
    // forever for a message. The panic hook still receives the original panic
    // diagnostic before unwinding reaches this conversion. See the module
    // documentation for the residual `panic = "abort"`/foreign-abort semantics
    // that `catch_unwind` fundamentally cannot cover.
    let outcome =
        catch_unwind(AssertUnwindSafe(|| probe_outcome(kind, input))).unwrap_or_else(|payload| {
            BackendProbeOutcome::Failed {
                kind,
                error: BackendError::Adapter(format!(
                    "{} backend probe worker panicked before completing: {}",
                    kind.display_name(),
                    panic_payload_message(payload.as_ref())
                )),
            }
        });
    // A send failure means the handle was dropped before the worker finished;
    // discarding the outcome is then correct and must not panic.
    let _ = sender.send(ProbeWorkerMessage::completed_now(outcome));
}

fn probe_outcome(kind: BackendKind, input: ProbeWorkerInput) -> BackendProbeOutcome {
    let backend = match input {
        ProbeWorkerInput::Discover(options) => match discover_backend_with_options(kind, options) {
            Ok(backend) => backend,
            Err(error) => return BackendProbeOutcome::Failed { kind, error },
        },
        ProbeWorkerInput::Supplied(backend) => backend,
    };

    match BackendVerletRuntime::probed(backend) {
        Ok(runtime) => BackendProbeOutcome::Ready(runtime),
        Err(error) => BackendProbeOutcome::Failed { kind, error },
    }
}

/// Explicit watchdog failure for the selected backend family. This is not a
/// substitute probe result: it states the supervision fact exactly, including
/// the detached worker's residual non-cancellation limitation.
fn watchdog_timeout_outcome(kind: BackendKind, watchdog_timeout: Duration) -> BackendProbeOutcome {
    BackendProbeOutcome::Failed {
        kind,
        error: BackendError::Timeout(format!(
            "{} backend probe produced no terminal outcome within the {} s watchdog; \
             the detached worker cannot be force-cancelled and any late outcome will be discarded",
            kind.display_name(),
            format_seconds_exact(watchdog_timeout)
        )),
    }
}

/// Formats a duration as exact seconds with trailing zeros trimmed, keeping
/// full subsecond precision. This mirrors the process timeout diagnostics so a
/// shortened test watchdog is reported just as exactly as the production 60 s
/// watchdog.
fn format_seconds_exact(duration: Duration) -> String {
    let secs = duration.as_secs();
    let nanos = duration.subsec_nanos();
    if nanos == 0 {
        return secs.to_string();
    }
    let mut fraction = format!("{nanos:09}");
    while fraction.ends_with('0') {
        fraction.pop();
    }
    format!("{secs}.{fraction}")
}

fn panic_payload_message(payload: &(dyn Any + Send + 'static)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unstructured panic payload".to_owned()
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

const _: () = {
    const fn assert_send<T: Send>() {}
    const fn assert_send_sync<T: Send + Sync>() {}

    assert_send::<BackendProbeOutcome>();
    assert_send_sync::<BackendProbeHandle>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{BackendDescriptor, SinglePointOutput, SinglePointRequest};
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    /// Deterministic fake backend. The probe is scripted exactly: it records
    /// the OS thread it runs on, optionally waits for a test-controlled gate,
    /// optionally panics, and otherwise returns the scripted result. It never
    /// performs single-point calculations.
    struct FakeBackend {
        kind: BackendKind,
        probe_result: Result<BackendDescriptor, BackendError>,
        gate: Option<Arc<AtomicBool>>,
        panic_in_probe: bool,
        probe_finished: AtomicBool,
        probe_thread_ids: Mutex<Vec<thread::ThreadId>>,
    }

    impl FakeBackend {
        fn scripted(
            kind: BackendKind,
            probe_result: Result<BackendDescriptor, BackendError>,
        ) -> Self {
            Self {
                kind,
                probe_result,
                gate: None,
                panic_in_probe: false,
                probe_finished: AtomicBool::new(false),
                probe_thread_ids: Mutex::new(Vec::new()),
            }
        }

        fn ready(kind: BackendKind) -> Self {
            Self::scripted(kind, Ok(fake_descriptor(kind)))
        }

        fn failing(kind: BackendKind, error: BackendError) -> Self {
            Self::scripted(kind, Err(error))
        }

        fn gated_ready(kind: BackendKind, gate: Arc<AtomicBool>) -> Self {
            let mut backend = Self::ready(kind);
            backend.gate = Some(gate);
            backend
        }

        fn panicking(kind: BackendKind) -> Self {
            let mut backend = Self::ready(kind);
            backend.panic_in_probe = true;
            backend
        }

        fn probe_thread_ids(&self) -> Vec<thread::ThreadId> {
            self.probe_thread_ids
                .lock()
                .expect("fake backend mutex poisoned")
                .clone()
        }

        fn probe_finished(&self) -> bool {
            self.probe_finished.load(Ordering::SeqCst)
        }
    }

    impl QuantumBackend for FakeBackend {
        fn kind(&self) -> BackendKind {
            self.kind
        }

        fn probe(&self) -> Result<BackendDescriptor, BackendError> {
            self.probe_thread_ids
                .lock()
                .expect("fake backend mutex poisoned")
                .push(thread::current().id());

            if let Some(gate) = &self.gate {
                let started = Instant::now();
                while !gate.load(Ordering::SeqCst) {
                    if started.elapsed() > Duration::from_secs(5) {
                        return Err(BackendError::Adapter(
                            "fake backend probe gate was never opened by the test".to_owned(),
                        ));
                    }
                    thread::sleep(Duration::from_millis(1));
                }
            }

            if self.panic_in_probe {
                panic!("scripted fake backend probe panic");
            }

            let result = self.probe_result.clone();
            self.probe_finished.store(true, Ordering::SeqCst);
            result
        }

        fn calculate_single_point(
            &self,
            _request: &SinglePointRequest,
            _cancel: &AtomicBool,
        ) -> Result<SinglePointOutput, BackendError> {
            Err(BackendError::Adapter(
                "fake backend never performs single-point calculations".to_owned(),
            ))
        }
    }

    fn fake_descriptor(kind: BackendKind) -> BackendDescriptor {
        BackendDescriptor::new(kind, None, "fake-probe-method", None, None)
    }

    fn wait_for_outcome(handle: &BackendProbeHandle) -> BackendProbeOutcome {
        let started = Instant::now();
        loop {
            if let Some(outcome) = handle.poll() {
                return outcome;
            }
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "probe outcome never arrived; the worker would leave callers waiting forever"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    fn receiver_handle_for_test(
        kind: BackendKind,
        receiver: mpsc::Receiver<ProbeWorkerMessage>,
    ) -> BackendProbeHandle {
        receiver_handle_with_deadline_for_test(
            kind,
            receiver,
            Instant::now() + BACKEND_PROBE_WATCHDOG_TIMEOUT,
        )
    }

    fn receiver_handle_with_deadline_for_test(
        kind: BackendKind,
        receiver: mpsc::Receiver<ProbeWorkerMessage>,
        deadline: Instant,
    ) -> BackendProbeHandle {
        BackendProbeHandle {
            kind,
            receiver: Mutex::new(ProbeReceiverState {
                receiver,
                terminal_consumed: false,
            }),
            deadline,
            watchdog_timeout: BACKEND_PROBE_WATCHDOG_TIMEOUT,
        }
    }

    fn wait_for_fake_probe_completion(backend: &FakeBackend) {
        let started = Instant::now();
        while !backend.probe_finished() {
            assert!(
                started.elapsed() < Duration::from_secs(2),
                "the test-controlled fake probe was not released before the test ended"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn successful_probe_becomes_ready_with_probed_provenance() {
        let backend = Arc::new(FakeBackend::ready(BackendKind::Xtb));
        let handle = BackendProbeHandle::start_with_backend(backend);

        assert_eq!(handle.kind(), BackendKind::Xtb);
        match wait_for_outcome(&handle) {
            BackendProbeOutcome::Ready(runtime) => {
                assert_eq!(
                    runtime.backend_descriptor(),
                    &fake_descriptor(BackendKind::Xtb)
                );
            }
            BackendProbeOutcome::Failed { kind, error } => {
                panic!("expected Ready, got Failed for {kind:?}: {error}")
            }
        }
    }

    #[test]
    fn probe_error_is_reported_exactly_as_failed() {
        let scripted = BackendError::UnsupportedScene(
            "scripted exact probe failure; no fallback permitted".to_owned(),
        );
        let backend = Arc::new(FakeBackend::failing(BackendKind::Pyscf, scripted.clone()));
        let handle = BackendProbeHandle::start_with_backend(backend);

        match wait_for_outcome(&handle) {
            BackendProbeOutcome::Failed { kind, error } => {
                assert_eq!(kind, BackendKind::Pyscf);
                assert!(
                    matches!(error, BackendError::UnsupportedScene(_)),
                    "expected the exact UnsupportedScene variant, got {error}"
                );
                assert_eq!(error.to_string(), scripted.to_string());
            }
            BackendProbeOutcome::Ready(_) => {
                panic!("a failed probe must never produce a Ready runtime")
            }
        }
    }

    #[test]
    fn start_does_not_block_and_probe_runs_off_the_caller_thread() {
        let gate = Arc::new(AtomicBool::new(false));
        let backend = Arc::new(FakeBackend::gated_ready(
            BackendKind::Xtb,
            Arc::clone(&gate),
        ));
        let caller_thread = thread::current().id();

        // The probe cannot complete while the gate is closed. If start blocked
        // on the probe, the gate-opening code below would never run until the
        // fake's five-second gate timeout turned the probe into a failure, so
        // the final Ready assertion would fail as well.
        let started = Instant::now();
        // Method-call clone keeps the concrete `Arc<FakeBackend>` type so the
        // unsized coercion to `Arc<dyn QuantumBackend>` applies at the call.
        let handle = BackendProbeHandle::start_with_backend(backend.clone());
        let start_elapsed = started.elapsed();
        assert!(
            start_elapsed < Duration::from_secs(2),
            "start_with_backend blocked the caller for {start_elapsed:?}"
        );

        // Polling while the probe is still gated is nonblocking and empty.
        assert!(handle.poll().is_none());

        gate.store(true, Ordering::SeqCst);
        match wait_for_outcome(&handle) {
            BackendProbeOutcome::Ready(_) => {}
            BackendProbeOutcome::Failed { kind, error } => {
                panic!("expected Ready after opening the gate, got Failed for {kind:?}: {error}")
            }
        }

        let probe_threads = backend.probe_thread_ids();
        assert_eq!(probe_threads.len(), 1, "probe must run exactly once");
        assert_ne!(
            probe_threads[0], caller_thread,
            "the blocking probe must run on the worker thread, not the caller"
        );
    }

    #[test]
    fn poll_returns_the_outcome_at_most_once() {
        let backend = Arc::new(FakeBackend::ready(BackendKind::Pyscf));
        let handle = BackendProbeHandle::start_with_backend(backend);

        let first = wait_for_outcome(&handle);
        assert!(matches!(first, BackendProbeOutcome::Ready(_)));

        // After consumption the channel is empty and disconnected; further
        // polls are nonblocking `None`, not errors and never a second outcome.
        for _ in 0..10 {
            assert!(handle.poll().is_none());
        }
        thread::sleep(Duration::from_millis(20));
        assert!(handle.poll().is_none());
    }

    #[test]
    fn concurrent_polls_consume_at_most_one_terminal_outcome() {
        // The receiver and terminal-consumed bit share one mutex specifically
        // so racing UI/system polls cannot each observe or synthesize a terminal
        // result. Pre-queueing the value makes the race deterministic: every
        // poll is competing for an already available outcome.
        let (sender, receiver) = mpsc::channel();
        sender
            .send(ProbeWorkerMessage::completed_now(
                BackendProbeOutcome::Failed {
                    kind: BackendKind::Xtb,
                    error: BackendError::Unavailable("single queued outcome".to_owned()),
                },
            ))
            .expect("queued test outcome");
        drop(sender);
        let handle = Arc::new(receiver_handle_for_test(BackendKind::Xtb, receiver));

        let mut pollers = Vec::new();
        for _ in 0..8 {
            let handle = Arc::clone(&handle);
            pollers.push(thread::spawn(move || handle.poll().is_some()));
        }
        let outcome_count = pollers
            .into_iter()
            .map(|poller| poller.join().expect("poll thread must not panic"))
            .filter(|observed| *observed)
            .count();

        assert_eq!(
            outcome_count, 1,
            "exactly one racing poll may consume the terminal outcome"
        );
        assert!(
            handle.poll().is_none(),
            "no terminal outcome may be manufactured after the winner"
        );
    }

    #[test]
    fn empty_channel_with_live_sender_is_pending_and_does_not_consume_terminal_state() {
        // `Empty` and `Disconnected` are different supervision facts. While a
        // sender is still alive, an empty channel means the worker may merely
        // be busy; it must remain pending and must not consume the handle's one
        // terminal-outcome slot. The later queued outcome proves that the first
        // empty poll neither synthesized nor committed a failure.
        let (sender, receiver) = mpsc::channel::<ProbeWorkerMessage>();
        let handle = receiver_handle_for_test(BackendKind::Xtb, receiver);

        assert!(
            handle.poll().is_none(),
            "an empty channel with a live sender is pending, not a disconnection"
        );

        sender
            .send(ProbeWorkerMessage::completed_now(
                BackendProbeOutcome::Failed {
                    kind: BackendKind::Xtb,
                    error: BackendError::Unavailable("outcome sent after an empty poll".to_owned()),
                },
            ))
            .expect("queued test outcome");
        drop(sender);

        match handle
            .poll()
            .expect("the later queued outcome must remain consumable")
        {
            BackendProbeOutcome::Failed { kind, error } => {
                assert_eq!(kind, BackendKind::Xtb);
                assert!(
                    matches!(error, BackendError::Unavailable(_)),
                    "the exact worker outcome must survive the earlier empty poll, got {error}"
                );
                assert_eq!(
                    error.to_string(),
                    "backend unavailable: outcome sent after an empty poll"
                );
            }
            BackendProbeOutcome::Ready(_) => panic!("the scripted outcome was a failure"),
        }
        assert!(handle.poll().is_none(), "the outcome remains single-shot");
    }

    #[test]
    fn disconnected_worker_before_outcome_is_failed_not_pending_forever() {
        let (sender, receiver) = mpsc::channel::<ProbeWorkerMessage>();
        drop(sender);
        let handle = receiver_handle_for_test(BackendKind::Pyscf, receiver);

        let outcome = handle
            .poll()
            .expect("pre-outcome disconnection must become a terminal failure");
        match outcome {
            BackendProbeOutcome::Failed { kind, error } => {
                assert_eq!(kind, BackendKind::Pyscf);
                let BackendError::Adapter(message) = error else {
                    panic!("expected an honest Adapter supervision error, got {error}");
                };
                assert!(
                    message.contains("disconnected before producing its terminal outcome"),
                    "unexpected disconnection diagnostic `{message}`"
                );
            }
            BackendProbeOutcome::Ready(_) => {
                panic!("a disconnected empty worker channel must never produce Ready")
            }
        }

        // The synthesized failure is itself the one terminal outcome: repeated
        // polls must not manufacture the same failure again and again.
        for _ in 0..10 {
            assert!(handle.poll().is_none());
        }
    }

    #[test]
    fn queued_terminal_outcome_wins_over_post_send_disconnection() {
        let (sender, receiver) = mpsc::channel();
        sender
            .send(ProbeWorkerMessage::completed_now(
                BackendProbeOutcome::Failed {
                    kind: BackendKind::Xtb,
                    error: BackendError::Unavailable(
                        "scripted queued outcome before disconnection".to_owned(),
                    ),
                },
            ))
            .expect("queued test outcome");
        drop(sender);
        let handle = receiver_handle_for_test(BackendKind::Xtb, receiver);

        match handle.poll().expect("queued outcome must be consumed") {
            BackendProbeOutcome::Failed { kind, error } => {
                assert_eq!(kind, BackendKind::Xtb);
                assert!(
                    matches!(error, BackendError::Unavailable(_)),
                    "the queued exact outcome must win over disconnection, got {error}"
                );
                assert_eq!(
                    error.to_string(),
                    "backend unavailable: scripted queued outcome before disconnection"
                );
            }
            BackendProbeOutcome::Ready(_) => panic!("the scripted outcome was a failure"),
        }
        assert!(
            handle.poll().is_none(),
            "disconnection after that consumed outcome is normal and returns None"
        );
    }

    #[test]
    fn queued_ready_outcome_wins_over_post_send_disconnection() {
        // The disconnected-channel regression coverage must include `Ready` as
        // well as `Failed`: both are terminal worker outcomes, and channel
        // shutdown after a successful send is normal rather than supervision
        // evidence that overrides the queued value.
        let backend: Arc<dyn QuantumBackend> = Arc::new(FakeBackend::ready(BackendKind::Pyscf));
        let runtime = BackendVerletRuntime::new(backend, fake_descriptor(BackendKind::Pyscf));
        let (sender, receiver) = mpsc::channel();
        sender
            .send(ProbeWorkerMessage::completed_now(
                BackendProbeOutcome::Ready(runtime),
            ))
            .expect("queued ready outcome");
        drop(sender);
        let handle = receiver_handle_for_test(BackendKind::Pyscf, receiver);

        match handle
            .poll()
            .expect("queued Ready outcome must be consumed")
        {
            BackendProbeOutcome::Ready(runtime) => {
                assert_eq!(
                    runtime.backend_descriptor(),
                    &fake_descriptor(BackendKind::Pyscf)
                );
            }
            BackendProbeOutcome::Failed { kind, error } => {
                panic!(
                    "post-send disconnection must not override Ready, got Failed for {kind:?}: {error}"
                )
            }
        }
        assert!(
            handle.poll().is_none(),
            "normal sender shutdown after consumption must not become an error"
        );
    }

    #[test]
    fn outcome_completed_before_deadline_is_not_misclassified_when_polled_late() {
        // Both instants are already in the past when poll runs. The outcome
        // nevertheless completed before the deadline, so caller-side polling
        // delay must not turn a real worker result into a watchdog timeout.
        let deadline = Instant::now();
        let completed_at = deadline
            .checked_sub(Duration::from_millis(1))
            .expect("test instant must support subtraction");
        let (sender, receiver) = mpsc::channel();
        sender
            .send(ProbeWorkerMessage {
                outcome: BackendProbeOutcome::Failed {
                    kind: BackendKind::Pyscf,
                    error: BackendError::Unavailable(
                        "completed before deadline but polled late".to_owned(),
                    ),
                },
                completed_at,
            })
            .expect("timestamped test outcome");
        drop(sender);
        let handle = receiver_handle_with_deadline_for_test(BackendKind::Pyscf, receiver, deadline);

        match handle
            .poll()
            .expect("pre-deadline outcome must be returned")
        {
            BackendProbeOutcome::Failed { kind, error } => {
                assert_eq!(kind, BackendKind::Pyscf);
                assert!(
                    matches!(error, BackendError::Unavailable(_)),
                    "the completed worker outcome must win over caller polling delay, got {error}"
                );
                assert_eq!(
                    error.to_string(),
                    "backend unavailable: completed before deadline but polled late"
                );
            }
            BackendProbeOutcome::Ready(_) => panic!("the scripted outcome was a failure"),
        }
    }

    #[test]
    fn outcome_completed_after_deadline_is_exact_timeout_and_discarded() {
        // This is the converse boundary: a genuinely late worker result must
        // not defeat the watchdog merely because it reached the channel before
        // the caller's first post-deadline poll.
        let completed_at = Instant::now();
        let deadline = completed_at
            .checked_sub(Duration::from_millis(1))
            .expect("test instant must support subtraction");
        let (sender, receiver) = mpsc::channel();
        sender
            .send(ProbeWorkerMessage {
                outcome: BackendProbeOutcome::Failed {
                    kind: BackendKind::Xtb,
                    error: BackendError::Unavailable(
                        "late worker outcome that must be discarded".to_owned(),
                    ),
                },
                completed_at,
            })
            .expect("late timestamped test outcome");
        drop(sender);
        let handle = receiver_handle_with_deadline_for_test(BackendKind::Xtb, receiver, deadline);

        match handle
            .poll()
            .expect("late outcome must become a watchdog timeout")
        {
            BackendProbeOutcome::Failed { kind, error } => {
                assert_eq!(kind, BackendKind::Xtb);
                let BackendError::Timeout(message) = error else {
                    panic!("expected an explicit watchdog Timeout error, got {error}");
                };
                assert!(
                    message.contains("60 s watchdog"),
                    "the production watchdog duration must be exact, got `{message}`"
                );
                assert!(
                    !message.contains("late worker outcome that must be discarded"),
                    "the late worker failure must not replace the timeout diagnostic"
                );
            }
            BackendProbeOutcome::Ready(_) => panic!("the scripted outcome was a failure"),
        }
        assert!(handle.poll().is_none(), "the timeout is terminal");
    }

    #[test]
    fn watchdog_timeout_is_terminal_and_gated_worker_is_released() {
        let gate = Arc::new(AtomicBool::new(false));
        let backend = Arc::new(FakeBackend::gated_ready(
            BackendKind::Xtb,
            Arc::clone(&gate),
        ));
        let handle = BackendProbeHandle::spawn_probe_worker_with_watchdog(
            BackendKind::Xtb,
            ProbeWorkerInput::Supplied(backend.clone()),
            Duration::from_millis(100),
        );

        // The gate keeps the fake probe wedged without starting any external
        // process. The shortened test deadline exercises the same production
        // polling path as the 60 s app-independent watchdog.
        match wait_for_outcome(&handle) {
            BackendProbeOutcome::Failed { kind, error } => {
                assert_eq!(kind, BackendKind::Xtb);
                let BackendError::Timeout(message) = error else {
                    panic!("expected an explicit watchdog Timeout error, got {error}");
                };
                assert!(
                    message.contains("0.1 s watchdog"),
                    "the exact shortened test deadline must be reported, got `{message}`"
                );
                assert!(
                    message.contains("cannot be force-cancelled"),
                    "the detached-worker limitation must be explicit, got `{message}`"
                );
            }
            BackendProbeOutcome::Ready(_) => {
                panic!("a gated probe must not complete before its gate is opened")
            }
        }
        assert!(
            handle.poll().is_none(),
            "the watchdog failure is terminal and must not repeat"
        );

        // The watchdog cannot cancel the detached worker, so the test must
        // release its controlled gate before ending. Waiting for the fake probe
        // to finish proves no permanently hanging worker is left behind; its
        // late outcome remains subordinate to the already consumed timeout.
        gate.store(true, Ordering::SeqCst);
        wait_for_fake_probe_completion(&backend);
        assert!(handle.poll().is_none());
    }

    #[test]
    fn panicking_probe_becomes_failed_outcome_instead_of_hanging() {
        let backend = Arc::new(FakeBackend::panicking(BackendKind::Xtb));
        let handle = BackendProbeHandle::start_with_backend(backend);

        match wait_for_outcome(&handle) {
            BackendProbeOutcome::Failed { kind, error } => {
                assert_eq!(kind, BackendKind::Xtb);
                assert!(
                    matches!(error, BackendError::Adapter(_)),
                    "a worker panic must surface as an Adapter error, got {error}"
                );
                assert!(
                    error.to_string().contains("panicked"),
                    "panic conversion should be described honestly, got {error}"
                );
            }
            BackendProbeOutcome::Ready(_) => {
                panic!("a panicking probe must never produce a Ready runtime")
            }
        }
    }

    #[test]
    fn failed_probe_never_falls_back_to_the_other_backend() {
        // A failing xTB probe reports an xTB failure. Nothing constructs or
        // probes PySCF instead, and no Ready runtime appears.
        let backend = Arc::new(FakeBackend::failing(
            BackendKind::Xtb,
            BackendError::Unavailable("scripted xtb absence".to_owned()),
        ));
        let handle = BackendProbeHandle::start_with_backend(backend);

        assert_eq!(handle.kind(), BackendKind::Xtb);
        match wait_for_outcome(&handle) {
            BackendProbeOutcome::Failed { kind, error } => {
                assert_eq!(kind, BackendKind::Xtb);
                assert!(matches!(error, BackendError::Unavailable(_)));
                assert_eq!(
                    error.to_string(),
                    "backend unavailable: scripted xtb absence"
                );
            }
            BackendProbeOutcome::Ready(runtime) => {
                panic!(
                    "fallback must never happen; unexpectedly ready with {:?}",
                    runtime.backend_descriptor().kind()
                )
            }
        }
    }

    #[test]
    fn xtb_discovery_options_preserve_absent_or_explicit_temperature_provenance() {
        let default_config = apply_xtb_discovery_options(
            XtbConfig::new("xtb-test"),
            BackendDiscoveryOptions::default(),
        )
        .expect("default discovery options are valid");
        assert!(
            !default_config
                .numerical_settings()
                .electronic_temperature_is_explicit()
        );

        let explicit_config = apply_xtb_discovery_options(
            XtbConfig::new("xtb-test"),
            BackendDiscoveryOptions {
                xtb_electronic_temperature_override_kelvin: Some(1500.0),
            },
        )
        .expect("positive finite override is valid");
        let settings = explicit_config.numerical_settings();
        assert_eq!(settings.electronic_temperature_kelvin(), 1500.0);
        assert!(settings.electronic_temperature_is_explicit());
        assert_eq!(explicit_config.executable(), Path::new("xtb-test"));
    }

    #[test]
    fn invalid_xtb_discovery_temperature_is_rejected_by_owning_adapter_validation() {
        for temperature in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let error = apply_xtb_discovery_options(
                XtbConfig::new("xtb-test"),
                BackendDiscoveryOptions {
                    xtb_electronic_temperature_override_kelvin: Some(temperature),
                },
            )
            .expect_err("invalid xTB temperature must not reach invocation construction");
            assert!(matches!(error, BackendError::Adapter(_)));
            assert!(error.to_string().contains("finite and positive"));
        }
    }

    #[test]
    fn discover_backend_dispatches_the_exact_requested_kind() {
        // Discovery outcome depends on the machine's installation state, so
        // availability is never asserted here. What must always hold: a
        // successfully constructed adapter belongs to the requested family and
        // is never the other backend substituted as a fallback.
        if let Ok(backend) = discover_backend(BackendKind::Pyscf) {
            assert_eq!(backend.kind(), BackendKind::Pyscf);
        }
        if let Ok(backend) = discover_backend(BackendKind::Xtb) {
            assert_eq!(backend.kind(), BackendKind::Xtb);
        }
    }

    #[test]
    fn tblite_discovery_never_substitutes_another_backend_kind() {
        // Construction is unconditional and pure: no native probing happens at
        // this boundary, and no other backend may be substituted as a fallback.
        let backend = discover_backend(BackendKind::Tblite)
            .expect("the compiled tblite adapter shell must construct without probing");
        assert_eq!(backend.kind(), BackendKind::Tblite);
    }

    #[test]
    fn tblite_discovery_with_xtb_options_ignores_the_xtb_only_temperature_override() {
        // The xTB-only temperature override is meaningless for tblite and is
        // deliberately ignored rather than validated for it: even a nonsensical
        // NaN value cannot affect construction, and no fallback backend appears.
        let options = BackendDiscoveryOptions {
            xtb_electronic_temperature_override_kelvin: Some(f64::NAN),
        };
        let backend = discover_backend_with_options(BackendKind::Tblite, options)
            .expect("the compiled tblite adapter shell must construct without probing");
        assert_eq!(backend.kind(), BackendKind::Tblite);
    }
}
