//! Cancellable local subprocess execution shared by backend adapters.
//!
//! Child standard input, output and error are redirected through files in a
//! per-run temporary capture directory rather than pipes. This eliminates the
//! classic deadlock in which a child blocks because nobody is draining a full
//! pipe while the parent is blocked waiting for process exit, and it also
//! eliminates the symmetric stdin deadlock in which the parent blocks writing
//! to a child that never consumes its standard input. No pipe is ever created,
//! so no pipe buffer can ever fill, and no reader or writer thread is needed.
//!
//! The capture files are temporary supervision buffers only; backend-specific
//! input/output files remain the adapter's responsibility.
//!
//! Supervision properties of [`run_process_with_input`]:
//!
//! * The wall-clock timeout covers the whole operation from entry to observed
//!   exit, including spawn and input staging. Portable process APIs do not
//!   expose the exact instant of exit, so an exit observed by a supervision
//!   poll is classified as an exit even when the poll itself wakes just after
//!   the deadline; a child still running at that poll is timed out. Timeout
//!   and cancellation both request termination and wait for it with the bounded
//!   grace period documented below before returning; partial output is
//!   deliberately discarded because a killed backend process cannot provide a
//!   complete validated scientific result.
//! * Captured stdout/stderr are bounded per stream. A child that floods a
//!   stream past its limit is terminated and reported as an error, never as a
//!   truncated success.
//! * Termination waits for the child with a bounded grace period. If the OS
//!   cannot deliver process death within that period (for example a process
//!   stuck in uninterruptible kernel I/O on Unix), the runner abandons the
//!   child rather than blocking the backend worker thread forever. This last
//!   resort is logged and is not expected to occur for xtb or Python backends.
//!
//! Platform notes: killing affects the direct child only. Neither xtb nor the
//! PySCF worker interpreter spawn detached grandchildren during a single
//! point, so no platform-specific process-tree or job-object control is used.
//! Everything in this module is portable across Windows, macOS and Linux.

use std::fs;
use std::io::{self, Read};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::backend::BackendError;

/// Default per-stream capture limit: 64 MiB.
///
/// Legitimate xtb and PySCF single-point output is orders of magnitude smaller
/// than this. The limit exists so a malfunctioning backend cannot fill the
/// system temporary directory or exhaust memory while diagnostics are decoded.
pub const DEFAULT_MAX_CAPTURE_BYTES: u64 = 64 * 1024 * 1024;

/// Interval between supervision polls while the child is running.
const POLL_INTERVAL: Duration = Duration::from_millis(5);

/// Bounded grace period for the OS to complete process termination after
/// `kill`. Normal termination is reaped within milliseconds; this bound only
/// matters when the kernel cannot kill the child at all.
const KILL_GRACE_PERIOD: Duration = Duration::from_secs(5);

/// Explicit per-stream capture limits for one subprocess.
///
/// The limits are supervision guardrails, not scientific parameters: output
/// within the limits is captured verbatim and output beyond them fails the run
/// instead of being silently truncated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProcessLimits {
    max_stdout_bytes: u64,
    max_stderr_bytes: u64,
}

impl ProcessLimits {
    /// Constructs explicit per-stream capture limits in bytes.
    pub const fn new(max_stdout_bytes: u64, max_stderr_bytes: u64) -> Self {
        Self {
            max_stdout_bytes,
            max_stderr_bytes,
        }
    }

    /// Maximum captured stdout bytes before the run fails.
    pub const fn max_stdout_bytes(&self) -> u64 {
        self.max_stdout_bytes
    }

    /// Maximum captured stderr bytes before the run fails.
    pub const fn max_stderr_bytes(&self) -> u64 {
        self.max_stderr_bytes
    }
}

impl Default for ProcessLimits {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_CAPTURE_BYTES, DEFAULT_MAX_CAPTURE_BYTES)
    }
}

/// Output captured from a subprocess that exited without adapter cancellation
/// or timeout.
#[derive(Debug)]
pub struct CompletedProcess {
    status: ExitStatus,
    stdout: String,
    stderr: String,
    elapsed: Duration,
}

impl CompletedProcess {
    /// Platform exit status.
    pub const fn status(&self) -> ExitStatus {
        self.status
    }

    /// Whether the process exited with status zero.
    pub fn success(&self) -> bool {
        self.status.success()
    }

    /// Lossily decoded stdout. Backend parse errors must treat this as
    /// diagnostics, never as authoritative data.
    pub fn stdout(&self) -> &str {
        &self.stdout
    }

    /// Lossily decoded stderr. Backend parse errors must treat this as
    /// diagnostics, never as authoritative data.
    pub fn stderr(&self) -> &str {
        &self.stderr
    }

    /// Wall-clock runtime observed by the adapter, measured from runner entry
    /// (including spawn and input staging) to observed process exit.
    pub const fn elapsed(&self) -> Duration {
        self.elapsed
    }
}

/// Formats a duration as exact seconds with trailing zeros trimmed, keeping
/// full subsecond precision: `120`, `1.5`, `0.25` or `0.000000001`.
///
/// The decimal expansion of a `Duration` is exact because it is stored as
/// seconds plus nanoseconds, so trimming never loses information.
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

/// Reads a capture file with a hard byte limit. Returns an error rather than
/// truncated data when the file exceeds `limit` bytes: partial output must
/// never be mistaken for a complete capture.
fn read_capture_bounded(
    path: &std::path::Path,
    limit: u64,
    stream_name: &str,
) -> Result<String, BackendError> {
    let file = fs::File::open(path).map_err(|error| {
        BackendError::Process(format!(
            "could not open subprocess {stream_name} capture `{}`: {error}",
            path.display()
        ))
    })?;
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| {
            BackendError::Process(format!(
                "could not read subprocess {stream_name} capture `{}`: {error}",
                path.display()
            ))
        })?;
    if bytes.len() as u64 > limit {
        return Err(BackendError::Process(format!(
            "subprocess {stream_name} exceeded the {limit} byte capture limit; \
             the run failed and the output was discarded"
        )));
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Current length of a capture file, or `None` when it cannot be determined.
/// A transient metadata failure is not fatal to supervision: the bounded read
/// after process exit enforces the limit regardless.
fn capture_len(path: &std::path::Path) -> Option<u64> {
    fs::metadata(path).ok().map(|metadata| metadata.len())
}

/// Minimal child-process supervision surface used by the runner.
///
/// Production supervision uses [`std::process::Child`]. The narrow trait also
/// lets tests script exit/wait ordering deterministically without relying on
/// nanosecond-scale real-time races.
trait SupervisedChild {
    fn try_wait(&mut self) -> io::Result<Option<ExitStatus>>;
    fn kill(&mut self) -> io::Result<()>;
}

impl SupervisedChild for std::process::Child {
    fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        std::process::Child::try_wait(self)
    }

    fn kill(&mut self) -> io::Result<()> {
        std::process::Child::kill(self)
    }
}

/// Terminates the child and reaps it, bounding the total wait so a stuck
/// process cannot block the backend worker thread forever.
///
/// `Child::kill` is non-blocking on all supported platforms; when it succeeds,
/// process death is normally observable within milliseconds. If the child is
/// still running after [`KILL_GRACE_PERIOD`] the kernel has failed to kill it
/// (for example uninterruptible I/O on Unix). In that case there is no safer
/// fallback that preserves cancellation: the child is abandoned and a warning
/// is logged rather than deadlocking the caller. Abandoning leaks the child
/// process until it eventually dies and, on Windows, can leave the per-run
/// capture directory behind because the child still holds it open.
fn terminate_child<C: SupervisedChild>(child: &mut C) {
    if let Err(error) = child.kill()
        && error.kind() != std::io::ErrorKind::InvalidInput
    {
        // `InvalidInput` means the child had already exited, which is the
        // common race-free outcome. Any other error is reported through the
        // bounded wait below where possible; there is no safer fallback that
        // preserves cancellation.
        eprintln!("backend subprocess kill failed: {error}");
    }
    let kill_started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) => {
                if kill_started.elapsed() >= KILL_GRACE_PERIOD {
                    eprintln!(
                        "backend subprocess did not exit within \
                         {KILL_GRACE_PERIOD:?} of termination; abandoning it"
                    );
                    return;
                }
                thread::sleep(POLL_INTERVAL);
            }
            Err(error) => {
                eprintln!("backend subprocess wait after termination failed: {error}");
                return;
            }
        }
    }
}

/// Builds the completed-process result for an observed exit, enforcing the
/// bounded capture reads before any output can be committed.
fn completed_process_output(
    status: ExitStatus,
    started: Instant,
    limits: &ProcessLimits,
    stdout_path: &std::path::Path,
    stderr_path: &std::path::Path,
) -> Result<CompletedProcess, BackendError> {
    let stdout = read_capture_bounded(stdout_path, limits.max_stdout_bytes(), "stdout")?;
    let stderr = read_capture_bounded(stderr_path, limits.max_stderr_bytes(), "stderr")?;
    Ok(CompletedProcess {
        status,
        stdout,
        stderr,
        elapsed: started.elapsed(),
    })
}

/// Supervises one spawned child until exit, cancellation, timeout, capture
/// overflow or wait failure.
///
/// Cancellation is checked first and therefore keeps precedence over every
/// other outcome. Exit observation deliberately comes before the deadline
/// check: `try_wait` is the only portable exit evidence available, so a child
/// observed to have exited is classified as completed even when the supervisor
/// woke slightly after the deadline. The timeout branch rechecks once more
/// immediately before killing so an exit arriving between those two cheap
/// operations is still classified correctly. A child still running at that
/// recheck is then terminated as timed out. Completed output is still read
/// through the bounded capture enforcement path, so this ordering never turns
/// oversized output into a truncated success.
fn supervise_child<C: SupervisedChild>(
    child: &mut C,
    started: Instant,
    timeout: Duration,
    cancel: &AtomicBool,
    limits: &ProcessLimits,
    stdout_path: &std::path::Path,
    stderr_path: &std::path::Path,
) -> Result<CompletedProcess, BackendError> {
    loop {
        // Cancellation is checked first: a superseded input must never commit
        // a result even when the process happened to finish concurrently.
        if cancel.load(Ordering::Relaxed) {
            terminate_child(child);
            return Err(BackendError::Cancelled);
        }

        match child.try_wait() {
            Ok(Some(status)) => {
                return completed_process_output(status, started, limits, stdout_path, stderr_path);
            }
            Ok(None) => {}
            Err(error) => {
                terminate_child(child);
                return Err(BackendError::Process(format!(
                    "could not wait for backend subprocess: {error}"
                )));
            }
        }

        if started.elapsed() > timeout {
            // Recheck immediately before termination: the child may have
            // exited in the tiny interval between the first exit poll and the
            // deadline check. A residual race after this second poll is
            // unavoidable because portable process APIs provide no atomic
            // exit-and-timestamp operation, but no already observed exit is
            // killed or misclassified.
            match child.try_wait() {
                Ok(Some(status)) => {
                    return completed_process_output(
                        status,
                        started,
                        limits,
                        stdout_path,
                        stderr_path,
                    );
                }
                Ok(None) => {}
                Err(error) => {
                    terminate_child(child);
                    return Err(BackendError::Process(format!(
                        "could not wait for backend subprocess: {error}"
                    )));
                }
            }
            terminate_child(child);
            return Err(BackendError::Timeout(format!(
                "process exceeded the {} s adapter limit",
                format_seconds_exact(timeout)
            )));
        }
        if let Some(len) = capture_len(stdout_path)
            && len > limits.max_stdout_bytes()
        {
            terminate_child(child);
            return Err(BackendError::Process(format!(
                "subprocess stdout exceeded the {} byte capture limit; \
                 the run failed and the output was discarded",
                limits.max_stdout_bytes()
            )));
        }
        if let Some(len) = capture_len(stderr_path)
            && len > limits.max_stderr_bytes()
        {
            terminate_child(child);
            return Err(BackendError::Process(format!(
                "subprocess stderr exceeded the {} byte capture limit; \
                 the run failed and the output was discarded",
                limits.max_stderr_bytes()
            )));
        }

        thread::sleep(POLL_INTERVAL);
    }
}

/// Runs a blocking subprocess with optional stdin bytes, wall-clock timeout
/// and cooperative cancellation, using [`ProcessLimits::default`].
///
/// The calling thread is expected to be a backend worker thread, not the UI
/// thread. Cancellation and timeout both terminate the child process and wait
/// for it before returning. Partial output is deliberately discarded: a killed
/// backend process cannot provide a complete validated scientific result.
pub fn run_process_with_input(
    command: &mut Command,
    input: Option<&[u8]>,
    timeout: Duration,
    cancel: &AtomicBool,
) -> Result<CompletedProcess, BackendError> {
    run_process_with_limits(command, input, timeout, cancel, &ProcessLimits::default())
}

/// Runs a blocking subprocess like [`run_process_with_input`] with explicit
/// per-stream capture limits.
///
/// The command's standard stream configuration is taken over for the duration
/// of the call and reset to null afterwards; build a fresh `Command` for each
/// run rather than reusing one. All input, output and error streams are
/// staged through files in a per-run temporary directory, so no pipe deadlock
/// is possible in either direction:
/// a child that never reads its standard input cannot block the runner, and a
/// child that writes more than a pipe could hold cannot block either. Stream
/// behavior in detail:
///
/// * `input` bytes are written to a staging file before spawn and the child
///   reads them from that file. Writing cannot block on child behavior. With
///   `None`, the child reads immediate end-of-file from the null device.
/// * stdout and stderr are captured to files the child writes directly. If
///   either stream grows past its limit, the child is terminated and the run
///   fails with [`BackendError::Process`]; the partial capture is discarded.
/// * The timeout covers the entire operation starting at function entry,
///   including input staging and spawn. Termination of a child still running
///   at the first supervision poll after the limit is bounded by the
///   documented kill grace period; an exit observed at that boundary poll is
///   classified as an exit rather than being killed retroactively.
///
/// The timeout error message preserves subsecond precision (for example
/// `0.25 s`), so sub-second adapter limits remain diagnosable.
pub fn run_process_with_limits(
    command: &mut Command,
    input: Option<&[u8]>,
    timeout: Duration,
    cancel: &AtomicBool,
    limits: &ProcessLimits,
) -> Result<CompletedProcess, BackendError> {
    // The clock starts at entry so the entire operation, including input
    // staging and spawn, is bounded by the adapter's wall-clock limit.
    let started = Instant::now();

    if cancel.load(Ordering::Relaxed) {
        return Err(BackendError::Cancelled);
    }

    // The distinctive prefix makes leftover capture directories attributable
    // in a shared system temporary directory; a correct run always removes
    // its own directory again on every path.
    let capture_dir = tempfile::Builder::new()
        .prefix("interactive-qc-capture-")
        .tempdir()
        .map_err(|error| {
            BackendError::Process(format!(
                "could not create subprocess output capture directory: {error}"
            ))
        })?;
    let stdout_path = capture_dir.path().join("stdout.txt");
    let stderr_path = capture_dir.path().join("stderr.txt");
    let stdout_file = fs::File::create(&stdout_path).map_err(|error| {
        BackendError::Process(format!(
            "could not create stdout capture `{}`: {error}",
            stdout_path.display()
        ))
    })?;
    let stderr_file = fs::File::create(&stderr_path).map_err(|error| {
        BackendError::Process(format!(
            "could not create stderr capture `{}`: {error}",
            stderr_path.display()
        ))
    })?;

    // Standard input is staged through a file rather than a pipe. Writing the
    // file cannot block on child behavior, unlike a pipe write, which can
    // deadlock when the child never reads. The input is already resident in
    // memory, so staging it adds one bounded linear copy.
    let stdin_stdio = if let Some(bytes) = input {
        let stdin_path = capture_dir.path().join("stdin.bin");
        fs::write(&stdin_path, bytes).map_err(|error| {
            BackendError::Process(format!(
                "could not stage subprocess input `{}`: {error}",
                stdin_path.display()
            ))
        })?;
        let stdin_file = fs::File::open(&stdin_path).map_err(|error| {
            BackendError::Process(format!(
                "could not reopen staged subprocess input `{}`: {error}",
                stdin_path.display()
            ))
        })?;
        Stdio::from(stdin_file)
    } else {
        Stdio::null()
    };

    command
        .stdin(stdin_stdio)
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file));

    let mut child = command.spawn().map_err(|error| {
        BackendError::Process(format!("could not spawn backend subprocess: {error}"))
    })?;

    // The child received its own duplicated copies of the capture handles at
    // spawn. Replacing the parent-side copies releases them: on Windows an
    // open handle keeps the capture file present in its directory, which
    // would defeat per-run cleanup when the capture directory is removed at
    // the end of this function. Reconfiguring `command` after spawn is
    // permitted because it only affects subsequent spawns.
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    supervise_child(
        &mut child,
        started,
        timeout,
        cancel,
        limits,
        &stdout_path,
        &stderr_path,
    )
}

#[cfg(test)]
mod tests {
    //! Cross-platform subprocess tests.
    //!
    //! The child processes are this test binary re-executing itself with one
    //! exact test filter, so no external program (Python, xtb, a shell) is
    //! required. The harness prints progress noise to stdout even with
    //! `--quiet`, so child payloads are framed between distinctive byte
    //! markers and the parent extracts them; child stderr is used unframed
    //! where convenient because libtest never writes to stderr. In a normal
    //! test run the entry point sees no mode variable and passes trivially.

    use super::*;
    use std::collections::VecDeque;
    use std::io::Write as _;
    use std::sync::Arc;

    const MODE_ENV: &str = "INTERACTIVE_QC_PROCESS_TEST_MODE";
    const HEARTBEAT_ENV: &str = "INTERACTIVE_QC_PROCESS_TEST_HEARTBEAT";
    const BEGIN_MARKER: &[u8] = b"interactive-qc-child-begin-0486e53d";
    const END_MARKER: &[u8] = b"interactive-qc-child-end-94872f4c";

    /// Test-child entry point. Runs as an ordinary passing test when the mode
    /// variable is absent; otherwise performs the supervised behavior selected
    /// by the mode and usually exits the process directly.
    #[test]
    fn child_test_entry() {
        let Ok(mode) = std::env::var(MODE_ENV) else {
            return;
        };
        match mode.as_str() {
            "echo" => {
                write_framed_stdout(b"hello from child");
                std::process::exit(0);
            }
            "echo-both" => {
                write_framed_stdout(b"out-payload");
                write_framed_stderr(b"err-payload");
                std::process::exit(0);
            }
            "fail" => {
                write_framed_stderr(b"failure diagnostics");
                std::process::exit(7);
            }
            "binary-out" => {
                write_framed_stdout(b"A\xff\xfeB");
                std::process::exit(0);
            }
            "cat" => {
                let mut input = Vec::new();
                std::io::stdin()
                    .read_to_end(&mut input)
                    .expect("child stdin read");
                write_framed_stdout(&input);
                std::process::exit(0);
            }
            "stdin-report" => {
                let mut input = Vec::new();
                std::io::stdin()
                    .read_to_end(&mut input)
                    .expect("child stdin read");
                let sum: u64 = input.iter().map(|byte| u64::from(*byte)).sum();
                let report = format!("len={} sum={sum}", input.len());
                write_framed_stdout(report.as_bytes());
                std::process::exit(0);
            }
            "spew" => {
                // Two megabyte-class streams: large enough that no pipe-based
                // implementation could survive without draining both streams
                // concurrently.
                let stdout_bytes = vec![b'x'; 3 * 1024 * 1024];
                let stderr_bytes = vec![b'y'; 2 * 1024 * 1024];
                write_framed_stdout(&stdout_bytes);
                write_framed_stderr(&stderr_bytes);
                std::process::exit(0);
            }
            "sleep" => {
                thread::sleep(Duration::from_secs(60));
                std::process::exit(0);
            }
            "out-then-sleep" => {
                write_framed_stdout(b"partial output that must never be committed");
                thread::sleep(Duration::from_secs(60));
                std::process::exit(0);
            }
            "heartbeat" => {
                // Beats every 100 ms into the file named by HEARTBEAT_ENV so
                // the parent can prove process death after termination: a live
                // child keeps the file growing, a dead one freezes it.
                let path = std::env::var(HEARTBEAT_ENV).expect("heartbeat path");
                let deadline = Instant::now() + Duration::from_secs(60);
                while Instant::now() < deadline {
                    let mut file = fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&path)
                        .expect("open heartbeat file");
                    file.write_all(b"beat\n").expect("write heartbeat");
                    file.flush().expect("flush heartbeat");
                    drop(file);
                    thread::sleep(Duration::from_millis(100));
                }
                std::process::exit(0);
            }
            "ignore-stdin-sleep" => {
                // Never touches stdin; supervises the regression in which a
                // pipe write of more than one pipe buffer blocked forever.
                thread::sleep(Duration::from_secs(2));
                std::process::exit(0);
            }
            "exit-fast-ignore-stdin" => {
                std::process::exit(0);
            }
            "self-run-echo" => {
                // The child itself acts as a runner parent: its capture
                // directory lands in the private temporary root the test
                // injects through the environment, so the test can check for
                // leaked capture directories after this process exits.
                let cancel = AtomicBool::new(false);
                match run_process_with_input(
                    &mut child_command("echo"),
                    None,
                    Duration::from_secs(15),
                    &cancel,
                ) {
                    Ok(_) => {
                        write_framed_stdout(b"self-run-ok");
                        std::process::exit(0);
                    }
                    Err(error) => {
                        write_framed_stderr(format!("self-run failed: {error}").as_bytes());
                        std::process::exit(3);
                    }
                }
            }
            other => {
                eprintln!("unknown child mode {other}");
                std::process::exit(90);
            }
        }
    }

    fn write_framed_stdout(payload: &[u8]) {
        let mut stdout = std::io::stdout();
        stdout.write_all(BEGIN_MARKER).expect("begin marker");
        stdout.write_all(payload).expect("payload");
        stdout.write_all(END_MARKER).expect("end marker");
        stdout.flush().expect("flush stdout");
    }

    fn write_framed_stderr(payload: &[u8]) {
        let mut stderr = std::io::stderr();
        stderr.write_all(BEGIN_MARKER).expect("begin marker");
        stderr.write_all(payload).expect("payload");
        stderr.write_all(END_MARKER).expect("end marker");
        stderr.flush().expect("flush stderr");
    }

    /// Builds the self-spawning child command for one supervised mode.
    fn child_command(mode: &str) -> Command {
        let exe = std::env::current_exe().expect("test binary path");
        let mut command = Command::new(exe);
        // libtest prints test paths without the crate name and matches
        // positional filters as substrings, so a distinctive substring filter
        // is more robust than `--exact` combined with `module_path!()`. No
        // other test in this binary contains `child_test_entry` in its path.
        command
            .arg("child_test_entry")
            .arg("--nocapture")
            .arg("--quiet")
            .arg("--test-threads=1")
            .env(MODE_ENV, mode);
        command
    }

    /// Extracts framed payload bytes from a lossily decoded capture. Payloads
    /// used with exact assertions are ASCII, so the lossless requirement of
    /// the conversion is satisfied.
    fn extract_framed(stream: &str) -> Option<Vec<u8>> {
        let bytes = stream.as_bytes();
        let begin = bytes
            .windows(BEGIN_MARKER.len())
            .position(|window| window == BEGIN_MARKER)?;
        let payload_start = begin + BEGIN_MARKER.len();
        let end = bytes[payload_start..]
            .windows(END_MARKER.len())
            .position(|window| window == END_MARKER)?;
        Some(bytes[payload_start..payload_start + end].to_vec())
    }

    fn run_mode(
        mode: &str,
        input: Option<&[u8]>,
        timeout: Duration,
        cancel: &AtomicBool,
    ) -> Result<CompletedProcess, BackendError> {
        run_process_with_input(&mut child_command(mode), input, timeout, cancel)
    }

    /// Scriptable supervision child. It never creates a real process after the
    /// one reusable status value is harvested, so deadline/exit ordering tests
    /// are deterministic rather than nanosecond-scale timing races.
    struct FakeChild {
        final_status: ExitStatus,
        exit_status: Option<ExitStatus>,
        scripted_wait_outcomes: VecDeque<Option<ExitStatus>>,
        kill_calls: usize,
        try_wait_calls: usize,
    }

    impl FakeChild {
        fn exited(status: ExitStatus) -> Self {
            Self {
                final_status: status,
                exit_status: Some(status),
                scripted_wait_outcomes: VecDeque::new(),
                kill_calls: 0,
                try_wait_calls: 0,
            }
        }

        fn running(status: ExitStatus) -> Self {
            Self {
                final_status: status,
                exit_status: None,
                scripted_wait_outcomes: VecDeque::new(),
                kill_calls: 0,
                try_wait_calls: 0,
            }
        }

        fn exiting_on_second_wait(status: ExitStatus) -> Self {
            let mut child = Self::running(status);
            child.scripted_wait_outcomes.push_back(None);
            child.scripted_wait_outcomes.push_back(Some(status));
            child
        }
    }

    impl SupervisedChild for FakeChild {
        fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
            self.try_wait_calls += 1;
            if let Some(scripted) = self.scripted_wait_outcomes.pop_front() {
                if scripted.is_some() {
                    self.exit_status = scripted;
                }
                return Ok(scripted);
            }
            Ok(self.exit_status)
        }

        fn kill(&mut self) -> io::Result<()> {
            self.kill_calls += 1;
            self.exit_status = Some(self.final_status);
            Ok(())
        }
    }

    fn successful_exit_status() -> ExitStatus {
        let mut command = child_command("echo");
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let status = command.status().expect("harvest a successful exit status");
        assert!(status.success());
        status
    }

    fn empty_capture_files() -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
        let dir = tempfile::tempdir().expect("capture tempdir");
        let stdout_path = dir.path().join("stdout.txt");
        let stderr_path = dir.path().join("stderr.txt");
        fs::write(&stdout_path, b"").expect("empty stdout capture");
        fs::write(&stderr_path, b"").expect("empty stderr capture");
        (dir, stdout_path, stderr_path)
    }

    #[test]
    fn exit_observation_precedes_deadline_check_at_boundary() {
        // The artificially expired start simulates a supervisor that slept
        // across the deadline and woke in the same boundary race the old
        // ordering mishandled. The fake child is already reaped by `try_wait`;
        // observing that real exit must win over the timeout branch without
        // depending on process scheduling at a precise nanosecond.
        let status = successful_exit_status();
        let mut child = FakeChild::exited(status);
        let (_dir, stdout_path, stderr_path) = empty_capture_files();
        let cancel = AtomicBool::new(false);
        let started = Instant::now()
            .checked_sub(Duration::from_millis(250))
            .expect("test instant must support subtraction");
        let completed = supervise_child(
            &mut child,
            started,
            Duration::from_millis(100),
            &cancel,
            &ProcessLimits::default(),
            &stdout_path,
            &stderr_path,
        )
        .expect("an observed clean exit must not be misclassified as a timeout");

        assert!(completed.success());
        assert!(
            completed.elapsed() > Duration::from_millis(100),
            "the regression setup must observe exit only after the nominal deadline"
        );
        assert_eq!(child.try_wait_calls, 1);
        assert_eq!(child.kill_calls, 0, "an exited child must not be killed");
    }

    #[test]
    fn exit_between_first_poll_and_deadline_decision_is_recovered() {
        // Script `None` followed by `Some(status)`: the child exits in the
        // tiny interval between the first exit poll and the timeout decision.
        // The immediate pre-termination recheck must observe that clean exit
        // instead of killing and misclassifying it.
        let status = successful_exit_status();
        let mut child = FakeChild::exiting_on_second_wait(status);
        let (_dir, stdout_path, stderr_path) = empty_capture_files();
        let cancel = AtomicBool::new(false);
        let started = Instant::now()
            .checked_sub(Duration::from_millis(250))
            .expect("test instant must support subtraction");
        let completed = supervise_child(
            &mut child,
            started,
            Duration::from_millis(100),
            &cancel,
            &ProcessLimits::default(),
            &stdout_path,
            &stderr_path,
        )
        .expect("the pre-termination recheck must classify the observed exit");

        assert!(completed.success());
        assert_eq!(child.try_wait_calls, 2);
        assert_eq!(child.kill_calls, 0, "an exited child must not be killed");
    }

    #[test]
    fn child_still_running_at_deadline_is_timeout_and_killed() {
        // Same expired-deadline setup, but `try_wait` reports no exit. The
        // reordered exit check must not weaken the timeout for a real survivor.
        let status = successful_exit_status();
        let mut child = FakeChild::running(status);
        let (_dir, stdout_path, stderr_path) = empty_capture_files();
        let cancel = AtomicBool::new(false);
        let started = Instant::now()
            .checked_sub(Duration::from_millis(250))
            .expect("test instant must support subtraction");
        let error = supervise_child(
            &mut child,
            started,
            Duration::from_millis(100),
            &cancel,
            &ProcessLimits::default(),
            &stdout_path,
            &stderr_path,
        )
        .expect_err("a child still running at the deadline must time out");

        assert!(
            matches!(error, BackendError::Timeout(_)),
            "expected timeout, got {error:?}"
        );
        assert_eq!(child.kill_calls, 1, "the timed-out child must be killed");
        assert!(
            child.try_wait_calls >= 2,
            "termination should reap the child after the initial running observation"
        );
    }

    #[test]
    fn cancellation_precedes_even_an_already_observable_exit() {
        // Cancellation remains first in the supervision loop: even when the
        // scripted child could be reaped immediately, a superseded run must be
        // cancelled rather than committing the concurrent result.
        let status = successful_exit_status();
        let mut child = FakeChild::exited(status);
        let (_dir, stdout_path, stderr_path) = empty_capture_files();
        let cancel = AtomicBool::new(true);
        let error = supervise_child(
            &mut child,
            Instant::now(),
            Duration::from_secs(10),
            &cancel,
            &ProcessLimits::default(),
            &stdout_path,
            &stderr_path,
        )
        .expect_err("cancellation must win over the concurrent exit");

        assert!(
            matches!(error, BackendError::Cancelled),
            "expected cancellation, got {error:?}"
        );
        assert_eq!(child.kill_calls, 1);
    }

    #[test]
    fn cancellation_precedes_timeout_when_both_are_present_at_the_deadline() {
        // Cancellation is deliberately the first supervision check. When a run
        // is both superseded and already past its wall-clock limit, the outcome
        // must remain `Cancelled`; timeout must not seize precedence merely
        // because the deadline has also elapsed.
        let status = successful_exit_status();
        let mut child = FakeChild::running(status);
        let (_dir, stdout_path, stderr_path) = empty_capture_files();
        let cancel = AtomicBool::new(true);
        let started = Instant::now()
            .checked_sub(Duration::from_millis(250))
            .expect("test instant must support subtraction");
        let error = supervise_child(
            &mut child,
            started,
            Duration::from_millis(100),
            &cancel,
            &ProcessLimits::default(),
            &stdout_path,
            &stderr_path,
        )
        .expect_err("cancellation must win over the simultaneous timeout");

        assert!(
            matches!(error, BackendError::Cancelled),
            "expected cancellation, got {error:?}"
        );
        assert_eq!(child.kill_calls, 1);
    }

    #[test]
    fn oversized_output_from_exited_child_still_fails_after_reordering() {
        // Exit is now observed before the polling capture-length checks. This
        // does not weaken bounded capture semantics: the post-exit bounded read
        // remains authoritative and the oversized output is discarded.
        let status = successful_exit_status();
        let mut child = FakeChild::exited(status);
        let (_dir, stdout_path, stderr_path) = empty_capture_files();
        fs::write(&stdout_path, b"too much").expect("oversized stdout capture");
        let cancel = AtomicBool::new(false);
        let error = supervise_child(
            &mut child,
            Instant::now(),
            Duration::from_secs(10),
            &cancel,
            &ProcessLimits::new(4, 1024),
            &stdout_path,
            &stderr_path,
        )
        .expect_err("oversized output must fail even when exit is observed first");

        let BackendError::Process(message) = error else {
            panic!("expected process error, got {error:?}");
        };
        assert!(
            message.contains("exceeded the 4 byte capture limit"),
            "unexpected message `{message}`"
        );
        assert_eq!(child.kill_calls, 0);
    }

    #[test]
    fn oversized_stderr_from_child_exiting_at_timeout_recheck_still_fails() {
        // Force the exact final-`try_wait` timeout recheck to be the operation
        // that observes exit. That exit path uses the same bounded capture reads
        // as the first poll, so stderr bursting past its limit before exit must
        // fail instead of slipping through as a truncated successful capture.
        let status = successful_exit_status();
        let mut child = FakeChild::exiting_on_second_wait(status);
        let (_dir, stdout_path, stderr_path) = empty_capture_files();
        fs::write(&stderr_path, b"too much").expect("oversized stderr capture");
        let cancel = AtomicBool::new(false);
        let started = Instant::now()
            .checked_sub(Duration::from_millis(250))
            .expect("test instant must support subtraction");
        let error = supervise_child(
            &mut child,
            started,
            Duration::from_millis(100),
            &cancel,
            &ProcessLimits::new(1024, 4),
            &stdout_path,
            &stderr_path,
        )
        .expect_err("oversized stderr must fail even when exit is observed at the recheck");

        let BackendError::Process(message) = error else {
            panic!("expected process error, got {error:?}");
        };
        assert!(
            message.contains("stderr exceeded the 4 byte capture limit"),
            "unexpected message `{message}`"
        );
        assert_eq!(child.try_wait_calls, 2);
        assert_eq!(child.kill_calls, 0, "an exited child must not be killed");
    }

    #[test]
    fn success_captures_stdout_status_and_elapsed() {
        let cancel = AtomicBool::new(false);
        let completed = run_mode("echo", None, Duration::from_secs(20), &cancel)
            .expect("echo child should succeed");
        assert!(completed.success());
        assert_eq!(completed.status().code(), Some(0));
        assert_eq!(
            extract_framed(completed.stdout()).as_deref(),
            Some(b"hello from child".as_slice())
        );
        assert!(completed.elapsed() > Duration::ZERO);
        assert!(completed.elapsed() < Duration::from_secs(20));
    }

    #[test]
    fn stderr_and_nonzero_exit_are_captured() {
        let cancel = AtomicBool::new(false);
        let completed = run_mode("fail", None, Duration::from_secs(20), &cancel)
            .expect("nonzero exit is still a completed process");
        assert!(!completed.success());
        assert_eq!(completed.status().code(), Some(7));
        assert_eq!(
            extract_framed(completed.stderr()).as_deref(),
            Some(b"failure diagnostics".as_slice())
        );
    }

    #[test]
    fn non_utf8_output_is_lossily_decoded_not_fatal() {
        // Captured output is diagnostics, never authoritative data: invalid
        // UTF-8 must not fail the run or the decoding, and the framing markers
        // around the payload must survive the lossy conversion.
        let cancel = AtomicBool::new(false);
        let completed = run_mode("binary-out", None, Duration::from_secs(20), &cancel)
            .expect("binary output must not fail the run");
        assert!(completed.success());
        assert_eq!(
            extract_framed(completed.stdout()).as_deref(),
            Some("A\u{FFFD}\u{FFFD}B".as_bytes())
        );
    }

    #[test]
    fn both_streams_are_captured_simultaneously() {
        let cancel = AtomicBool::new(false);
        let completed = run_mode("echo-both", None, Duration::from_secs(20), &cancel)
            .expect("echo-both child should succeed");
        assert_eq!(
            extract_framed(completed.stdout()).as_deref(),
            Some(b"out-payload".as_slice())
        );
        assert_eq!(
            extract_framed(completed.stderr()).as_deref(),
            Some(b"err-payload".as_slice())
        );
    }

    #[test]
    fn stdin_text_roundtrips_verbatim() {
        let cancel = AtomicBool::new(false);
        let input = "first line\nsecond line with unicode é€\n".repeat(2000);
        let completed = run_mode(
            "cat",
            Some(input.as_bytes()),
            Duration::from_secs(20),
            &cancel,
        )
        .expect("cat child should succeed");
        assert_eq!(
            extract_framed(completed.stdout()).as_deref(),
            Some(input.as_bytes())
        );
    }

    #[test]
    fn empty_stdin_is_distinct_from_absent_stdin() {
        let cancel = AtomicBool::new(false);
        let completed = run_mode("cat", Some(b""), Duration::from_secs(20), &cancel)
            .expect("cat child with empty input should succeed");
        assert_eq!(
            extract_framed(completed.stdout()).as_deref(),
            Some(b"".as_slice())
        );
    }

    #[test]
    fn binary_stdin_reaches_child_verbatim() {
        // Every possible byte value including NUL and non-UTF-8 bytes: the
        // input path must be binary clean even though captured output is
        // lossily decoded by API contract.
        let input: Vec<u8> = (0..=255u8).cycle().take(257 * 13).collect();
        let expected_sum: u64 = input.iter().map(|byte| u64::from(*byte)).sum();
        let cancel = AtomicBool::new(false);
        let completed = run_mode(
            "stdin-report",
            Some(&input),
            Duration::from_secs(20),
            &cancel,
        )
        .expect("stdin-report child should succeed");
        let report = extract_framed(completed.stdout()).expect("framed report");
        let report = String::from_utf8(report).expect("report is ascii");
        assert_eq!(report, format!("len={} sum={expected_sum}", input.len()));
    }

    #[test]
    fn large_simultaneous_output_does_not_deadlock() {
        let cancel = AtomicBool::new(false);
        let started = Instant::now();
        let completed = run_mode("spew", None, Duration::from_secs(60), &cancel)
            .expect("spew child should succeed without deadlock");
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "megabyte-class output should complete far faster than the timeout"
        );
        let stdout = extract_framed(completed.stdout()).expect("framed stdout");
        let stderr = extract_framed(completed.stderr()).expect("framed stderr");
        assert_eq!(stdout.len(), 3 * 1024 * 1024);
        assert_eq!(stderr.len(), 2 * 1024 * 1024);
        assert!(stdout.iter().all(|byte| *byte == b'x'));
        assert!(stderr.iter().all(|byte| *byte == b'y'));
    }

    #[test]
    fn input_larger_than_a_pipe_buffer_never_blocks_when_child_ignores_stdin() {
        // Two megabytes of stdin for a child that never reads it. With pipe
        // redirection the parent-side write would block forever once the pipe
        // buffer filled; staging through a file cannot block on the child.
        let input = vec![b'z'; 2 * 1024 * 1024];
        let cancel = AtomicBool::new(false);
        let started = Instant::now();
        let completed = run_mode(
            "ignore-stdin-sleep",
            Some(&input),
            Duration::from_secs(30),
            &cancel,
        )
        .expect("child ignoring large stdin must not deadlock the runner");
        assert!(completed.success());
        assert!(
            started.elapsed() < Duration::from_secs(15),
            "run took {:?}, suspiciously close to deadlock territory",
            started.elapsed()
        );
    }

    #[test]
    fn stdin_write_cannot_defeat_the_timeout() {
        // A child that never reads stdin and keeps running is the exact pipe
        // deadlock shape: with a blocking pipe write the parent stalls in
        // `write_all` for the child's entire lifetime (here 60 s) and the
        // timeout never engages. Staging input through a file makes the write
        // independent of the child, so the 0.5 s limit kills the sleeper.
        let input = vec![b'z'; 2 * 1024 * 1024];
        let cancel = AtomicBool::new(false);
        let started = Instant::now();
        let error = run_mode("sleep", Some(&input), Duration::from_millis(500), &cancel)
            .expect_err("the sleeper must hit the timeout");
        assert!(
            matches!(error, BackendError::Timeout(_)),
            "expected timeout, got {error:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "the 60 s child must be killed near the 0.5 s limit, not after \
             its natural exit; took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn input_for_immediately_exiting_child_is_accepted() {
        let input = vec![b'q'; 1024 * 1024];
        let cancel = AtomicBool::new(false);
        let completed = run_mode(
            "exit-fast-ignore-stdin",
            Some(&input),
            Duration::from_secs(20),
            &cancel,
        )
        .expect("early-exiting child with unread input should succeed");
        assert!(completed.success());
    }

    #[test]
    fn timeout_kills_child_promptly() {
        let cancel = AtomicBool::new(false);
        let started = Instant::now();
        let error = run_mode("sleep", None, Duration::from_millis(300), &cancel)
            .expect_err("sleeping child must time out");
        assert!(
            matches!(error, BackendError::Timeout(_)),
            "expected timeout, got {error:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(15),
            "termination took {:?}; the 60 s child was not reaped promptly",
            started.elapsed()
        );
    }

    #[test]
    fn timeout_actually_kills_the_child_process() {
        // Returning promptly after a timeout is not evidence of termination:
        // the bounded-wait abandon path also returns. The heartbeat file must
        // freeze once the timeout fires, which only death of the child can do.
        let dir = tempfile::tempdir().expect("heartbeat dir");
        let heartbeat = dir.path().join("heartbeat.txt");
        let mut command = child_command("heartbeat");
        command.env(HEARTBEAT_ENV, &heartbeat);
        let cancel = AtomicBool::new(false);
        // The one-second timeout leaves generous room for process creation on
        // loaded machines: several beats must land before termination, or the
        // vacuity guard below cannot prove the child was ever alive.
        let error =
            run_process_with_input(&mut command, None, Duration::from_millis(1000), &cancel)
                .expect_err("heartbeating child must hit the timeout");
        assert!(matches!(error, BackendError::Timeout(_)));
        thread::sleep(Duration::from_millis(300));
        let len_first = fs::metadata(&heartbeat).map(|meta| meta.len()).unwrap_or(0);
        assert!(
            len_first > 0,
            "child never beat; the kill assertion would be vacuous"
        );
        thread::sleep(Duration::from_millis(700));
        let len_second = fs::metadata(&heartbeat).map(|meta| meta.len()).unwrap_or(0);
        assert_eq!(
            len_first, len_second,
            "heartbeat kept growing after the timeout: the child process survived termination"
        );
    }

    #[test]
    fn timeout_message_preserves_subsecond_precision() {
        let cancel = AtomicBool::new(false);
        let error = run_mode("sleep", None, Duration::from_millis(250), &cancel)
            .expect_err("sleeping child must time out");
        let BackendError::Timeout(message) = error else {
            panic!("expected timeout, got {error:?}");
        };
        assert!(
            message.contains("0.25 s"),
            "subsecond precision must survive in `{message}`"
        );
        assert!(
            !message.contains("the 0 s adapter limit"),
            "as_secs() truncation regression in `{message}`"
        );
    }

    #[test]
    fn timeout_never_returns_partial_output_as_success() {
        let cancel = AtomicBool::new(false);
        let result = run_mode("out-then-sleep", None, Duration::from_millis(300), &cancel);
        assert!(
            matches!(result, Err(BackendError::Timeout(_))),
            "partial output must never surface as success, got {:?}",
            result.map(|completed| completed.elapsed())
        );
    }

    #[test]
    fn cancellation_terminates_running_child() {
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancel);
        let canceller = thread::spawn(move || {
            thread::sleep(Duration::from_millis(200));
            flag.store(true, Ordering::Relaxed);
        });
        let started = Instant::now();
        let error = run_mode("sleep", None, Duration::from_secs(60), &cancel)
            .expect_err("cancelled run must fail");
        canceller.join().expect("canceller thread");
        assert!(
            matches!(error, BackendError::Cancelled),
            "expected cancellation, got {error:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(15),
            "cancellation took {:?}; the 60 s child was not reaped",
            started.elapsed()
        );
    }

    #[test]
    fn cancellation_before_start_prevents_execution() {
        // Already-cancelled work must not even spawn: the echo child would
        // finish in milliseconds, so a successful result would prove the
        // cancellation check never ran.
        let cancel = AtomicBool::new(true);
        let error = run_mode("echo", None, Duration::from_secs(20), &cancel)
            .expect_err("pre-cancelled run must fail");
        assert!(matches!(error, BackendError::Cancelled));
    }

    #[test]
    fn cancellation_never_returns_partial_output_as_success() {
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancel);
        let canceller = thread::spawn(move || {
            thread::sleep(Duration::from_millis(200));
            flag.store(true, Ordering::Relaxed);
        });
        let result = run_mode("out-then-sleep", None, Duration::from_secs(60), &cancel);
        canceller.join().expect("canceller thread");
        assert!(
            matches!(result, Err(BackendError::Cancelled)),
            "partial output must never surface as success after cancellation"
        );
    }

    #[test]
    fn stdout_limit_terminates_flooding_child() {
        let cancel = AtomicBool::new(false);
        let limits = ProcessLimits::new(256 * 1024, u64::MAX);
        let started = Instant::now();
        let result = run_process_with_limits(
            &mut child_command("spew"),
            None,
            Duration::from_secs(60),
            &cancel,
            &limits,
        );
        let error = result.expect_err("stdout flood must fail the run");
        let BackendError::Process(message) = error else {
            panic!("expected process error, got {error:?}");
        };
        assert!(
            message.contains("stdout exceeded the 262144 byte capture limit"),
            "unexpected message `{message}`"
        );
        assert!(
            started.elapsed() < Duration::from_secs(15),
            "flooding child was not terminated promptly"
        );
    }

    #[test]
    fn stderr_limit_terminates_flooding_child() {
        let cancel = AtomicBool::new(false);
        let limits = ProcessLimits::new(u64::MAX, 256 * 1024);
        let error = run_process_with_limits(
            &mut child_command("spew"),
            None,
            Duration::from_secs(60),
            &cancel,
            &limits,
        )
        .expect_err("stderr flood must fail the run");
        let BackendError::Process(message) = error else {
            panic!("expected process error, got {error:?}");
        };
        assert!(
            message.contains("stderr exceeded the 262144 byte capture limit"),
            "unexpected message `{message}`"
        );
    }

    #[test]
    fn output_within_limits_is_captured_verbatim() {
        let cancel = AtomicBool::new(false);
        // echo-both output is far below even a small explicit limit, proving
        // the guardrail does not alter legitimate capture semantics.
        let limits = ProcessLimits::new(4096, 4096);
        let completed = run_process_with_limits(
            &mut child_command("echo-both"),
            None,
            Duration::from_secs(20),
            &cancel,
            &limits,
        )
        .expect("small output within limits should succeed");
        assert_eq!(
            extract_framed(completed.stdout()).as_deref(),
            Some(b"out-payload".as_slice())
        );
    }

    #[test]
    fn capture_directories_do_not_leak() {
        // The child process runs a subprocess of its own with its temporary
        // root redirected to a private directory. Once the child has exited,
        // every capture directory it created must be gone; a survivor can only
        // be a leak, immune to parallelism with other tests because no other
        // test uses this temporary root.
        let private_root = tempfile::tempdir().expect("private temp root");
        let mut command = child_command("self-run-echo");
        command
            .env("TMPDIR", private_root.path())
            .env("TMP", private_root.path())
            .env("TEMP", private_root.path());
        let cancel = AtomicBool::new(false);
        let completed =
            run_process_with_input(&mut command, None, Duration::from_secs(30), &cancel)
                .expect("self-running child should succeed");
        assert_eq!(
            extract_framed(completed.stdout()).as_deref(),
            Some(b"self-run-ok".as_slice()),
            "inner runner failed; stderr diagnostics: {}",
            completed.stderr()
        );
        let leftovers: Vec<_> = fs::read_dir(private_root.path())
            .expect("read private root")
            .filter_map(|entry| entry.ok())
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with("interactive-qc-capture-")
            })
            .collect();
        assert!(
            leftovers.is_empty(),
            "leaked capture directories: {leftovers:?}"
        );
    }

    #[test]
    fn spawn_failure_is_a_process_error_not_a_hang() {
        let mut command = Command::new(
            std::env::temp_dir().join("interactive-qc-definitely-missing-executable-9f2b1c"),
        );
        let cancel = AtomicBool::new(false);
        let started = Instant::now();
        let error = run_process_with_input(&mut command, None, Duration::from_secs(20), &cancel)
            .expect_err("missing executable must fail");
        assert!(
            matches!(error, BackendError::Process(_)),
            "expected process error, got {error:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn bounded_read_rejects_oversized_capture_file() {
        // Direct deterministic coverage of the post-exit enforcement path:
        // a burst write can outrun the polling monitor, and the bounded read
        // is the final guardrail.
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("capture.bin");
        fs::write(&path, vec![b'x'; 4097]).expect("write capture");
        let error = read_capture_bounded(&path, 4096, "stdout")
            .expect_err("capture above the limit must fail");
        assert!(matches!(error, BackendError::Process(_)));
        fs::write(&path, vec![b'x'; 4096]).expect("rewrite capture");
        let capture =
            read_capture_bounded(&path, 4096, "stdout").expect("capture at the limit must succeed");
        assert_eq!(capture.len(), 4096);
    }

    #[test]
    fn seconds_formatting_is_exact() {
        assert_eq!(format_seconds_exact(Duration::from_secs(120)), "120");
        assert_eq!(format_seconds_exact(Duration::from_millis(1500)), "1.5");
        assert_eq!(format_seconds_exact(Duration::from_millis(250)), "0.25");
        assert_eq!(format_seconds_exact(Duration::from_millis(1)), "0.001");
        assert_eq!(format_seconds_exact(Duration::from_micros(500)), "0.0005");
        assert_eq!(format_seconds_exact(Duration::from_nanos(1)), "0.000000001");
        assert_eq!(format_seconds_exact(Duration::ZERO), "0");
        assert_eq!(format_seconds_exact(Duration::new(30, 500_000_000)), "30.5");
    }

    #[test]
    fn default_limits_are_generous_but_bounded() {
        let limits = ProcessLimits::default();
        assert_eq!(limits.max_stdout_bytes(), DEFAULT_MAX_CAPTURE_BYTES);
        assert_eq!(limits.max_stderr_bytes(), DEFAULT_MAX_CAPTURE_BYTES);
        assert!(limits.max_stdout_bytes() >= 16 * 1024 * 1024);
    }
}
