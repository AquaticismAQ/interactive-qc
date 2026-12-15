//! Presentation helpers for backend failure feedback.
//!
//! Backend adapters append bounded process/worker output tails to some failure
//! messages as technical diagnostics. Those tails are valuable for detailed
//! inspection but are not suitable as the primary bottom-bar failure summary:
//! native backend output can include implementation backtraces or verbose log
//! fragments. This module separates the adapter-generated diagnostic suffix
//! from the leading failure explanation without interpreting scientific
//! content or hiding the suffix altogether.

use crate::i18n::tr;

/// User-presentable parts of one backend failure message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendFailureMessageParts {
    primary: String,
    technical_details: Option<String>,
}

impl BackendFailureMessageParts {
    /// Leading concise failure explanation suitable for primary UI.
    pub fn primary(&self) -> &str {
        &self.primary
    }

    /// Adapter-generated technical diagnostic suffix, preserved verbatim after
    /// the leading semicolon is removed. UI may place this behind an explicit
    /// details/expansion affordance; it must not silently discard it.
    pub fn technical_details(&self) -> Option<&str> {
        self.technical_details.as_deref()
    }
}

// Exact diagnostic labels emitted by this repository's backend adapters. The
// leading semicolon is part of the suffix boundary. These are implementation
// diagnostics, not scientific result text, and this list must not be used to
// infer backend support or failure classification.
const DIAGNOSTIC_SUFFIX_MARKERS: &[&str] = &[
    "; worker captured stderr tail:",
    "; process stderr tail:",
    "; process stdout tail:",
    "; stdout tail:",
    "; stderr tail:",
];

/// Splits a backend failure message into primary text and technical details.
///
/// The first adapter-generated output-tail marker is the suffix boundary. If
/// no marker is present the entire message remains primary and there are no
/// separate details. This function does not truncate, sanitize, classify, or
/// reinterpret the diagnostic suffix; adapters already bound and sanitize the
/// captured output before constructing their messages.
pub fn split_backend_failure_message(message: &str) -> BackendFailureMessageParts {
    let boundary = DIAGNOSTIC_SUFFIX_MARKERS
        .iter()
        .filter_map(|marker| message.find(marker))
        .min();

    if let Some(boundary) = boundary {
        let primary = message[..boundary].trim_end().to_owned();
        let details = message[boundary..]
            .trim_start_matches(';')
            .trim_start()
            .to_owned();
        BackendFailureMessageParts {
            primary: if primary.is_empty() {
                tr("backend-feedback-empty-failure-primary")
            } else {
                primary
            },
            technical_details: (!details.is_empty()).then_some(details),
        }
    } else {
        BackendFailureMessageParts {
            primary: message.to_owned(),
            technical_details: None,
        }
    }
}

/// Returns a concise user-actionable headline for primary held-failure UI.
///
/// This headline intentionally does not promise that retrying will succeed.
/// Releasing a held step retries the same ordered step from the same retained
/// pre-step state, so a deterministic failure normally fails again; editing
/// the authoritative scene is often the meaningful recovery action. No atom is
/// moved automatically and no fallback backend is implied.
pub fn held_failure_recovery_guidance() -> String {
    tr("backend-feedback-held-failure-recovery-guidance")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xtb_process_output_suffix_is_removed_from_primary_but_preserved_as_details() {
        let message = "native xtb exited with exit code 1 before producing a validated result; stdout tail: normal log; stderr tail: Fortran backtrace line";

        let parts = split_backend_failure_message(message);

        assert_eq!(
            parts.primary(),
            "native xtb exited with exit code 1 before producing a validated result"
        );
        assert_eq!(
            parts.technical_details(),
            Some("stdout tail: normal log; stderr tail: Fortran backtrace line")
        );
    }

    #[test]
    fn pyscf_worker_and_process_output_suffixes_split_at_the_first_marker() {
        let message = "PySCF worker internal error: failure; worker captured stderr tail: worker detail; process stderr tail: process detail";

        let parts = split_backend_failure_message(message);

        assert_eq!(parts.primary(), "PySCF worker internal error: failure");
        assert_eq!(
            parts.technical_details(),
            Some("worker captured stderr tail: worker detail; process stderr tail: process detail")
        );
    }

    #[test]
    fn messages_without_adapter_output_tails_are_unchanged() {
        let message = "backend calculation did not converge: SCF iterations exhausted";

        let parts = split_backend_failure_message(message);

        assert_eq!(parts.primary(), message);
        assert_eq!(parts.technical_details(), None);
    }

    #[test]
    fn recovery_guidance_does_not_promise_retry_success_or_silent_recovery() {
        let guidance = held_failure_recovery_guidance();

        assert_eq!(
            guidance,
            "Playback is paused and the ordered step is held. Edit the scene to change the failing input, or release the held step to retry it unchanged; deterministic backend failures will normally fail again. No step was skipped and no fallback result was used."
        );
        assert!(!guidance.contains("automatically recovered"));
    }

    #[test]
    fn empty_primary_fallback_preserves_exact_default_english_wording() {
        let parts = split_backend_failure_message("; stderr tail: detail");

        assert_eq!(
            parts.primary(),
            "Backend calculation failed; no concise adapter summary was provided"
        );
        assert_eq!(parts.technical_details(), Some("stderr tail: detail"));
    }
}
