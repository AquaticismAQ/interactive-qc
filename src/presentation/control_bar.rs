//! Simulation control-bar adapter for the backend-independent controller.
//!
//! This module deliberately treats [`SimulationController`] as the only source
//! of playback, timestep, requested-speed, backlog, simulation-time and
//! calculation-lifecycle truth. The UI keeps editable text copies solely as
//! input bookkeeping and emits explicit actions; it does not mutate chemistry,
//! derive forces, silently skip work, or pretend that scheduling a step is a
//! quantum calculation.
//!
//! Requested speed and fixed integration timestep are always displayed as
//! separate quantities:
//!
//! * timestep is the fixed size of one integration step in femtoseconds;
//! * requested speed is simulated time per wall-clock time;
//! * achieved speed is a measured result and is not the requested value;
//! * pending/held work is ordered calculation work, never discarded work.

use crate::i18n::{tr, tr_args};
use bevy_egui::egui::{self, Color32};

use crate::simulation::{
    CalculationFailureKind, CalculationStatus, CalculationToken, PlaybackState,
    SimulationController, SpeedRatio, StepOrigin, Timestep,
};

/// Availability of real force evaluation, supplied by integration code rather
/// than inferred by this presentation module.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ForceCalculationAvailability {
    /// No validated quantum backend/adapter is configured.
    NoValidatedBackend,
    /// Force calculation is currently unavailable for an explicit
    /// integration-owned reason other than the complete absence of a configured
    /// backend, for example a still-running startup probe or an exact probe
    /// failure. The explanation is user-visible integration provenance, not a
    /// claim manufactured by the control bar.
    Unavailable { explanation: String },
    /// Integration has explicitly established force availability for the
    /// current scene. The description is user-visible provenance, not a claim
    /// manufactured by the control bar.
    Available { description: String },
}

impl ForceCalculationAvailability {
    fn explanation(&self) -> String {
        match self {
            Self::NoValidatedBackend => tr(
                "presentation-no-validated-quantum-chemistry-backend-is-configured-so-force-calculation",
            ),
            Self::Unavailable { explanation }
            | Self::Available {
                description: explanation,
            } => explanation.clone(),
        }
    }

    /// Whether force calculation has explicitly been established.
    pub const fn is_available(&self) -> bool {
        matches!(self, Self::Available { .. })
    }
}

/// Presentation-only display preference toggles exposed in the control bar.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum DisplayToggle {
    /// Draw derived bonds as geometry. This does not make them authoritative.
    ShowDerivedBonds,
    /// Draw velocity vectors.
    ShowVelocityVectors,
    /// Draw isotope labels.
    ShowIsotopeLabels,
    /// Use element visualization colors. Text labels must remain available so
    /// meaning is not carried by color alone.
    UseElementColors,
}

impl DisplayToggle {
    /// Stable user-facing label.
    pub fn label(self) -> String {
        match self {
            Self::ShowDerivedBonds => tr("presentation-show-derived-bonds"),
            Self::ShowVelocityVectors => tr("presentation-show-velocity-vectors"),
            Self::ShowIsotopeLabels => tr("presentation-show-isotope-labels"),
            Self::UseElementColors => tr("presentation-use-element-colors"),
        }
    }

    /// Explanation that keeps presentation separate from chemistry.
    pub fn explanation(self) -> String {
        match self {
            Self::ShowDerivedBonds => {
                tr("presentation-controls-only-whether-the-approximate-derived-bond-cache-is-drawn")
            }
            Self::ShowVelocityVectors => {
                tr("presentation-controls-only-vector-rendering-never-velocities")
            }
            Self::ShowIsotopeLabels => {
                tr("presentation-controls-only-text-labels-never-nuclear-identity")
            }
            Self::UseElementColors => tr(
                "presentation-controls-visualization-color-use-textual-symbols-and-status-cues-remain",
            ),
        }
    }
}

/// Current values of presentation-only display toggles.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DisplayToggleState {
    /// Draw derived bonds.
    pub show_derived_bonds: bool,
    /// Draw velocity vectors.
    pub show_velocity_vectors: bool,
    /// Draw isotope labels.
    pub show_isotope_labels: bool,
    /// Use element visualization colors.
    pub use_element_colors: bool,
}

impl DisplayToggleState {
    /// Conservative all-enabled display defaults used by integration code if
    /// it has no persisted preferences yet.
    pub const fn educational_default() -> Self {
        Self {
            show_derived_bonds: true,
            show_velocity_vectors: true,
            show_isotope_labels: true,
            use_element_colors: true,
        }
    }

    fn get(self, toggle: DisplayToggle) -> bool {
        match toggle {
            DisplayToggle::ShowDerivedBonds => self.show_derived_bonds,
            DisplayToggle::ShowVelocityVectors => self.show_velocity_vectors,
            DisplayToggle::ShowIsotopeLabels => self.show_isotope_labels,
            DisplayToggle::UseElementColors => self.use_element_colors,
        }
    }

    fn set(&mut self, toggle: DisplayToggle, enabled: bool) {
        match toggle {
            DisplayToggle::ShowDerivedBonds => self.show_derived_bonds = enabled,
            DisplayToggle::ShowVelocityVectors => self.show_velocity_vectors = enabled,
            DisplayToggle::ShowIsotopeLabels => self.show_isotope_labels = enabled,
            DisplayToggle::UseElementColors => self.use_element_colors = enabled,
        }
    }
}

impl Default for DisplayToggleState {
    fn default() -> Self {
        Self::educational_default()
    }
}

/// Actions integration code must apply to application-owned controller or
/// preference state. The control bar never mutates those resources directly.
#[derive(Clone, Debug, PartialEq)]
pub enum ControlBarAction {
    /// Pause continuous playback.
    Pause,
    /// Resume continuous playback. The controller may reject this while a step
    /// is held; integration should surface that rejection rather than hiding it.
    Resume,
    /// Request exactly one ordered integration step.
    RequestSingleStep,
    /// Apply a validated positive finite timestep to future work.
    CommitTimestep(Timestep),
    /// Apply a validated positive finite requested speed ratio.
    CommitRequestedSpeed(SpeedRatio),
    /// Release a held failed step for a fresh calculation attempt. This does
    /// not skip the step or resume playback implicitly.
    RetryHeldStep,
    /// Cancel a currently pending calculation attempt by exact token.
    CancelPendingCalculation(CalculationToken),
    /// Reset the cumulative achieved-speed measurement.
    ResetAchievedSpeedMeasurement,
    /// Update one presentation-only display preference.
    SetDisplayToggle {
        /// Toggle being changed.
        toggle: DisplayToggle,
        /// New presentation value.
        enabled: bool,
    },
}

/// Plain description of one calculation lifecycle state.
#[derive(Clone, Debug, PartialEq)]
pub struct CalculationStatusSummary {
    /// Stable category label.
    pub category: String,
    /// User-visible detail including step/token/failure information where known.
    pub detail: String,
    /// Whether this is a held failure.
    pub held_failure: bool,
    /// Whether this is a pending calculation that can be canceled by token.
    pub pending_token: Option<CalculationToken>,
}

/// UI-independent model extracted from a controller plus explicit force-
/// calculation availability.
#[derive(Clone, Debug, PartialEq)]
pub struct ControlBarModel {
    /// Playback state owned by the controller.
    pub playback: PlaybackState,
    /// Future timestep in femtoseconds.
    pub timestep_fs: f64,
    /// Requested dimensionless speed ratio.
    pub requested_speed_ratio: f64,
    /// Committed simulation time in femtoseconds.
    pub simulation_time_fs: f64,
    /// Fractional accumulator remainder in femtoseconds.
    pub accumulator_remainder_fs: f64,
    /// Uncommitted ordered steps.
    pub uncommitted_step_count: usize,
    /// Maximum uncommitted step-equivalents.
    pub backlog_capacity: usize,
    /// Whether the oldest work item can start a calculation now.
    pub calculation_needed: bool,
    /// Lifecycle detail.
    pub calculation_status: CalculationStatusSummary,
    /// Achieved simulated time per wall-clock time, if measured.
    pub achieved_speed_ratio: Option<f64>,
    /// Explicit backend/force availability.
    pub force_availability: ForceCalculationAvailability,
    /// Whether the single-step button is enabled.
    pub single_step_enabled: bool,
    /// Explanation rendered for the single-step control, especially when disabled.
    pub single_step_explanation: String,
    /// Whether resume can be requested from a lifecycle perspective.
    pub resume_enabled: bool,
    /// Explanation rendered for the resume control.
    pub resume_explanation: String,
    /// First few queued step descriptions in exact order.
    pub oldest_work: Vec<String>,
}

/// User-visible playback text.
pub fn playback_state_text(state: PlaybackState) -> String {
    match state {
        PlaybackState::Running => tr("presentation-running"),
        PlaybackState::Paused => tr("presentation-paused"),
        PlaybackState::SingleStep => tr("presentation-single-step-in-progress"),
    }
}

/// User-visible failure category text.
pub fn failure_kind_text(kind: CalculationFailureKind) -> String {
    match kind {
        CalculationFailureKind::NonFiniteForce => tr("presentation-non-finite-force"),
        CalculationFailureKind::ForceShapeMismatch => tr("presentation-force-shape-mismatch"),
        CalculationFailureKind::ConvergenceFailed => tr("presentation-convergence-failure"),
        CalculationFailureKind::BackendFailed => tr("presentation-backend-failure"),
        CalculationFailureKind::BackendUnavailable => tr("presentation-backend-unavailable"),
        CalculationFailureKind::IntegrationUnstable => tr("presentation-integration-instability"),
        CalculationFailureKind::Other => tr("presentation-other-calculation-failure"),
    }
}

fn step_origin_text(origin: StepOrigin) -> String {
    match origin {
        StepOrigin::Continuous => tr("presentation-continuous"),
        StepOrigin::SingleStep => tr("presentation-single-step"),
    }
}

fn summarize_calculation_status(status: &CalculationStatus) -> CalculationStatusSummary {
    match status {
        CalculationStatus::Idle => CalculationStatusSummary {
            category: tr("presentation-idle"),
            detail: tr("presentation-no-calculation-attempt-is-active-for-the-oldest-step"),
            held_failure: false,
            pending_token: None,
        },
        CalculationStatus::Pending { token, step } => CalculationStatusSummary {
            category: tr("presentation-pending"),
            detail: tr_args(
                "control-bar-status-pending-detail",
                &crate::i18n_args!(
                    "step" => step.sequence().to_string(),
                    "nonce" => token.nonce().to_string(),
                    "generation" => token.authoritative_generation().to_string(),
                ),
            ),
            held_failure: false,
            pending_token: Some(*token),
        },
        CalculationStatus::ReadyToIntegrate {
            token,
            step,
            force_count,
        } => CalculationStatusSummary {
            category: tr("presentation-ready-to-integrate"),
            detail: tr_args(
                "control-bar-status-ready-detail",
                &crate::i18n_args!(
                    "step" => step.sequence().to_string(),
                    "force-count" => force_count.to_string(),
                    "nonce" => token.nonce().to_string(),
                ),
            ),
            held_failure: false,
            pending_token: None,
        },
        CalculationStatus::Held {
            token,
            step,
            failure,
        } => CalculationStatusSummary {
            category: tr("presentation-held-failure"),
            detail: tr_args(
                "control-bar-status-held-detail",
                &crate::i18n_args!(
                    "step" => step.sequence().to_string(),
                    "failure-kind" => failure_kind_text(failure.kind()),
                    "failure-message" => failure.message().to_string(),
                    "nonce" => token.nonce().to_string(),
                ),
            ),
            held_failure: true,
            pending_token: None,
        },
    }
}

fn single_step_availability(
    playback: PlaybackState,
    status: &CalculationStatusSummary,
    force_availability: &ForceCalculationAvailability,
) -> (bool, String) {
    if status.held_failure {
        return (
            false,
            tr("presentation-a-failed-step-is-held-retry-it-explicitly-before-requesting"),
        );
    }
    match playback {
        PlaybackState::Running => (
            false,
            tr("presentation-single-step-is-available-only-while-paused-continuous-playback-is"),
        ),
        PlaybackState::SingleStep => (
            false,
            tr("presentation-a-single-step-request-is-already-in-progress"),
        ),
        PlaybackState::Paused if !force_availability.is_available() => {
            (false, force_availability.explanation())
        }
        PlaybackState::Paused => (
            true,
            tr("presentation-exactly-one-ordered-integration-step-will-be-requested-older-queued"),
        ),
    }
}

/// Extract a UI-independent control-bar model from the authoritative controller.
///
/// `force_availability` must come from integration/backend ownership. It must
/// not be guessed from element support, reference data, scene contents or the
/// fact that scheduling work is mechanically possible.
pub fn build_control_bar_model(
    controller: &SimulationController,
    force_availability: ForceCalculationAvailability,
) -> ControlBarModel {
    let status = summarize_calculation_status(&controller.calculation_status());
    let (single_step_enabled, single_step_explanation) =
        single_step_availability(controller.playback_state(), &status, &force_availability);
    let resume_enabled = !status.held_failure;
    let resume_explanation = if resume_enabled {
        tr("presentation-resume-continuous-fixed-step-scheduling-existing-work-is-preserved")
    } else {
        tr("presentation-a-failed-step-is-held-retry-it-explicitly-before-continuous").to_owned()
    };
    let oldest_work = controller
        .queued_steps()
        .take(4)
        .map(|step| {
            tr_args(
                "control-bar-oldest-work-step",
                &crate::i18n_args!(
                    "step" => step.sequence().to_string(),
                    "origin" => step_origin_text(step.origin()),
                    "timestep" => format!("{:.6}", step.timestep().as_femtoseconds()),
                ),
            )
        })
        .collect();

    ControlBarModel {
        playback: controller.playback_state(),
        timestep_fs: controller.timestep().as_femtoseconds(),
        requested_speed_ratio: controller.requested_speed().as_f64(),
        simulation_time_fs: controller.simulation_time().as_f64(),
        accumulator_remainder_fs: controller.accumulator_remainder().as_f64(),
        uncommitted_step_count: controller.uncommitted_step_count(),
        backlog_capacity: controller.backlog_policy().max_uncommitted_steps(),
        calculation_needed: controller.calculation_needed(),
        calculation_status: status,
        achieved_speed_ratio: controller.achieved_speed().simulated_time_per_wall_time(),
        force_availability,
        single_step_enabled,
        single_step_explanation,
        resume_enabled,
        resume_explanation,
        oldest_work,
    }
}

/// Local editable text state for scalar controls.
///
/// Raw invalid text is retained for correction. The controller is not updated
/// until the text parses and validates as a positive finite quantity.
#[derive(Clone, Debug, PartialEq)]
pub struct ControlBarState {
    /// Timestep text in femtoseconds.
    pub timestep_text: String,
    /// Whether timestep text has uncommitted local edits.
    pub timestep_dirty: bool,
    /// Requested-speed text as a dimensionless ratio.
    pub requested_speed_text: String,
    /// Whether requested-speed text has uncommitted local edits.
    pub requested_speed_dirty: bool,
    /// Latest local validation message for timestep text.
    pub timestep_error: Option<String>,
    /// Latest local validation message for requested-speed text.
    pub requested_speed_error: Option<String>,
    /// Whether the detailed calculation/backlog disclosure is open.
    pub calculation_details_open: bool,
}

impl Default for ControlBarState {
    fn default() -> Self {
        Self {
            timestep_text: "0.5".to_owned(),
            timestep_dirty: false,
            requested_speed_text: "1".to_owned(),
            requested_speed_dirty: false,
            timestep_error: None,
            requested_speed_error: None,
            calculation_details_open: true,
        }
    }
}

impl ControlBarState {
    /// Replaces unedited text with current controller values. Dirty user input
    /// is intentionally preserved rather than overwritten under the cursor.
    pub fn synchronize_unedited_fields(&mut self, model: &ControlBarModel) {
        if !self.timestep_dirty {
            self.timestep_text = format_scalar(model.timestep_fs);
            self.timestep_error = None;
        }
        if !self.requested_speed_dirty {
            self.requested_speed_text = format_scalar(model.requested_speed_ratio);
            self.requested_speed_error = None;
        }
    }

    /// Discards local scalar edits and synchronizes both fields.
    pub fn discard_scalar_edits(&mut self, model: &ControlBarModel) {
        self.timestep_dirty = false;
        self.requested_speed_dirty = false;
        self.synchronize_unedited_fields(model);
    }
}

fn format_scalar(value: f64) -> String {
    let mut text = format!("{value:.12}");
    while text.contains('.') && text.ends_with('0') {
        text.pop();
    }
    if text.ends_with('.') {
        text.pop();
    }
    text
}

/// Parse and validate positive finite timestep text in femtoseconds.
pub fn parse_timestep_text(text: &str) -> Result<Timestep, String> {
    let value = text
        .trim()
        .parse::<f64>()
        .map_err(|_| tr("presentation-timestep-must-be-a-number-of-femtoseconds"))?;
    Timestep::new(value).map_err(|error| error.to_string())
}

/// Parse and validate positive finite requested-speed text.
pub fn parse_speed_text(text: &str) -> Result<SpeedRatio, String> {
    let value = text
        .trim()
        .parse::<f64>()
        .map_err(|_| tr("presentation-requested-speed-must-be-a-dimensionless-number"))?;
    SpeedRatio::new(value).map_err(|error| error.to_string())
}

fn scalar_edit(
    ui: &mut egui::Ui,
    id_salt: &'static str,
    label_text: impl Into<egui::WidgetText>,
    text: &mut String,
    dirty: &mut bool,
    error: &mut Option<String>,
) -> (egui::Response, bool) {
    let label = ui.label(label_text);
    let response = ui
        .add(
            egui::TextEdit::singleline(text)
                .id_salt(id_salt)
                .desired_width(76.0),
        )
        .labelled_by(label.id);
    if response.changed() {
        *dirty = true;
        *error = None;
    }
    let commit_key = response.lost_focus()
        || (response.has_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter)));
    (response, commit_key)
}

fn show_display_toggle(
    ui: &mut egui::Ui,
    display: &mut DisplayToggleState,
    toggle: DisplayToggle,
    actions: &mut Vec<ControlBarAction>,
) {
    let mut enabled = display.get(toggle);
    let response = ui.checkbox(&mut enabled, toggle.label());
    if response.changed() {
        display.set(toggle, enabled);
        actions.push(ControlBarAction::SetDisplayToggle { toggle, enabled });
    }
    response.on_hover_text(toggle.explanation());
}

/// Render the control bar contents.
///
/// `display` is presentation preference state owned by the caller. Checkbox
/// changes are mirrored into [`ControlBarAction::SetDisplayToggle`] so the
/// caller can persist them or route them through its own preference reducer.
pub fn show_control_bar(
    ui: &mut egui::Ui,
    model: &ControlBarModel,
    state: &mut ControlBarState,
    display: &mut DisplayToggleState,
) -> Vec<ControlBarAction> {
    let mut actions = Vec::new();
    state.synchronize_unedited_fields(model);

    ui.horizontal_wrapped(|ui| {
        ui.label(tr_args(
            "control-bar-playback-line",
            &crate::i18n_args!("state" => playback_state_text(model.playback)),
        ));
        ui.separator();

        match model.playback {
            PlaybackState::Running => {
                if ui.button(tr("presentation-pause")).clicked() {
                    actions.push(ControlBarAction::Pause);
                }
            }
            PlaybackState::Paused | PlaybackState::SingleStep => {
                let resume = ui.add_enabled(
                    model.resume_enabled,
                    egui::Button::new(tr("presentation-resume")),
                );
                if model.resume_enabled {
                    resume.clone().on_hover_text(&model.resume_explanation);
                } else {
                    resume
                        .clone()
                        .on_disabled_hover_text(&model.resume_explanation);
                }
                if resume.clicked() {
                    actions.push(ControlBarAction::Resume);
                }
            }
        }

        let step = ui.add_enabled(
            model.single_step_enabled,
            egui::Button::new(tr("presentation-single-step-2")),
        );
        if model.single_step_enabled {
            step.clone().on_hover_text(&model.single_step_explanation);
        } else {
            step.clone()
                .on_disabled_hover_text(&model.single_step_explanation);
        }
        if step.clicked() {
            actions.push(ControlBarAction::RequestSingleStep);
        }

        ui.separator();
        ui.label(tr_args(
            "control-bar-simulation-time-line",
            &crate::i18n_args!("time" => format!("{:.6}", model.simulation_time_fs)),
        ));

        ui.separator();
        let (_timestep_response, timestep_commit_key) = scalar_edit(
            ui,
            "control_bar_timestep_fs",
            tr("presentation-timestep-fs"),
            &mut state.timestep_text,
            &mut state.timestep_dirty,
            &mut state.timestep_error,
        );
        let parsed_timestep = parse_timestep_text(&state.timestep_text);
        let timestep_valid = parsed_timestep.is_ok();
        if ui
            .add_enabled(
                timestep_valid,
                egui::Button::new(tr("presentation-apply-timestep")),
            )
            .clicked()
            || timestep_commit_key
        {
            match parsed_timestep {
                Ok(timestep) => {
                    state.timestep_dirty = false;
                    state.timestep_error = None;
                    actions.push(ControlBarAction::CommitTimestep(timestep));
                }
                Err(error) => state.timestep_error = Some(error),
            }
        }

        ui.separator();
        let (_speed_response, speed_commit_key) = scalar_edit(
            ui,
            "control_bar_requested_speed",
            tr("presentation-requested-speed-x"),
            &mut state.requested_speed_text,
            &mut state.requested_speed_dirty,
            &mut state.requested_speed_error,
        );
        let parsed_speed = parse_speed_text(&state.requested_speed_text);
        let speed_valid = parsed_speed.is_ok();
        if ui
            .add_enabled(
                speed_valid,
                egui::Button::new(tr("presentation-apply-speed")),
            )
            .clicked()
            || speed_commit_key
        {
            match parsed_speed {
                Ok(speed) => {
                    state.requested_speed_dirty = false;
                    state.requested_speed_error = None;
                    actions.push(ControlBarAction::CommitRequestedSpeed(speed));
                }
                Err(error) => state.requested_speed_error = Some(error),
            }
        }

        ui.separator();
        let achieved = model
            .achieved_speed_ratio
            .map(|ratio| format!("{ratio:.6}×"))
            .unwrap_or_else(|| tr("presentation-not-yet-measured"));
        ui.label(tr_args(
            "control-bar-achieved-speed-line",
            &crate::i18n_args!("achieved" => achieved),
        ));
        if ui
            .small_button(tr("presentation-reset-measurement"))
            .clicked()
        {
            actions.push(ControlBarAction::ResetAchievedSpeedMeasurement);
        }
    });

    if let Some(error) = &state.timestep_error {
        ui.colored_label(
            Color32::LIGHT_RED,
            tr_args(
                "control-bar-timestep-input-invalid",
                &crate::i18n_args!("error" => error.clone()),
            ),
        );
    } else if state.timestep_dirty {
        ui.weak(tr(
            "presentation-timestep-edit-not-yet-applied-units-are-femtoseconds",
        ));
    }
    if let Some(error) = &state.requested_speed_error {
        ui.colored_label(
            Color32::LIGHT_RED,
            tr_args(
                "control-bar-requested-speed-input-invalid",
                &crate::i18n_args!("error" => error.clone()),
            ),
        );
    } else if state.requested_speed_dirty {
        ui.weak(tr(
            "presentation-requested-speed-edit-not-yet-applied-dimensionless-simulated-time-per",
        ));
    }

    ui.horizontal_wrapped(|ui| {
        ui.label(tr_args(
            "control-bar-backlog-line",
            &crate::i18n_args!(
                "count" => model.uncommitted_step_count.to_string(),
                "maximum" => model.backlog_capacity.to_string(),
            ),
        ));
        ui.separator();
        ui.label(tr_args(
            "control-bar-accumulator-remainder-line",
            &crate::i18n_args!("remainder" => format!("{:.6}", model.accumulator_remainder_fs)),
        ));
        ui.separator();
        ui.label(if model.calculation_needed {
            tr("presentation-oldest-step-needs-calculation")
        } else {
            tr("presentation-no-calculation-can-start-right-now")
        });
    });

    ui.horizontal_wrapped(|ui| {
        ui.label(tr("presentation-display-preferences-presentation-only"));
        show_display_toggle(ui, display, DisplayToggle::ShowDerivedBonds, &mut actions);
        show_display_toggle(
            ui,
            display,
            DisplayToggle::ShowVelocityVectors,
            &mut actions,
        );
        show_display_toggle(ui, display, DisplayToggle::ShowIsotopeLabels, &mut actions);
        show_display_toggle(ui, display, DisplayToggle::UseElementColors, &mut actions);
    });

    egui::CollapsingHeader::new(tr("presentation-calculation-lifecycle-and-backlog-details"))
        .id_salt("control_bar_calculation_details")
        .default_open(state.calculation_details_open)
        .show(ui, |ui| {
            ui.label(tr_args(
                "control-bar-force-availability-line",
                &crate::i18n_args!("explanation" => model.force_availability.explanation()),
            ));
            ui.label(tr_args(
                "control-bar-calculation-status-line",
                &crate::i18n_args!(
                    "category" => model.calculation_status.category.clone(),
                    "detail" => model.calculation_status.detail.clone(),
                ),
            ));

            if let Some(token) = model.calculation_status.pending_token {
                if ui
                    .button(tr_args(
                        "control-bar-cancel-pending-attempt",
                        &crate::i18n_args!("nonce" => token.nonce().to_string()),
                    ))
                    .clicked()
                {
                    actions.push(ControlBarAction::CancelPendingCalculation(token));
                }
                ui.small(tr("presentation-cancellation-keeps-the-ordered-step-stale-asynchronous-results-are-rejected"));
            }

            if model.calculation_status.held_failure {
                let retry = ui.button(tr("presentation-retry-held-step-without-skipping-it"));
                retry.clone().on_hover_text(
                    tr("presentation-releases-the-hold-so-a-fresh-calculation-can-be-attempted"),
                );
                if retry.clicked() {
                    actions.push(ControlBarAction::RetryHeldStep);
                }
            }

            if model.oldest_work.is_empty() {
                ui.label(tr("presentation-ordered-uncommitted-work-none"));
            } else {
                ui.label(tr("presentation-oldest-ordered-uncommitted-work"));
                for step in &model.oldest_work {
                    ui.label(format!("  {step}"));
                }
                if model.uncommitted_step_count > model.oldest_work.len() {
                    ui.small(tr_args(
                        "control-bar-additional-ordered-steps",
                        &crate::i18n_args!(
                            "count" => (model.uncommitted_step_count - model.oldest_work.len()).to_string(),
                        ),
                    ));
                }
            }
        });

    actions
}

#[cfg(test)]
mod tests {
    use super::*;

    fn backend_available() -> ForceCalculationAvailability {
        ForceCalculationAvailability::Available {
            description: "test adapter explicitly available".to_owned(),
        }
    }

    #[test]
    fn default_controller_model_keeps_speed_and_timestep_separate() {
        let controller = SimulationController::default();
        let model = build_control_bar_model(
            &controller,
            ForceCalculationAvailability::NoValidatedBackend,
        );
        assert_eq!(model.playback, PlaybackState::Running);
        assert_eq!(model.timestep_fs, 0.5);
        assert_eq!(model.requested_speed_ratio, 1.0);
        assert_eq!(model.simulation_time_fs, 0.0);
        assert_eq!(model.uncommitted_step_count, 0);
        assert!(!model.single_step_enabled);
        assert!(model.single_step_explanation.contains("running"));
    }

    #[test]
    fn paused_single_step_requires_explicit_force_availability() {
        let mut controller = SimulationController::default();
        controller.pause();

        let unavailable = build_control_bar_model(
            &controller,
            ForceCalculationAvailability::NoValidatedBackend,
        );
        assert!(!unavailable.single_step_enabled);
        assert!(
            unavailable
                .single_step_explanation
                .contains("No validated quantum-chemistry backend")
        );

        let available = build_control_bar_model(&controller, backend_available());
        assert!(available.single_step_enabled);
    }

    #[test]
    fn paused_single_step_carries_exact_integration_unavailability_reason() {
        let mut controller = SimulationController::default();
        controller.pause();

        let probing = build_control_bar_model(
            &controller,
            ForceCalculationAvailability::Unavailable {
                explanation: "the selected backend startup probe is still running; force calculation availability is not yet established".to_owned(),
            },
        );
        assert!(!probing.single_step_enabled);
        assert!(
            probing
                .single_step_explanation
                .contains("startup probe is still running")
        );
        assert!(!probing.force_availability.is_available());

        let failed = build_control_bar_model(
            &controller,
            ForceCalculationAvailability::Unavailable {
                explanation: "probe failed exactly: no usable installation".to_owned(),
            },
        );
        assert!(!failed.single_step_enabled);
        assert!(
            failed
                .single_step_explanation
                .contains("probe failed exactly: no usable installation")
        );

        let empty_scene_bookkeeping = build_control_bar_model(
            &controller,
            ForceCalculationAvailability::Available {
                description: "the scene is empty; ordered steps are exact zero-atom bookkeeping that requires no backend force evaluation".to_owned(),
            },
        );
        assert!(empty_scene_bookkeeping.single_step_enabled);
    }

    #[test]
    fn held_failure_disables_resume_and_single_step() {
        let mut controller = SimulationController::default();
        controller.pause();
        controller
            .request_single_step()
            .expect("single step enqueued");
        let token = controller
            .begin_next_calculation()
            .expect("single-step calculation can start");
        controller
            .fail_calculation(
                token,
                crate::simulation::CalculationFailure::new(
                    CalculationFailureKind::BackendUnavailable,
                    "test backend absence",
                ),
            )
            .expect("failure accepted");

        let model = build_control_bar_model(&controller, backend_available());
        assert!(model.calculation_status.held_failure);
        assert!(!model.resume_enabled);
        assert!(!model.single_step_enabled);
        assert!(
            model
                .calculation_status
                .detail
                .contains("backend unavailable")
        );
        assert!(
            model
                .calculation_status
                .detail
                .contains("test backend absence")
        );
    }

    #[test]
    fn scalar_parsing_validates_but_preserves_raw_text() {
        assert!(parse_timestep_text("0.5").is_ok());
        assert!(parse_speed_text("2.0").is_ok());
        assert!(parse_timestep_text("0").is_err());
        assert!(parse_speed_text("nan").is_err());

        let mut state = ControlBarState {
            timestep_text: "not a number".to_owned(),
            timestep_dirty: true,
            ..Default::default()
        };
        let controller = SimulationController::default();
        let model = build_control_bar_model(
            &controller,
            ForceCalculationAvailability::NoValidatedBackend,
        );
        state.synchronize_unedited_fields(&model);
        assert_eq!(state.timestep_text, "not a number");
        state.discard_scalar_edits(&model);
        assert_eq!(state.timestep_text, "0.5");
    }

    #[test]
    fn display_toggle_state_maps_named_toggles() {
        let mut display = DisplayToggleState::educational_default();
        display.set(DisplayToggle::ShowDerivedBonds, false);
        assert!(!display.get(DisplayToggle::ShowDerivedBonds));
        assert!(display.get(DisplayToggle::UseElementColors));
        assert!(
            DisplayToggle::ShowDerivedBonds
                .explanation()
                .contains("only")
        );
    }
}
