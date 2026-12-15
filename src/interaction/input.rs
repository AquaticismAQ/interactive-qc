//! Input gating and viewport pointer-gesture state machines.
//!
//! Positions and deltas in this module are **physical pixels**, with positive
//! Y downward.  High-DPI integration must therefore convert logical pointer
//! coordinates before calling this logic; the five-pixel context-menu threshold
//! is intentionally defined in physical pixels.
//!
//! The state machine does not talk to a windowing or rendering backend.  It
//! consumes already hit/gate-classified events and emits backend-independent
//! commands.  Right-button movement orbits immediately.  A right release asks
//! for a context menu only when the maximum displacement from the press point
//! never exceeded [`CONTEXT_MENU_MAX_DISPLACEMENT_PX`].  In particular, moving
//! beyond the threshold and later returning to the press point still counts as
//! a drag.  Middle-button movement pans and vertical wheel input zooms.
//!
//! [`RightClickActivationTracker`] is a separate non-camera classifier for
//! modal gestures that must wait for release before distinguishing click from
//! navigation intent. It reuses the same displacement/gate bookkeeping without
//! weakening the immediate-orbit behavior of [`ViewportInteraction`] itself.

use bevy::math::Vec2;

use super::camera::CameraRig;

/// Maximum displacement from a right-button press that may still be treated as
/// a click for context-menu purposes: exactly five physical pixels.
///
/// The operative word in the product decision is *exceeded*: displacement equal
/// to this value remains eligible, while any larger displacement is not.
pub const CONTEXT_MENU_MAX_DISPLACEMENT_PX: f32 = 5.0;

/// Number of physical wheel pixels treated as one normalized wheel step.
///
/// Mouse-wheel backends variously report lines, detents, or pixel-precise
/// trackpad scrolling.  Normalized interaction commands use vertical wheel
/// steps.  Pixel input is divided by this fixed conversion constant before the
/// camera zoom factor is applied.
pub const PIXELS_PER_WHEEL_STEP: f32 = 40.0;

/// Mouse buttons understood by the viewport state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewportButton {
    /// Primary/left button.  Selection logic consumes it elsewhere.
    Left,
    /// Secondary/right button.  Dragging orbits; a stationary release may open
    /// a context menu.
    Right,
    /// Middle button.  Dragging pans.
    Middle,
    /// Any other backend-specific button, represented by its raw code.
    Other(u16),
}

/// Explicit keyboard modifiers relevant to selection and viewport input.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PointerModifiers {
    /// Shift is held.
    pub shift: bool,
    /// Ctrl is held.  Platform integration must map Ctrl rather than silently
    /// substituting Command or another platform key without a product decision.
    pub ctrl: bool,
}

impl PointerModifiers {
    /// No relevant modifiers.
    pub const NONE: Self = Self {
        shift: false,
        ctrl: false,
    };

    /// Shift only.
    pub const SHIFT: Self = Self {
        shift: true,
        ctrl: false,
    };

    /// Ctrl only.
    pub const CTRL: Self = Self {
        shift: false,
        ctrl: true,
    };

    /// Shift and Ctrl together.
    pub const SHIFT_CTRL: Self = Self {
        shift: true,
        ctrl: true,
    };
}

/// Units used by a backend wheel event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScrollUnit {
    /// Delta is already measured in lines/detent-like wheel steps.
    Line,
    /// Delta is measured in physical pixels and normalized by
    /// [`PIXELS_PER_WHEEL_STEP`].
    Pixel,
}

/// Phases for which the input gate makes a decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InputPhase {
    /// A new press, wheel action, or placement activation is starting.
    BeginGesture,
    /// An existing pointer-captured drag is continuing.
    ContinueGesture,
    /// A click/drop activation is being completed.
    Activate,
}

/// Reason viewport input is suppressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InputSuppression {
    /// UI has captured the pointer and takes precedence over the viewport.
    UiCaptured,
    /// The pointer is outside the viewport for an operation that must start or
    /// complete inside it.
    OutsideViewport,
}

/// Input-gate decision for a pointer event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InputGateDecision {
    /// The viewport may consume the input.
    AllowViewport,
    /// The viewport must not consume the input.
    Suppress(InputSuppression),
}

impl InputGateDecision {
    /// Whether this decision permits viewport interaction.
    pub const fn allows_viewport(self) -> bool {
        matches!(self, Self::AllowViewport)
    }

    /// Returns the suppression reason, if any.
    pub const fn suppression(self) -> Option<InputSuppression> {
        match self {
            Self::AllowViewport => None,
            Self::Suppress(reason) => Some(reason),
        }
    }
}

/// Backend-independent representation of input capture immediately before an
/// event is dispatched to viewport logic.
///
/// UI capture is evaluated first for every phase.  Beginning or completing an
/// activation also requires the pointer to be inside the viewport.  Continuing
/// an established drag is allowed outside the viewport because drag capture
/// should not be lost merely because the pointer crosses the viewport edge;
/// UI capture still suppresses it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InputGate {
    /// True when egui or another UI layer wants/captured the pointer.
    pub ui_captured: bool,
    /// True when the pointer position is inside the viewport rectangle.
    pub pointer_in_viewport: bool,
}

impl InputGate {
    /// A gate representing uncaptured input inside the viewport.
    pub const INSIDE_VIEWPORT: Self = Self {
        ui_captured: false,
        pointer_in_viewport: true,
    };

    /// Computes the input-gate decision for a gesture phase.
    pub const fn decide(&self, phase: InputPhase) -> InputGateDecision {
        if self.ui_captured {
            return InputGateDecision::Suppress(InputSuppression::UiCaptured);
        }

        match phase {
            InputPhase::BeginGesture | InputPhase::Activate => {
                if self.pointer_in_viewport {
                    InputGateDecision::AllowViewport
                } else {
                    InputGateDecision::Suppress(InputSuppression::OutsideViewport)
                }
            }
            InputPhase::ContinueGesture => InputGateDecision::AllowViewport,
        }
    }
}

/// Backend-independent viewport input event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ViewportInputEvent {
    /// Pointer moved to an absolute physical-pixel viewport position.
    PointerMoved {
        /// Absolute pointer position in physical pixels.
        position: Vec2,
    },
    /// Pointer button was pressed.
    ButtonPressed {
        /// Pressed button.
        button: ViewportButton,
        /// Absolute pointer position in physical pixels.
        position: Vec2,
    },
    /// Pointer button was released.
    ButtonReleased {
        /// Released button.
        button: ViewportButton,
        /// Absolute pointer position in physical pixels.
        position: Vec2,
    },
    /// Mouse wheel or precise scrolling input.
    MouseWheel {
        /// Two-dimensional wheel delta.  Positive vertical Y means zoom-in.
        delta: Vec2,
        /// Units used by `delta`.
        unit: ScrollUnit,
        /// Absolute pointer position in physical pixels.
        position: Vec2,
    },
}

/// Command emitted by viewport input logic.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InteractionCommand {
    /// Orbit by this physical-pixel pointer delta.
    Orbit {
        /// Pointer movement since the preceding sample.
        delta_pixels: Vec2,
    },
    /// Pan by this physical-pixel pointer delta.
    Pan {
        /// Pointer movement since the preceding sample.
        delta_pixels: Vec2,
    },
    /// Zoom by normalized vertical wheel steps.  Positive zooms in.
    Zoom {
        /// Normalized vertical wheel steps.
        wheel_steps: f32,
    },
    /// Request an object context menu at this physical-pixel position.
    ///
    /// Hit resolution and menu construction remain integration
    /// responsibilities.
    RequestContextMenu {
        /// Pointer position where the menu should open.
        position: Vec2,
    },
}

/// Applies one camera command to a rig.
///
/// Returns true for camera-navigation commands with non-zero effect and false
/// for context-menu commands or no-op deltas.  The return value is useful when
/// placement logic must be notified that camera navigation occurred.
pub fn apply_camera_command(rig: &mut CameraRig, command: InteractionCommand) -> bool {
    match command {
        InteractionCommand::Orbit { delta_pixels } => {
            rig.orbit(delta_pixels);
            delta_pixels.length_squared() > 0.0
        }
        InteractionCommand::Pan { delta_pixels } => {
            rig.pan(delta_pixels);
            delta_pixels.length_squared() > 0.0
        }
        InteractionCommand::Zoom { wheel_steps } => {
            rig.zoom_lines(wheel_steps);
            wheel_steps != 0.0
        }
        InteractionCommand::RequestContextMenu { .. } => false,
    }
}

/// Applies all camera-navigation commands in order, ignoring menu requests.
pub fn apply_camera_commands(rig: &mut CameraRig, commands: &[InteractionCommand]) -> bool {
    let mut changed = false;
    for &command in commands {
        // Every command must be applied in order; a short-circuiting `any`
        // would silently skip pan/zoom after the first successful orbit.
        changed |= apply_camera_command(rig, command);
    }
    changed
}

/// Result of completing a right-button click-activation candidate.
///
/// The tracker deliberately does not emit camera commands. It classifies a
/// right-button gesture using the same press-point and five-physical-pixel
/// maximum-displacement rule as context-menu clicks so modal integrations can
/// distinguish a click from navigation intent before deciding what to do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RightClickRelease {
    /// Stationary-enough release with no UI/outside-viewport suppression.
    Click { position: Vec2 },
    /// The press-to-release path exceeded the context-menu displacement budget.
    Drag { position: Vec2 },
    /// The gesture remained within the displacement budget but was suppressed
    /// by UI/outside-viewport input rules or non-finite input.
    Rejected { position: Vec2 },
}

/// Independent classifier for a right-button click-activation gesture.
///
/// [`ViewportInteraction`] intentionally keeps its historical behavior in
/// which right motion orbits immediately. Placement continuation, however,
/// must wait until release to know whether the gesture was a click or a drag.
/// This small tracker performs only that classification; it never interprets
/// the click semantically and never mutates camera state.
#[derive(Debug, Default, Clone, Copy)]
pub struct RightClickActivationTracker {
    drag: Option<DragState>,
}

impl RightClickActivationTracker {
    /// Creates an idle click-activation tracker.
    pub const fn new() -> Self {
        Self { drag: None }
    }

    /// Starts tracking a right-button press if the gate allows beginning in
    /// the viewport.
    pub fn begin(&mut self, position: Vec2, gate: InputGate) {
        self.drag = None;
        if !position.is_finite() {
            return;
        }
        if gate.decide(InputPhase::BeginGesture).allows_viewport() {
            self.drag = Some(DragState::new(position));
        }
    }

    /// Updates tracking for pointer motion. Returns true only on the first
    /// sample that crosses the maximum click-displacement budget.
    pub fn track(&mut self, position: Vec2, gate: InputGate) -> bool {
        let Some(mut drag) = self.drag else {
            return false;
        };
        if !position.is_finite() {
            return false;
        }

        let was_click_candidate = drag.max_displacement <= CONTEXT_MENU_MAX_DISPLACEMENT_PX;
        drag.update_position(position);
        if gate
            .decide(InputPhase::ContinueGesture)
            .suppression()
            .is_some()
        {
            drag.suppressed_during_drag = true;
        }
        self.drag = Some(drag);

        was_click_candidate && drag.max_displacement > CONTEXT_MENU_MAX_DISPLACEMENT_PX
    }

    /// Finishes tracking on right-button release.
    pub fn finish(&mut self, position: Vec2, gate: InputGate) -> Option<RightClickRelease> {
        let mut drag = self.drag.take()?;
        if !position.is_finite() {
            return Some(RightClickRelease::Rejected { position });
        }
        drag.update_position(position);

        if drag.max_displacement > CONTEXT_MENU_MAX_DISPLACEMENT_PX {
            return Some(RightClickRelease::Drag { position });
        }
        if drag.suppressed_during_drag || gate.decide(InputPhase::Activate).suppression().is_some()
        {
            return Some(RightClickRelease::Rejected { position });
        }
        Some(RightClickRelease::Click { position })
    }

    /// Clears any active tracking state.
    pub fn reset(&mut self) {
        self.drag = None;
    }

    /// Reconciles tracking with the authoritative button state after focus or
    /// event loss.
    pub fn reconcile_released_button(&mut self, right_pressed: bool) {
        if !right_pressed {
            self.reset();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct DragState {
    press_position: Vec2,
    last_position: Vec2,
    max_displacement: f32,
    suppressed_during_drag: bool,
}

impl DragState {
    fn new(position: Vec2) -> Self {
        Self {
            press_position: position,
            last_position: position,
            max_displacement: 0.0,
            suppressed_during_drag: false,
        }
    }

    /// Updates position bookkeeping and returns movement since the last sample.
    ///
    /// Displacement is tracked even while input is suppressed.  This preserves
    /// the required "never exceeded" context-menu rule and prevents a large
    /// compensating jump if the drag later becomes eligible again.
    fn update_position(&mut self, position: Vec2) -> Vec2 {
        let delta = position - self.last_position;
        self.last_position = position;
        self.max_displacement = self
            .max_displacement
            .max((position - self.press_position).length());
        delta
    }
}

/// Stateful viewport input interpreter for camera navigation and right-click
/// context-menu detection.
///
/// Left-button input is deliberately not interpreted here; selection combines
/// picking hits and explicit modifiers in the selection module.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct ViewportInteraction {
    right_drag: Option<DragState>,
    middle_drag: Option<DragState>,
}

impl ViewportInteraction {
    /// Creates an idle input interpreter.
    pub const fn new() -> Self {
        Self {
            right_drag: None,
            middle_drag: None,
        }
    }

    /// Whether a right- or middle-button viewport drag is currently tracked.
    pub const fn navigation_button_active(&self) -> bool {
        self.right_drag.is_some() || self.middle_drag.is_some()
    }

    /// Clears all in-progress button state, for example after window focus is
    /// lost.  No context-menu command can be produced by a cleared gesture.
    pub fn reset(&mut self) {
        self.right_drag = None;
        self.middle_drag = None;
    }

    pub fn reconcile_released_buttons(&mut self, right_pressed: bool, middle_pressed: bool) {
        if !right_pressed {
            self.right_drag = None;
        }
        if !middle_pressed {
            self.middle_drag = None;
        }
    }

    /// Handles one input event using a freshly computed input gate.
    ///
    /// Events with non-finite positions or wheel deltas are ignored.  Multiple
    /// commands can be returned if right and middle drags are simultaneously
    /// active; their order is deterministic (`Orbit` before `Pan`).
    pub fn handle_event(
        &mut self,
        event: ViewportInputEvent,
        gate: InputGate,
    ) -> Vec<InteractionCommand> {
        match event {
            ViewportInputEvent::PointerMoved { position } => {
                self.handle_pointer_moved(position, gate)
            }
            ViewportInputEvent::ButtonPressed { button, position } => {
                self.handle_button_pressed(button, position, gate)
            }
            ViewportInputEvent::ButtonReleased { button, position } => {
                self.handle_button_released(button, position, gate)
            }
            ViewportInputEvent::MouseWheel {
                delta,
                unit,
                position,
            } => self.handle_mouse_wheel(delta, unit, position, gate),
        }
    }

    fn handle_pointer_moved(&mut self, position: Vec2, gate: InputGate) -> Vec<InteractionCommand> {
        if !position.is_finite() {
            return Vec::new();
        }

        let decision = gate.decide(InputPhase::ContinueGesture);
        let allowed = decision.allows_viewport();
        let mut commands = Vec::new();

        if let Some(drag) = &mut self.right_drag {
            let delta = drag.update_position(position);
            if allowed && delta.length_squared() > 0.0 {
                commands.push(InteractionCommand::Orbit {
                    delta_pixels: delta,
                });
            }
            if !allowed {
                drag.suppressed_during_drag = true;
            }
        }

        if let Some(drag) = &mut self.middle_drag {
            let delta = drag.update_position(position);
            if allowed && delta.length_squared() > 0.0 {
                commands.push(InteractionCommand::Pan {
                    delta_pixels: delta,
                });
            }
            if !allowed {
                drag.suppressed_during_drag = true;
            }
        }

        commands
    }

    fn handle_button_pressed(
        &mut self,
        button: ViewportButton,
        position: Vec2,
        gate: InputGate,
    ) -> Vec<InteractionCommand> {
        if !position.is_finite() {
            return Vec::new();
        }
        if !gate.decide(InputPhase::BeginGesture).allows_viewport() {
            return Vec::new();
        }

        match button {
            ViewportButton::Right => self.right_drag = Some(DragState::new(position)),
            ViewportButton::Middle => self.middle_drag = Some(DragState::new(position)),
            ViewportButton::Left | ViewportButton::Other(_) => {}
        }

        Vec::new()
    }

    fn handle_button_released(
        &mut self,
        button: ViewportButton,
        position: Vec2,
        gate: InputGate,
    ) -> Vec<InteractionCommand> {
        if !position.is_finite() {
            return Vec::new();
        }

        match button {
            ViewportButton::Right => {
                let Some(mut drag) = self.right_drag.take() else {
                    return Vec::new();
                };
                // A release position can differ from the last move position on
                // backends that coalesce motion.  It must still participate in
                // the "never exceeded" threshold test.  It is not converted
                // into a final orbit command because release is an activation,
                // not another immediate drag-motion sample.
                drag.update_position(position);

                if gate.decide(InputPhase::Activate).allows_viewport()
                    && !drag.suppressed_during_drag
                    && drag.max_displacement <= CONTEXT_MENU_MAX_DISPLACEMENT_PX
                {
                    vec![InteractionCommand::RequestContextMenu { position }]
                } else {
                    Vec::new()
                }
            }
            ViewportButton::Middle => {
                self.middle_drag.take();
                Vec::new()
            }
            ViewportButton::Left | ViewportButton::Other(_) => Vec::new(),
        }
    }

    fn handle_mouse_wheel(
        &mut self,
        delta: Vec2,
        unit: ScrollUnit,
        position: Vec2,
        gate: InputGate,
    ) -> Vec<InteractionCommand> {
        if !position.is_finite() || !delta.is_finite() {
            return Vec::new();
        }
        if !gate.decide(InputPhase::BeginGesture).allows_viewport() {
            return Vec::new();
        }

        let wheel_steps = normalized_wheel_steps(delta, unit);
        if wheel_steps == 0.0 {
            Vec::new()
        } else {
            vec![InteractionCommand::Zoom { wheel_steps }]
        }
    }
}

/// Converts vertical wheel input into normalized wheel steps.
///
/// Only `delta.y` is used.  Positive values mean zoom-in throughout this
/// module; platform integration must normalize backend-specific sign and unit
/// conventions before constructing the event.
pub fn normalized_wheel_steps(delta: Vec2, unit: ScrollUnit) -> f32 {
    if !delta.is_finite() {
        return 0.0;
    }
    match unit {
        ScrollUnit::Line => delta.y,
        ScrollUnit::Pixel => delta.y / PIXELS_PER_WHEEL_STEP,
    }
}

#[cfg(test)]
mod tests {
    use bevy::math::Vec3;

    use super::*;
    use crate::interaction::camera::ORBIT_RADIANS_PER_PIXEL;

    const INSIDE: InputGate = InputGate::INSIDE_VIEWPORT;

    fn outside_gate() -> InputGate {
        InputGate {
            ui_captured: false,
            pointer_in_viewport: false,
        }
    }

    fn ui_gate() -> InputGate {
        InputGate {
            ui_captured: true,
            pointer_in_viewport: true,
        }
    }

    fn press_right(position: Vec2) -> ViewportInputEvent {
        ViewportInputEvent::ButtonPressed {
            button: ViewportButton::Right,
            position,
        }
    }

    fn release_right(position: Vec2) -> ViewportInputEvent {
        ViewportInputEvent::ButtonReleased {
            button: ViewportButton::Right,
            position,
        }
    }

    fn move_to(position: Vec2) -> ViewportInputEvent {
        ViewportInputEvent::PointerMoved { position }
    }

    #[test]
    fn input_gate_gives_ui_priority_over_viewport_and_outside_state() {
        let gate = InputGate {
            ui_captured: true,
            pointer_in_viewport: false,
        };

        assert_eq!(
            gate.decide(InputPhase::BeginGesture),
            InputGateDecision::Suppress(InputSuppression::UiCaptured)
        );
        assert_eq!(
            gate.decide(InputPhase::ContinueGesture),
            InputGateDecision::Suppress(InputSuppression::UiCaptured)
        );
        assert_eq!(
            gate.decide(InputPhase::Activate),
            InputGateDecision::Suppress(InputSuppression::UiCaptured)
        );
    }

    #[test]
    fn input_gate_requires_inside_for_begin_and_activation_but_not_drag_continue() {
        let outside = outside_gate();

        assert_eq!(
            outside.decide(InputPhase::BeginGesture),
            InputGateDecision::Suppress(InputSuppression::OutsideViewport)
        );
        assert_eq!(
            outside.decide(InputPhase::Activate),
            InputGateDecision::Suppress(InputSuppression::OutsideViewport)
        );
        assert_eq!(
            outside.decide(InputPhase::ContinueGesture),
            InputGateDecision::AllowViewport
        );
        assert_eq!(
            INSIDE.decide(InputPhase::BeginGesture),
            InputGateDecision::AllowViewport
        );
    }

    #[test]
    fn right_press_release_without_movement_requests_context_menu() {
        let mut input = ViewportInteraction::new();
        let position = Vec2::new(100.0, 80.0);

        assert!(input.handle_event(press_right(position), INSIDE).is_empty());
        let commands = input.handle_event(release_right(position), INSIDE);

        assert_eq!(
            commands,
            vec![InteractionCommand::RequestContextMenu { position }]
        );
    }

    #[test]
    fn right_drag_orbits_immediately_even_before_threshold_is_exceeded() {
        let mut input = ViewportInteraction::new();
        input.handle_event(press_right(Vec2::ZERO), INSIDE);

        let commands = input.handle_event(move_to(Vec2::new(1.0, 0.0)), INSIDE);

        assert_eq!(
            commands,
            vec![InteractionCommand::Orbit {
                delta_pixels: Vec2::new(1.0, 0.0)
            }]
        );
    }

    #[test]
    fn right_drag_orbit_path_applies_inverted_pitch_without_changing_yaw() {
        let mut input = ViewportInteraction::new();
        input.handle_event(press_right(Vec2::ZERO), INSIDE);
        let commands = input.handle_event(move_to(Vec2::new(0.0, 20.0)), INSIDE);
        assert_eq!(
            commands,
            vec![InteractionCommand::Orbit {
                delta_pixels: Vec2::new(0.0, 20.0)
            }]
        );

        let mut rig = CameraRig::new(Vec3::ZERO, 0.3, 0.1, 10.0);
        assert!(apply_camera_commands(&mut rig, &commands));

        assert_close(rig.yaw_radians(), 0.3);
        assert_close(rig.pitch_radians(), 0.1 + 20.0 * ORBIT_RADIANS_PER_PIXEL);
    }

    #[test]
    fn exact_diagonal_five_pixel_displacement_still_requests_context_menu() {
        let mut input = ViewportInteraction::new();
        input.handle_event(press_right(Vec2::ZERO), INSIDE);

        let move_commands = input.handle_event(move_to(Vec2::new(3.0, 4.0)), INSIDE);
        assert_eq!(
            move_commands,
            vec![InteractionCommand::Orbit {
                delta_pixels: Vec2::new(3.0, 4.0)
            }]
        );

        let release_position = Vec2::new(3.0, 4.0);
        let release_commands = input.handle_event(release_right(release_position), INSIDE);
        assert_eq!(
            release_commands,
            vec![InteractionCommand::RequestContextMenu {
                position: release_position
            }]
        );
    }

    #[test]
    fn displacement_above_five_pixels_suppresses_context_menu() {
        let mut input = ViewportInteraction::new();
        input.handle_event(press_right(Vec2::ZERO), INSIDE);
        input.handle_event(move_to(Vec2::new(5.000_1, 0.0)), INSIDE);

        let commands = input.handle_event(release_right(Vec2::new(5.000_1, 0.0)), INSIDE);

        assert!(commands.is_empty());
    }

    #[test]
    fn exceeding_threshold_then_returning_to_press_still_suppresses_menu() {
        let mut input = ViewportInteraction::new();
        input.handle_event(press_right(Vec2::ZERO), INSIDE);

        input.handle_event(move_to(Vec2::new(6.0, 0.0)), INSIDE);
        input.handle_event(move_to(Vec2::ZERO), INSIDE);

        assert!(
            input
                .handle_event(release_right(Vec2::ZERO), INSIDE)
                .is_empty()
        );
    }

    #[test]
    fn coalesced_release_movement_counts_toward_context_menu_threshold() {
        let mut input = ViewportInteraction::new();
        input.handle_event(press_right(Vec2::ZERO), INSIDE);

        assert!(
            input
                .handle_event(release_right(Vec2::new(6.0, 0.0)), INSIDE)
                .is_empty()
        );
    }

    #[test]
    fn right_click_activation_tracker_classifies_stationary_release_as_click() {
        let mut tracker = RightClickActivationTracker::new();
        let position = Vec2::new(100.0, 80.0);

        tracker.begin(position, INSIDE);
        assert!(!tracker.track(position, INSIDE));

        assert_eq!(
            tracker.finish(position, INSIDE),
            Some(RightClickRelease::Click { position })
        );
    }

    #[test]
    fn right_click_activation_tracker_allows_exact_five_pixel_displacement() {
        let mut tracker = RightClickActivationTracker::new();
        let release = Vec2::new(3.0, 4.0);

        tracker.begin(Vec2::ZERO, INSIDE);
        assert!(!tracker.track(release, INSIDE));

        assert_eq!(
            tracker.finish(release, INSIDE),
            Some(RightClickRelease::Click { position: release })
        );
    }

    #[test]
    fn right_click_activation_tracker_reports_first_threshold_crossing_once() {
        let mut tracker = RightClickActivationTracker::new();

        tracker.begin(Vec2::ZERO, INSIDE);
        assert!(!tracker.track(Vec2::new(4.0, 0.0), INSIDE));
        assert!(tracker.track(Vec2::new(6.0, 0.0), INSIDE));
        assert!(!tracker.track(Vec2::new(7.0, 0.0), INSIDE));

        let release = Vec2::ZERO;
        assert_eq!(
            tracker.finish(release, INSIDE),
            Some(RightClickRelease::Drag { position: release })
        );
    }

    #[test]
    fn right_click_activation_tracker_counts_coalesced_release_displacement() {
        let mut tracker = RightClickActivationTracker::new();
        let release = Vec2::new(5.000_1, 0.0);

        tracker.begin(Vec2::ZERO, INSIDE);

        assert_eq!(
            tracker.finish(release, INSIDE),
            Some(RightClickRelease::Drag { position: release })
        );
    }

    #[test]
    fn right_click_activation_tracker_rejects_ui_suppressed_gesture() {
        let mut tracker = RightClickActivationTracker::new();
        let position = Vec2::new(1.0, 0.0);

        tracker.begin(Vec2::ZERO, INSIDE);
        assert!(!tracker.track(position, ui_gate()));

        assert_eq!(
            tracker.finish(position, INSIDE),
            Some(RightClickRelease::Rejected { position })
        );
    }

    #[test]
    fn right_click_activation_tracker_follows_context_menu_outside_drag_rule() {
        let mut tracker = RightClickActivationTracker::new();
        let release = Vec2::new(1.0, 0.0);

        tracker.begin(Vec2::ZERO, INSIDE);
        assert!(!tracker.track(release, outside_gate()));

        assert_eq!(
            tracker.finish(release, INSIDE),
            Some(RightClickRelease::Click { position: release })
        );
    }

    #[test]
    fn ui_capture_before_right_press_prevents_any_viewport_gesture() {
        let mut input = ViewportInteraction::new();
        let position = Vec2::new(10.0, 10.0);

        assert!(
            input
                .handle_event(press_right(position), ui_gate())
                .is_empty()
        );
        assert!(
            input
                .handle_event(move_to(position + Vec2::X), ui_gate())
                .is_empty()
        );
        assert!(
            input
                .handle_event(release_right(position), ui_gate())
                .is_empty()
        );
    }

    #[test]
    fn ui_capture_during_right_drag_suppresses_orbit_and_invalidates_menu() {
        let mut input = ViewportInteraction::new();
        input.handle_event(press_right(Vec2::ZERO), INSIDE);

        assert!(
            input
                .handle_event(move_to(Vec2::new(1.0, 0.0)), ui_gate())
                .is_empty()
        );
        assert!(
            input
                .handle_event(release_right(Vec2::new(1.0, 0.0)), INSIDE)
                .is_empty()
        );
    }

    #[test]
    fn leaving_viewport_during_established_drag_does_not_drop_navigation_capture() {
        let mut input = ViewportInteraction::new();
        input.handle_event(press_right(Vec2::ZERO), INSIDE);

        let commands = input.handle_event(move_to(Vec2::new(10.0, 0.0)), outside_gate());

        assert_eq!(
            commands,
            vec![InteractionCommand::Orbit {
                delta_pixels: Vec2::new(10.0, 0.0)
            }]
        );
    }

    #[test]
    fn outside_release_never_activates_context_menu() {
        let mut input = ViewportInteraction::new();
        input.handle_event(press_right(Vec2::ZERO), INSIDE);

        assert!(
            input
                .handle_event(release_right(Vec2::new(1.0, 0.0)), outside_gate())
                .is_empty()
        );
    }

    #[test]
    fn middle_drag_pans_immediately() {
        let mut input = ViewportInteraction::new();
        input.handle_event(
            ViewportInputEvent::ButtonPressed {
                button: ViewportButton::Middle,
                position: Vec2::new(5.0, 5.0),
            },
            INSIDE,
        );

        let commands = input.handle_event(move_to(Vec2::new(9.0, 1.0)), INSIDE);

        assert_eq!(
            commands,
            vec![InteractionCommand::Pan {
                delta_pixels: Vec2::new(4.0, -4.0)
            }]
        );
    }

    #[test]
    fn simultaneous_right_and_middle_drags_emit_deterministic_orbit_then_pan() {
        let mut input = ViewportInteraction::new();
        input.handle_event(press_right(Vec2::ZERO), INSIDE);
        input.handle_event(
            ViewportInputEvent::ButtonPressed {
                button: ViewportButton::Middle,
                position: Vec2::ZERO,
            },
            INSIDE,
        );

        let commands = input.handle_event(move_to(Vec2::new(2.0, 3.0)), INSIDE);

        assert_eq!(
            commands,
            vec![
                InteractionCommand::Orbit {
                    delta_pixels: Vec2::new(2.0, 3.0)
                },
                InteractionCommand::Pan {
                    delta_pixels: Vec2::new(2.0, 3.0)
                }
            ]
        );
    }

    #[test]
    fn line_wheel_emits_normalized_zoom_steps() {
        let mut input = ViewportInteraction::new();
        let commands = input.handle_event(
            ViewportInputEvent::MouseWheel {
                delta: Vec2::new(0.0, 2.0),
                unit: ScrollUnit::Line,
                position: Vec2::ZERO,
            },
            INSIDE,
        );

        assert_eq!(
            commands,
            vec![InteractionCommand::Zoom { wheel_steps: 2.0 }]
        );
    }

    #[test]
    fn pixel_wheel_is_normalized_by_fixed_pixels_per_step() {
        assert_close(
            normalized_wheel_steps(
                Vec2::new(0.0, PIXELS_PER_WHEEL_STEP * 2.0),
                ScrollUnit::Pixel,
            ),
            2.0,
        );
    }

    #[test]
    fn horizontal_wheel_alone_does_not_zoom() {
        let mut input = ViewportInteraction::new();
        let commands = input.handle_event(
            ViewportInputEvent::MouseWheel {
                delta: Vec2::new(2.0, 0.0),
                unit: ScrollUnit::Line,
                position: Vec2::ZERO,
            },
            INSIDE,
        );

        assert!(commands.is_empty());
    }

    #[test]
    fn ui_capture_or_outside_suppresses_wheel_zoom() {
        let mut input = ViewportInteraction::new();
        let event = ViewportInputEvent::MouseWheel {
            delta: Vec2::new(0.0, 1.0),
            unit: ScrollUnit::Line,
            position: Vec2::ZERO,
        };

        assert!(input.handle_event(event, ui_gate()).is_empty());
        assert!(input.handle_event(event, outside_gate()).is_empty());
    }

    #[test]
    fn camera_commands_apply_orbit_pan_and_zoom_to_rig() {
        let mut rig = CameraRig::new(Vec3::ZERO, 0.0, 0.0, 12.0);
        let changed = apply_camera_commands(
            &mut rig,
            &[
                InteractionCommand::Orbit {
                    delta_pixels: Vec2::new(10.0, 0.0),
                },
                InteractionCommand::Pan {
                    delta_pixels: Vec2::new(10.0, 0.0),
                },
                InteractionCommand::Zoom { wheel_steps: 1.0 },
            ],
        );

        assert!(changed);
        assert!(rig.yaw_radians() < 0.0);
        assert!(rig.target().x < 0.0);
        assert_close(rig.distance(), 10.0);
    }

    #[test]
    fn context_menu_command_does_not_count_as_camera_navigation() {
        let mut rig = CameraRig::default();
        let changed = apply_camera_command(
            &mut rig,
            InteractionCommand::RequestContextMenu {
                position: Vec2::ZERO,
            },
        );

        assert!(!changed);
    }

    #[test]
    fn reset_prevents_late_context_menu_after_focus_loss() {
        let mut input = ViewportInteraction::new();
        input.handle_event(press_right(Vec2::ZERO), INSIDE);
        input.reset();

        assert!(
            input
                .handle_event(release_right(Vec2::ZERO), INSIDE)
                .is_empty()
        );
        assert!(!input.navigation_button_active());
    }

    #[test]
    fn released_button_reconciliation_cancels_stale_drag_without_context_menu() {
        let mut input = ViewportInteraction::new();
        input.handle_event(press_right(Vec2::ZERO), INSIDE);
        assert!(input.navigation_button_active());

        input.reconcile_released_buttons(false, true);

        assert!(!input.navigation_button_active());
        assert!(
            input
                .handle_event(release_right(Vec2::ZERO), INSIDE)
                .is_empty()
        );
    }

    #[test]
    fn non_finite_positions_are_ignored() {
        let mut input = ViewportInteraction::new();
        let bad = Vec2::new(f32::NAN, 0.0);

        assert!(input.handle_event(press_right(bad), INSIDE).is_empty());
        assert!(input.handle_event(move_to(bad), INSIDE).is_empty());
        assert!(input.handle_event(release_right(bad), INSIDE).is_empty());
        assert!(!input.navigation_button_active());
    }

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1.0e-5,
            "expected {expected}, got {actual}"
        );
    }
}
