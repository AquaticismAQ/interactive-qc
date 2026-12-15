//! Bevy-to-egui/viewport input conversion for the shared interaction state machine.
//!
//! The conversions here are deliberately thin.  They do not implement a second
//! orbit/pan/context-menu state machine.  Bevy cursor positions arrive in
//! logical pixels and are converted to physical pixels before constructing
//! [`ViewportInputEvent`].  The shared [`ViewportInteraction`] therefore retains
//! the exact five-physical-pixel maximum-displacement context-menu rule.
//!
//! Event ordering across Bevy's separate cursor/button/wheel message streams is
//! not globally preserved by the engine.  This module uses a deterministic
//! per-frame order (focus/cursor events, cursor movement, buttons, then wheel)
//! while preserving absolute positions.  The low-rate viewport gestures used
//! here are insensitive to that ordering limitation in normal use.

use crate::i18n::{tr, tr_args};
use bevy::camera::Viewport;
use bevy::input::ButtonState;
use bevy::input::mouse::{MouseButtonInput, MouseScrollUnit as BevyMouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use bevy::window::{CursorLeft, CursorMoved, PrimaryWindow, WindowFocused};
use bevy_egui::egui;
use bevy_egui::input::EguiWantsInput;

use crate::interaction::{
    AimBounds, AimDirection, CONTEXT_MENU_MAX_DISPLACEMENT_PX, InputGate, InputPhase,
    InteractionCommand, PhysicalPosition, PlacementCancelReason, PlacementEffect, PointerModifiers,
    ScrollUnit, ViewportButton, ViewportInputEvent,
};
use crate::presentation::viewport_state::{ViewportCamera, ViewportState};

/// Physical-pixel viewport rectangle within the primary window.
///
/// The rectangle is stored in physical pixels because that is the coordinate
/// contract of the interaction layer.  [`Self::set_logical_rect`] performs the
/// high-DPI conversion once when the UI layout is updated.  Containment uses a
/// half-open rectangle: the minimum edge is inside and the maximum edge is
/// outside, matching normal rasterized rectangle semantics.
#[derive(Resource, Debug, Clone, Copy, Default, PartialEq)]
pub struct ViewportRect {
    min_physical: Vec2,
    max_physical: Vec2,
}

impl ViewportRect {
    /// Creates an empty viewport rectangle.
    pub const fn empty() -> Self {
        Self {
            min_physical: Vec2::ZERO,
            max_physical: Vec2::ZERO,
        }
    }

    /// Replaces the rectangle from logical UI coordinates.
    ///
    /// `physical_pixels_per_logical_unit` is the scale appropriate to the logical
    /// coordinate space being converted: the window scale factor for Bevy window
    /// logical pixels, or egui's pixels-per-point value for an egui rectangle.
    /// Invalid or non-positive scales and non-finite coordinates produce an
    /// empty rectangle rather than a partially valid interaction region.
    pub fn set_logical_rect(
        &mut self,
        min_logical: Vec2,
        max_logical: Vec2,
        physical_pixels_per_logical_unit: f32,
    ) {
        if !physical_pixels_per_logical_unit.is_finite()
            || physical_pixels_per_logical_unit <= 0.0
            || !min_logical.is_finite()
            || !max_logical.is_finite()
        {
            *self = Self::empty();
            return;
        }
        let first = min_logical * physical_pixels_per_logical_unit;
        let second = max_logical * physical_pixels_per_logical_unit;
        self.min_physical = first.min(second);
        self.max_physical = first.max(second);
    }

    /// Replaces the rectangle directly in physical window pixels.
    ///
    /// Non-finite endpoints produce an empty rectangle.
    pub fn set_physical_rect(&mut self, min_physical: Vec2, max_physical: Vec2) {
        if !min_physical.is_finite() || !max_physical.is_finite() {
            *self = Self::empty();
            return;
        }
        self.min_physical = min_physical.min(max_physical);
        self.max_physical = min_physical.max(max_physical);
    }

    /// Minimum physical-pixel corner.
    pub const fn min_physical(self) -> Vec2 {
        self.min_physical
    }

    /// Maximum physical-pixel corner.  This edge is outside the rectangle.
    pub const fn max_physical(self) -> Vec2 {
        self.max_physical
    }

    /// Physical size before conversion to integer render-viewport pixels.
    pub fn size_physical(self) -> Vec2 {
        (self.max_physical - self.min_physical).max(Vec2::ZERO)
    }

    /// Whether the rectangle has positive area.
    pub fn has_area(self) -> bool {
        let size = self.size_physical();
        size.x > 0.0 && size.y > 0.0
    }

    /// Whether a physical window position lies inside the half-open rectangle.
    pub fn contains_physical(self, position: Vec2) -> bool {
        position.is_finite()
            && self.has_area()
            && position.x >= self.min_physical.x
            && position.y >= self.min_physical.y
            && position.x < self.max_physical.x
            && position.y < self.max_physical.y
    }

    /// Converts to Bevy's integer physical render viewport.
    ///
    /// The minimum is floored and maximum ceiled so a fractional UI rectangle
    /// does not leave unpainted gaps.  Coordinates are clamped at zero; clipping
    /// to the actual target size remains Bevy's responsibility.  `None` means
    /// the rectangle has no positive integer area.
    pub fn to_bevy_viewport(self) -> Option<Viewport> {
        if !self.has_area() {
            return None;
        }
        let min_x = self.min_physical.x.floor().max(0.0) as u32;
        let min_y = self.min_physical.y.floor().max(0.0) as u32;
        let max_x = self.max_physical.x.ceil().max(0.0) as u32;
        let max_y = self.max_physical.y.ceil().max(0.0) as u32;
        let width = max_x.saturating_sub(min_x);
        let height = max_y.saturating_sub(min_y);
        if width == 0 || height == 0 {
            return None;
        }
        Some(Viewport {
            physical_position: UVec2::new(min_x, min_y),
            physical_size: UVec2::new(width, height),
            depth: 0.0..1.0,
        })
    }
}

/// Applies the shared physical viewport rectangle to marked Bevy cameras.
///
/// The egui layout remains responsible for updating [`ViewportRect`].  This
/// system only copies that rectangle into Bevy's render viewport so camera
/// projection, render clipping and `Camera::viewport_to_world` describe the
/// same central viewport.  Assignments are skipped when the integer physical
/// rectangle is unchanged to avoid needless camera change detection.
pub fn sync_viewport_render_rect_system(
    viewport_rect: Res<ViewportRect>,
    mut cameras: Query<&mut Camera, With<ViewportCamera>>,
) {
    let desired = viewport_rect.to_bevy_viewport();
    for mut camera in &mut cameras {
        let unchanged = match (&camera.viewport, &desired) {
            (None, None) => true,
            (Some(current), Some(desired)) => {
                current.physical_position == desired.physical_position
                    && current.physical_size == desired.physical_size
                    && current.depth == desired.depth
            }
            _ => false,
        };
        if !unchanged {
            camera.viewport = desired.clone();
        }
    }
}

/// Converts an egui rectangle into a Bevy physical render viewport clipped to
/// the current render-target bounds.
///
/// The fractional rectangle is rounded outward (minimum down, maximum up) so
/// clipping does not introduce an unpainted seam.  Coordinates outside the
/// target are clamped rather than passed to the renderer: an out-of-bounds
/// viewport is invalid for the render backend and can panic during rapid or
/// minimized-window resizing.  `None` means the clipped rectangle has no
/// positive integer area and the camera should not render for that frame.
pub fn clipped_bevy_viewport_from_egui_rect(
    rect: egui::Rect,
    pixels_per_point: f32,
    target_physical_size: UVec2,
) -> Option<Viewport> {
    if !pixels_per_point.is_finite()
        || pixels_per_point <= 0.0
        || target_physical_size.x == 0
        || target_physical_size.y == 0
        || !rect.min.x.is_finite()
        || !rect.min.y.is_finite()
        || !rect.max.x.is_finite()
        || !rect.max.y.is_finite()
    {
        return None;
    }

    let width = target_physical_size.x as f32;
    let height = target_physical_size.y as f32;
    let min_x = (rect.min.x * pixels_per_point).floor().clamp(0.0, width) as u32;
    let min_y = (rect.min.y * pixels_per_point).floor().clamp(0.0, height) as u32;
    let max_x = (rect.max.x * pixels_per_point).ceil().clamp(0.0, width) as u32;
    let max_y = (rect.max.y * pixels_per_point).ceil().clamp(0.0, height) as u32;
    let viewport_width = max_x.saturating_sub(min_x);
    let viewport_height = max_y.saturating_sub(min_y);
    if viewport_width == 0 || viewport_height == 0 {
        return None;
    }

    Some(Viewport {
        physical_position: UVec2::new(min_x, min_y),
        physical_size: UVec2::new(viewport_width, viewport_height),
        depth: 0.0..1.0,
    })
}

/// Converts a logical Bevy cursor position to physical pixels.
///
/// Positive Y remains downward in both representations.  Callers should use the
/// scale factor of the window that produced the logical position.
pub fn logical_to_physical(position_logical: Vec2, scale_factor: f32) -> Vec2 {
    position_logical * scale_factor
}

/// Builds the interaction input gate for one physical pointer position.
///
/// UI capture is supplied separately because egui state is frame-level rather
/// than a world-space hit.  `None` means the pointer is outside the window and
/// therefore outside the viewport.
pub fn input_gate_for_pointer(
    ui_captured: bool,
    position_physical: Option<Vec2>,
    viewport_rect: ViewportRect,
) -> InputGate {
    InputGate {
        ui_captured,
        pointer_in_viewport: position_physical
            .is_some_and(|position| viewport_rect.contains_physical(position)),
    }
}

/// Converts `bevy_egui` pointer-capture state into the gate's UI capture bit.
///
/// This is the correct conservative capture bit for camera navigation and
/// selection: active drags of egui widgets continue to capture the pointer even
/// after the cursor leaves the originating widget.
pub fn egui_pointer_capture(egui_wants_input: Option<&EguiWantsInput>) -> bool {
    egui_wants_input.is_some_and(EguiWantsInput::wants_any_pointer_input)
}

/// Reports only whether the pointer is geometrically over an egui area.
///
/// Placement drags that originate in an egui panel need this weaker test when
/// deciding whether the pointer is over UI at the current sample.  Using
/// [`egui_pointer_capture`] for that purpose would keep the drag permanently
/// suppressed because the source widget remains captured while it is dragged.
/// Camera navigation and selection must continue to use the stronger capture
/// helper instead.
pub fn egui_pointer_over_area(egui_wants_input: Option<&EguiWantsInput>) -> bool {
    egui_wants_input.is_some_and(EguiWantsInput::is_pointer_over_area)
}

fn non_background_egui_layer_at(ctx: &egui::Context, position_egui_points: Vec2) -> bool {
    if !position_egui_points.is_finite() {
        return false;
    }
    ctx.layer_id_at(egui::pos2(position_egui_points.x, position_egui_points.y))
        .is_some_and(|layer| layer.order != egui::Order::Background)
}

/// Strong pointer capture for camera navigation and selection inside the
/// central 3D viewport.
///
/// egui's frame-level `wants_any_pointer_input` deliberately treats the
/// background `CentralPanel` as an occupied area because the panel allocates
/// the entire remaining window rectangle.  Using that bit directly therefore
/// suppresses every viewport gesture even when the pointer is over passive 3D
/// space rather than an interactive widget.  The live shell's central panel is
/// intentionally passive: within it, only a non-background egui layer (for
/// example a floating window, popup, or context menu), an actively used egui
/// widget, or an open popup captures viewport input.  Side/bottom panels are
/// outside the central viewport rectangle, so their background-layer geometry
/// does not need to be inferred here.
///
/// If no egui context is available this falls back to the conservative legacy
/// frame-level capture bit rather than risking input passing through UI.
pub fn egui_pointer_capture_in_viewport(
    egui_wants_input: Option<&EguiWantsInput>,
    egui_context: Option<&egui::Context>,
    position_egui_points: Vec2,
) -> bool {
    if egui_wants_input.is_some_and(|input| input.is_using_pointer() || input.is_popup_open()) {
        return true;
    }
    if let Some(ctx) = egui_context {
        return non_background_egui_layer_at(ctx, position_egui_points);
    }
    egui_pointer_capture(egui_wants_input)
}

/// Geometric UI-overlap test for viewport placement drops.
///
/// Placement drags intentionally originate in egui widgets, so an active egui
/// pointer interaction must not by itself keep the drop permanently suppressed.
/// A non-background layer or an open popup still means the drop position is
/// occupied by UI.  As with [`egui_pointer_capture_in_viewport`], the passive
/// background central panel is explicitly not treated as an obstruction; in
/// its absence the conservative legacy geometric test is retained.
pub fn egui_pointer_over_area_in_viewport(
    egui_wants_input: Option<&EguiWantsInput>,
    egui_context: Option<&egui::Context>,
    position_egui_points: Vec2,
) -> bool {
    if egui_wants_input.is_some_and(EguiWantsInput::is_popup_open) {
        return true;
    }
    if let Some(ctx) = egui_context {
        return non_background_egui_layer_at(ctx, position_egui_points);
    }
    egui_pointer_over_area(egui_wants_input)
}

/// Reads Shift/Ctrl state for selection modifiers.
///
/// This deliberately maps Ctrl, not a platform-specific Command substitute.
pub fn pointer_modifiers(keys: &ButtonInput<KeyCode>) -> PointerModifiers {
    PointerModifiers {
        shift: keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight),
        ctrl: keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight),
    }
}

/// Converts the Bevy mouse buttons understood by the shared viewport state machine.
///
/// Back/forward buttons have no portable numeric meaning in Bevy and are not
/// invented as `Other` codes; only explicit `MouseButton::Other` values are
/// preserved.
pub fn viewport_button_from_bevy(button: MouseButton) -> Option<ViewportButton> {
    match button {
        MouseButton::Left => Some(ViewportButton::Left),
        MouseButton::Right => Some(ViewportButton::Right),
        MouseButton::Middle => Some(ViewportButton::Middle),
        MouseButton::Other(code) => Some(ViewportButton::Other(code)),
        MouseButton::Back | MouseButton::Forward => None,
    }
}

/// Converts Bevy wheel units without changing the delta sign or magnitude.
pub const fn scroll_unit_from_bevy(unit: BevyMouseScrollUnit) -> ScrollUnit {
    match unit {
        BevyMouseScrollUnit::Line => ScrollUnit::Line,
        BevyMouseScrollUnit::Pixel => ScrollUnit::Pixel,
    }
}

/// Held-arrow navigation speed in the same physical-pixel-equivalent units used
/// by pointer deltas. This is a deterministic input mapping, not a claim that
/// the physical display actually contains that many pixels.
pub const KEYBOARD_NAVIGATION_PIXELS_PER_SECOND: f32 = 120.0;

/// Held zoom-key speed in normalized wheel steps per second.
pub const KEYBOARD_ZOOM_STEPS_PER_SECOND: f32 = 2.0;

/// Maximum frame duration integrated for one held-key sample.
///
/// The cap prevents a breakpoint, window occlusion, or other long scheduling
/// stall from turning one sampled input state into a large discontinuous camera
/// jump. Normal interactive frames are far below this bound.
pub const KEYBOARD_NAVIGATION_MAX_FRAME_SECONDS: f32 = 0.1;

/// Keyboard navigation state sampled for one frame.
///
/// `arrow_direction` uses the same sign convention as pointer deltas: positive
/// X is the rightward direction and positive Y is the downward direction. When
/// `pan_instead_of_orbit` is false the arrows orbit; when true they pan.
/// Orbit arrows deliberately remain digital equivalents of mouse drags, so
/// their vertical response follows the camera rig's inverted pitch-drag
/// convention rather than receiving a separate keyboard-only sign correction.
/// Pan and zoom are unrelated controls and are not inverted. A positive
/// `zoom_direction` zooms in.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct KeyboardNavigationInput {
    /// Signed arrow-key direction before diagonal normalization.
    pub arrow_direction: Vec2,
    /// `-1`, `0`, or `+1` after opposing zoom keys are cancelled.
    pub zoom_direction: i8,
    /// Whether Shift selects pan rather than orbit for the arrow keys.
    pub pan_instead_of_orbit: bool,
}

impl KeyboardNavigationInput {
    /// Converts this sampled state into deterministic camera commands for one
    /// frame. Opposing arrows cancel before diagonal normalization, opposing
    /// zoom keys cancel exactly, non-finite/non-positive frame times produce no
    /// motion, and frame integration is capped at
    /// [`KEYBOARD_NAVIGATION_MAX_FRAME_SECONDS`].
    pub fn commands(self, delta_seconds: f32) -> Vec<InteractionCommand> {
        if !delta_seconds.is_finite() || delta_seconds <= 0.0 {
            return Vec::new();
        }
        let seconds = delta_seconds.min(KEYBOARD_NAVIGATION_MAX_FRAME_SECONDS);
        let mut commands = Vec::new();

        let mut direction = self.arrow_direction;
        if direction.is_finite() && direction.length_squared() > 1.0 {
            direction = direction.normalize();
        }
        if direction.is_finite() && direction.length_squared() > 0.0 {
            let delta_pixels = direction * (KEYBOARD_NAVIGATION_PIXELS_PER_SECOND * seconds);
            if self.pan_instead_of_orbit {
                commands.push(InteractionCommand::Pan { delta_pixels });
            } else {
                commands.push(InteractionCommand::Orbit { delta_pixels });
            }
        }

        if self.zoom_direction != 0 {
            commands.push(InteractionCommand::Zoom {
                wheel_steps: f32::from(self.zoom_direction)
                    * KEYBOARD_ZOOM_STEPS_PER_SECOND
                    * seconds,
            });
        }
        commands
    }
}

/// Samples the documented viewport navigation keys.
///
/// This helper deliberately does not inspect egui focus. Integration must not
/// call it into effect while UI keyboard capture is active; that separate gate
/// is what prevents typing in a text field from moving the camera.
pub fn keyboard_navigation_input(keys: &ButtonInput<KeyCode>) -> KeyboardNavigationInput {
    let pressed = |key| keys.pressed(key);
    let right = u8::from(pressed(KeyCode::ArrowRight));
    let left = u8::from(pressed(KeyCode::ArrowLeft));
    let down = u8::from(pressed(KeyCode::ArrowDown));
    let up = u8::from(pressed(KeyCode::ArrowUp));
    let zoom_in =
        pressed(KeyCode::PageUp) || pressed(KeyCode::Equal) || pressed(KeyCode::NumpadAdd);
    let zoom_out =
        pressed(KeyCode::PageDown) || pressed(KeyCode::Minus) || pressed(KeyCode::NumpadSubtract);

    KeyboardNavigationInput {
        arrow_direction: Vec2::new(
            f32::from(right) - f32::from(left),
            f32::from(down) - f32::from(up),
        ),
        zoom_direction: i8::from(zoom_in) - i8::from(zoom_out),
        pan_instead_of_orbit: pressed(KeyCode::ShiftLeft) || pressed(KeyCode::ShiftRight),
    }
}

/// Converts the currently held documented navigation keys into camera commands
/// for one frame. See [`KeyboardNavigationInput::commands`] for the exact rate,
/// cancellation, normalization, and frame-cap rules.
pub fn keyboard_navigation_commands(
    keys: &ButtonInput<KeyCode>,
    delta_seconds: f32,
) -> Vec<InteractionCommand> {
    keyboard_navigation_input(keys).commands(delta_seconds)
}

/// Held crosshair movement speed while explicit keyboard-aim placement is
/// active, in physical pixels per second. This is a deterministic input
/// mapping chosen for viewport traversal, not a claim about the physical
/// display.
pub const KEYBOARD_AIM_PIXELS_PER_SECOND: f32 = 300.0;

/// Held crosshair movement speed while Shift is held during keyboard-aim
/// placement, in physical pixels per second. The slower shift-modified rate
/// exists for precise placement; Shift does not change the direction mapping.
pub const KEYBOARD_AIM_SLOW_PIXELS_PER_SECOND: f32 = 60.0;

/// Maximum frame duration integrated for one held-key aim sample.
///
/// This reuses the camera-navigation cap so a scheduling stall cannot turn one
/// sampled input state into a large discontinuous crosshair jump.
pub const KEYBOARD_AIM_MAX_FRAME_SECONDS: f32 = KEYBOARD_NAVIGATION_MAX_FRAME_SECONDS;

/// Samples the arrow keys as a keyboard-aim nudge direction.
///
/// Opposing arrows cancel exactly before normalization, matching the camera
/// navigation mapping. Positive X is rightward and positive Y downward, the
/// coordinate convention of [`crate::interaction::KeyboardAim`]. The returned
/// vector has length at most `sqrt(2)`; the aim state machine normalizes
/// diagonal movement so digital diagonals are not faster by `sqrt(2)`.
pub fn keyboard_aim_direction(keys: &ButtonInput<KeyCode>) -> AimDirection {
    let pressed = |key| keys.pressed(key);
    let right = u8::from(pressed(KeyCode::ArrowRight));
    let left = u8::from(pressed(KeyCode::ArrowLeft));
    let down = u8::from(pressed(KeyCode::ArrowDown));
    let up = u8::from(pressed(KeyCode::ArrowUp));
    AimDirection::new(
        f32::from(right) - f32::from(left),
        f32::from(down) - f32::from(up),
    )
}

/// Samples the shift-modified keyboard-aim speed in physical pixels per
/// second. Holding either Shift key selects the slower precision rate.
pub fn keyboard_aim_speed_pixels_per_second(keys: &ButtonInput<KeyCode>) -> f32 {
    if keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight) {
        KEYBOARD_AIM_SLOW_PIXELS_PER_SECOND
    } else {
        KEYBOARD_AIM_PIXELS_PER_SECOND
    }
}

/// Whether the current key events request confirmation of keyboard-aim
/// placement. Both the main and numpad Enter keys are accepted as
/// edge-triggered confirmations, so a held key cannot repeatedly confirm.
pub fn keyboard_aim_confirm_requested(keys: &ButtonInput<KeyCode>) -> bool {
    keys.just_pressed(KeyCode::Enter) || keys.just_pressed(KeyCode::NumpadEnter)
}

/// Converts a viewport rectangle stored in egui points into inclusive
/// physical-pixel aim bounds.
///
/// The conversion uses the same identity as the shell's pointer mapping:
/// physical pixels equal egui points multiplied by egui's pixels-per-point.
/// `None` is returned for non-finite input, a non-positive scale, or a
/// rectangle without positive width and height (for example while the window
/// is minimized); integration must skip bounds updates rather than cancel aim
/// in that transient state.
pub fn keyboard_aim_bounds_from_viewport_rect(
    min_egui_points: Vec2,
    max_egui_points: Vec2,
    pixels_per_point: f32,
) -> Option<AimBounds> {
    if !pixels_per_point.is_finite()
        || pixels_per_point <= 0.0
        || !min_egui_points.is_finite()
        || !max_egui_points.is_finite()
    {
        return None;
    }
    let first = min_egui_points * pixels_per_point;
    let second = max_egui_points * pixels_per_point;
    let min_physical = first.min(second);
    let max_physical = first.max(second);
    AimBounds::new(
        PhysicalPosition::new(min_physical.x, min_physical.y),
        PhysicalPosition::new(max_physical.x, max_physical.y),
    )
    .ok()
}

/// Samples camera navigation input while honoring the keyboard-aim override.
///
/// While explicit keyboard-aim placement is active the arrow keys belong to
/// the crosshair, so their camera orbit/pan contribution is removed here at
/// the deterministic input-mapping layer. Zoom keys are not part of the
/// override: they still navigate the camera, and camera navigation cancels
/// placement through the shared cancellation path.
pub fn keyboard_navigation_input_with_aim_override(
    keys: &ButtonInput<KeyCode>,
    keyboard_aim_active: bool,
) -> KeyboardNavigationInput {
    let mut input = keyboard_navigation_input(keys);
    if keyboard_aim_active {
        input.arrow_direction = Vec2::ZERO;
    }
    input
}

/// Whether the current key events request a keyboard-invoked viewport context
/// menu. Both the dedicated platform menu key and the common Shift+F10
/// alternative are accepted.
pub fn keyboard_context_menu_requested(keys: &ButtonInput<KeyCode>) -> bool {
    keys.just_pressed(KeyCode::ContextMenu)
        || ((keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight))
            && keys.just_pressed(KeyCode::F10))
}

/// Exact user-facing viewport keyboard help.
///
/// Keeping these lines next to the input mapping makes drift between the help
/// text and implemented behavior visible in focused unit tests. The lines are
/// intentionally explicit about remaining gaps rather than implying complete
/// pointer-free operation.
pub fn keyboard_help_lines() -> Vec<String> {
    vec![
        tr_args(
            "viewport-help-arrow-orbit",
            &crate::i18n_args!(
                "speed" => format!("{KEYBOARD_NAVIGATION_PIXELS_PER_SECOND:.0}"),
            ),
        ),
        tr_args(
            "viewport-help-shift-arrow-pan",
            &crate::i18n_args!(
                "speed" => format!("{KEYBOARD_NAVIGATION_PIXELS_PER_SECOND:.0}"),
            ),
        ),
        tr_args(
            "viewport-help-zoom-keys",
            &crate::i18n_args!(
                "speed" => format!("{KEYBOARD_ZOOM_STEPS_PER_SECOND:.1}"),
            ),
        ),
        tr("presentation-f-frame-the-current-atom-molecule-or-derived-bond-focus"),
        tr("presentation-ctrl-tab-ctrl-shift-tab-cycle-keyboard-object-focus-forward"),
        tr("presentation-escape-cancel-placement-transient-dialogs-first-then-close-menus-help"),
        tr("presentation-contextmenu-key-or-shift-f10-open-the-viewport-menu-for"),
        tr("presentation-delete-delete-a-focused-single-atom-using-the-same-validated"),
        tr("presentation-ctrl-z-undo-ctrl-y-or-ctrl-shift-z-redo"),
        tr_args(
            "viewport-help-keyboard-aim-place",
            &crate::i18n_args!(
                "speed" => format!("{KEYBOARD_AIM_PIXELS_PER_SECOND:.0}"),
                "slow-speed" => format!("{KEYBOARD_AIM_SLOW_PIXELS_PER_SECOND:.0}"),
            ),
        ),
        tr(
            "presentation-viewport-keyboard-shortcuts-are-inactive-whenever-egui-wants-keyboard-input",
        ),
        tr("presentation-when-the-main-window-is-focused-these-shortcuts-do-not"),
        tr("presentation-if-a-ui-widget-has-keyboard-focus-egui-consumes-the"),
        tr("presentation-remaining-keyboard-gaps-there-is-no-keyboard-picking-of-an"),
    ]
}

/// Most recent primary-window pointer state relevant to viewport interactions.
#[derive(Resource, Debug, Clone, Copy, Default, PartialEq)]
pub struct ViewportPointer {
    physical_position: Option<Vec2>,
    modifiers: PointerModifiers,
}

impl ViewportPointer {
    /// Most recent absolute physical position inside the primary window.
    pub const fn physical_position(self) -> Option<Vec2> {
        self.physical_position
    }

    /// Shift/Ctrl state captured for click interpretation.
    pub const fn modifiers(self) -> PointerModifiers {
        self.modifiers
    }

    /// Replaces the pointer position.
    pub fn set_physical_position(&mut self, position: Option<Vec2>) {
        self.physical_position = position.filter(|position| position.is_finite());
    }

    /// Replaces modifier state.
    pub fn set_modifiers(&mut self, modifiers: PointerModifiers) {
        self.modifiers = modifiers;
    }
}

/// Maximum pointer displacement for a left-button selection click.
///
/// The shared interaction state machine deliberately does not interpret the
/// left button.  This adapter uses the same five-physical-pixel activation
/// tolerance previously used by the viewport shell for selection.  The constant
/// is not the context-menu implementation: right-button eligibility remains
/// owned exclusively by [`crate::interaction::ViewportInteraction`].
pub const LEFT_CLICK_MAX_DISPLACEMENT_PX: f32 = CONTEXT_MENU_MAX_DISPLACEMENT_PX;

#[derive(Debug, Clone, Copy, PartialEq)]
struct LeftClickPress {
    press_position: Vec2,
    max_displacement: f32,
    ui_suppressed_during_drag: bool,
}

impl LeftClickPress {
    fn new(position: Vec2) -> Self {
        Self {
            press_position: position,
            max_displacement: 0.0,
            ui_suppressed_during_drag: false,
        }
    }

    fn track(&mut self, position: Vec2, ui_captured: bool) {
        if !position.is_finite() {
            return;
        }
        self.max_displacement = self
            .max_displacement
            .max((position - self.press_position).length());
        self.ui_suppressed_during_drag |= ui_captured;
    }

    fn accepts_release(&self, position: Vec2, gate: InputGate) -> bool {
        if !position.is_finite() {
            return false;
        }
        let max_displacement = self
            .max_displacement
            .max((position - self.press_position).length());
        gate.decide(InputPhase::Activate).allows_viewport()
            && !self.ui_suppressed_during_drag
            && max_displacement <= LEFT_CLICK_MAX_DISPLACEMENT_PX
    }
}

/// Tracks whether a left-button release is a selection click.
///
/// The shared [`crate::interaction::ViewportInteraction`] intentionally owns
/// only camera gestures and right-click context-menu detection.  This small
/// adapter resource supplies the missing press/release hygiene for selection:
/// a click must begin inside the viewport without UI capture, must not be used
/// for active placement, must never be captured by UI during the drag, and must
/// stay within [`LEFT_CLICK_MAX_DISPLACEMENT_PX`].  Unlike the old shell logic,
/// a release alone is insufficient when the press began over UI or outside the
/// viewport.
#[derive(Resource, Debug, Default, Clone, Copy, PartialEq)]
pub struct ViewportLeftClickTracker {
    press: Option<LeftClickPress>,
}

impl ViewportLeftClickTracker {
    /// Starts tracking a left press when the begin gate admits it.
    pub fn begin(&mut self, position: Vec2, gate: InputGate, placement_active: bool) {
        self.press = None;
        if placement_active
            || !position.is_finite()
            || !gate.decide(InputPhase::BeginGesture).allows_viewport()
        {
            return;
        }
        self.press = Some(LeftClickPress::new(position));
    }

    /// Tracks an absolute pointer sample while the button remains pressed.
    pub fn track(&mut self, position: Vec2, ui_captured: bool) {
        if let Some(press) = &mut self.press {
            press.track(position, ui_captured);
        }
    }

    /// Finishes the gesture and returns whether the release is a click.
    ///
    /// The tracker is always cleared by release, including releases that are
    /// rejected because placement or UI capture is active.
    pub fn finish(&mut self, position: Vec2, gate: InputGate, placement_active: bool) -> bool {
        let Some(press) = self.press.take() else {
            return false;
        };
        !placement_active && press.accepts_release(position, gate)
    }

    /// Cancels any in-progress click without emitting selection input.
    pub fn cancel(&mut self) {
        self.press = None;
    }

    /// Whether a left press is currently being tracked.
    pub const fn is_tracking(&self) -> bool {
        self.press.is_some()
    }
}

/// Left-click activation accepted by the viewport input gate.
///
/// Selection resolution is intentionally deferred to analytic picking; this
/// message carries only pointer and modifier state.
#[derive(Message, Debug, Clone, Copy, PartialEq)]
pub struct ViewportLeftClick {
    /// Physical-pixel position in the primary window.
    pub position_physical: Vec2,
    /// Modifiers held when the release was processed.
    pub modifiers: PointerModifiers,
}

/// Context-menu request emitted by the shared interaction state machine.
///
/// A request is produced only when the maximum right-button displacement never
/// exceeded five physical pixels.  Exactly five pixels remains eligible; that
/// rule is enforced by [`crate::interaction::ViewportInteraction`], not here.
#[derive(Message, Debug, Clone, Copy, PartialEq)]
pub struct ViewportContextMenuRequest {
    /// Physical-pixel position where the menu should open.
    pub position_physical: Vec2,
}

/// Placement cancellation caused by viewport-level input/navigation handling.
///
/// Placement payloads are owned outside the shared interaction interpreter, so
/// this message lets the atom-placement bridge remove a pending payload when
/// navigation, focus loss, or window loss interrupts the drag.  It carries no
/// chemistry data and never represents a successful placement.
#[derive(Message, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ViewportPlacementCancelled {
    /// Machine or adapter-determined cancellation reason.
    pub reason: PlacementCancelReason,
}

/// Translates Bevy input messages into shared viewport input events.
///
/// Right and middle button input is fed to [`ViewportInteraction`].  Left
/// press/release hygiene is tracked by [`ViewportLeftClickTracker`] because the
/// shared input interpreter deliberately does not own selection clicks.  Only
/// fully accepted left releases are emitted as [`ViewportLeftClick`] messages
/// for analytic selection.  Camera commands emitted by the shared state machine
/// are applied immediately to [`ViewportState`], which also reports navigation
/// to active placement.
#[allow(clippy::too_many_arguments)]
pub fn translate_viewport_input_system(
    windows: Query<(Entity, &Window), With<PrimaryWindow>>,
    mut cursor_moved: MessageReader<CursorMoved>,
    mut mouse_buttons: MessageReader<MouseButtonInput>,
    mut mouse_wheel: MessageReader<MouseWheel>,
    mut cursor_left: MessageReader<CursorLeft>,
    mut window_focused: MessageReader<WindowFocused>,
    keys: Res<ButtonInput<KeyCode>>,
    egui_wants_input: Option<Res<EguiWantsInput>>,
    viewport_rect: Res<ViewportRect>,
    mut pointer: ResMut<ViewportPointer>,
    mut left_click_tracker: ResMut<ViewportLeftClickTracker>,
    mut viewport: ResMut<ViewportState>,
    mut click_writer: MessageWriter<ViewportLeftClick>,
    mut context_menu_writer: MessageWriter<ViewportContextMenuRequest>,
    mut placement_cancel_writer: MessageWriter<ViewportPlacementCancelled>,
) {
    let Ok((window_entity, window)) = windows.single() else {
        // Drain backend messages so stale input cannot be replayed when the
        // primary window is recreated.  Ongoing gestures and placement cannot
        // meaningfully survive loss of the window.
        for _ in cursor_moved.read() {}
        for _ in mouse_buttons.read() {}
        for _ in mouse_wheel.read() {}
        for _ in cursor_left.read() {}
        for _ in window_focused.read() {}
        pointer.set_physical_position(None);
        left_click_tracker.cancel();
        let placement_was_active = viewport.placement().is_active();
        viewport.reset_input_and_placement();
        if placement_was_active {
            placement_cancel_writer.write(ViewportPlacementCancelled {
                reason: PlacementCancelReason::UserCancelled,
            });
        }
        return;
    };

    let scale_factor = window.scale_factor();
    let ui_captured = egui_pointer_capture(egui_wants_input.as_deref());
    pointer.set_modifiers(pointer_modifiers(&keys));

    macro_rules! dispatch_viewport_event {
        ($event:expr, $gate:expr) => {{
            let applied = viewport.dispatch_interaction_event($event, $gate);
            for position in applied.context_menu_positions {
                context_menu_writer.write(ViewportContextMenuRequest {
                    position_physical: position,
                });
            }
            if let Some(PlacementEffect::Cancelled { reason }) = applied.placement_effect {
                placement_cancel_writer.write(ViewportPlacementCancelled { reason });
            }
        }};
    }

    // Focus loss is handled first and conservatively.  No release/click that
    // might arrive in the same frame is allowed to complete a stale gesture.
    let mut focus_lost = false;
    for event in window_focused.read() {
        if event.window == window_entity && !event.focused {
            focus_lost = true;
        }
    }
    if focus_lost {
        pointer.set_physical_position(None);
        left_click_tracker.cancel();
        let placement_was_active = viewport.placement().is_active();
        viewport.reset_input_and_placement();
        if placement_was_active {
            placement_cancel_writer.write(ViewportPlacementCancelled {
                reason: PlacementCancelReason::UserCancelled,
            });
        }
        for _ in cursor_left.read() {}
        for _ in cursor_moved.read() {}
        for _ in mouse_buttons.read() {}
        for _ in mouse_wheel.read() {}
        return;
    }

    for event in cursor_left.read() {
        if event.window == window_entity {
            pointer.set_physical_position(None);
            left_click_tracker.cancel();
        }
    }

    for event in cursor_moved.read() {
        if event.window != window_entity {
            continue;
        }
        let position = logical_to_physical(event.position, scale_factor);
        pointer.set_physical_position(Some(position));
        left_click_tracker.track(position, ui_captured);
        let gate = input_gate_for_pointer(ui_captured, Some(position), *viewport_rect);
        dispatch_viewport_event!(ViewportInputEvent::PointerMoved { position }, gate);
    }

    for event in mouse_buttons.read() {
        if event.window != window_entity {
            continue;
        }
        let Some(position) = pointer
            .physical_position()
            .or_else(|| window.physical_cursor_position())
        else {
            continue;
        };
        pointer.set_physical_position(Some(position));
        let gate = input_gate_for_pointer(ui_captured, Some(position), *viewport_rect);
        let placement_active = viewport.placement().is_active();
        let mut emit_left_click = false;

        if event.button == MouseButton::Left {
            match event.state {
                ButtonState::Pressed => {
                    left_click_tracker.begin(position, gate, placement_active);
                }
                ButtonState::Released => {
                    emit_left_click = left_click_tracker.finish(position, gate, placement_active);
                }
            }
        }

        if let Some(button) = viewport_button_from_bevy(event.button) {
            let input_event = match event.state {
                ButtonState::Pressed => ViewportInputEvent::ButtonPressed { button, position },
                ButtonState::Released => ViewportInputEvent::ButtonReleased { button, position },
            };
            dispatch_viewport_event!(input_event, gate);
        }

        if emit_left_click {
            click_writer.write(ViewportLeftClick {
                position_physical: position,
                modifiers: pointer.modifiers(),
            });
        }
    }

    for event in mouse_wheel.read() {
        if event.window != window_entity {
            continue;
        }
        let Some(position) = pointer
            .physical_position()
            .or_else(|| window.physical_cursor_position())
        else {
            continue;
        };
        let gate = input_gate_for_pointer(ui_captured, Some(position), *viewport_rect);
        dispatch_viewport_event!(
            ViewportInputEvent::MouseWheel {
                delta: Vec2::new(event.x, event.y),
                unit: scroll_unit_from_bevy(event.unit),
                position,
            },
            gate
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presentation::viewport_state::ViewportState;

    fn inside_gate() -> InputGate {
        InputGate::INSIDE_VIEWPORT
    }

    #[test]
    fn logical_rect_is_scaled_to_physical_and_half_open() {
        let mut rect = ViewportRect::empty();
        rect.set_logical_rect(Vec2::new(10.0, 20.0), Vec2::new(110.0, 220.0), 2.0);
        assert_eq!(rect.min_physical(), Vec2::new(20.0, 40.0));
        assert_eq!(rect.max_physical(), Vec2::new(220.0, 440.0));
        assert!(rect.contains_physical(Vec2::new(20.0, 40.0)));
        assert!(rect.contains_physical(Vec2::new(219.5, 439.5)));
        assert!(
            !rect.contains_physical(Vec2::new(220.0, 440.0)),
            "the maximum edge is outside the half-open rectangle"
        );
        assert!(!rect.contains_physical(Vec2::new(19.5, 40.0)));
    }

    #[test]
    fn invalid_rect_inputs_produce_empty_rectangle() {
        let mut rect = ViewportRect::empty();
        rect.set_logical_rect(Vec2::new(0.0, 0.0), Vec2::new(100.0, 100.0), 0.0);
        assert!(!rect.has_area());
        rect.set_logical_rect(Vec2::new(f32::NAN, 0.0), Vec2::new(100.0, 100.0), 1.0);
        assert!(!rect.has_area());
        rect.set_physical_rect(Vec2::new(0.0, 0.0), Vec2::new(f32::INFINITY, 100.0));
        assert!(!rect.has_area());
    }

    #[test]
    fn bevy_viewport_conversion_rounds_outward() {
        let mut rect = ViewportRect::empty();
        rect.set_physical_rect(Vec2::new(0.2, 0.4), Vec2::new(99.8, 59.6));
        let viewport = rect.to_bevy_viewport().expect("positive area converts");
        assert_eq!(viewport.physical_position, UVec2::new(0, 0));
        assert_eq!(viewport.physical_size, UVec2::new(100, 60));
    }

    #[test]
    fn empty_rect_has_no_bevy_viewport() {
        assert!(ViewportRect::empty().to_bevy_viewport().is_none());
    }

    #[test]
    fn clipped_bevy_viewport_rounds_outward_and_clips_to_target() {
        let viewport = clipped_bevy_viewport_from_egui_rect(
            egui::Rect::from_min_max(egui::pos2(-2.2, 10.4), egui::pos2(105.1, 52.6)),
            2.0,
            UVec2::new(200, 100),
        )
        .expect("partially overlapping rectangle should produce a viewport");

        assert_eq!(viewport.physical_position, UVec2::new(0, 20));
        assert_eq!(viewport.physical_size, UVec2::new(200, 80));
        let end = viewport.physical_position + viewport.physical_size;
        assert!(end.x <= 200 && end.y <= 100);
    }

    #[test]
    fn clipped_bevy_viewport_rejects_empty_target_or_zero_intersection() {
        let rect = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(50.0, 50.0));
        assert!(
            clipped_bevy_viewport_from_egui_rect(rect, 1.0, UVec2::ZERO).is_none(),
            "a zero-sized/minimized render target has no valid viewport"
        );
        assert!(
            clipped_bevy_viewport_from_egui_rect(rect, 0.0, UVec2::new(100, 100)).is_none(),
            "invalid scaling has no valid viewport"
        );

        let outside = egui::Rect::from_min_max(egui::pos2(150.0, 0.0), egui::pos2(200.0, 50.0));
        assert!(clipped_bevy_viewport_from_egui_rect(outside, 1.0, UVec2::new(100, 100)).is_none());
    }

    #[test]
    fn input_gate_is_inside_only_with_uncaptured_pointer() {
        let inside = input_gate_for_pointer(false, Some(Vec2::new(5.0, 5.0)), {
            let mut rect = ViewportRect::empty();
            rect.set_physical_rect(Vec2::ZERO, Vec2::new(10.0, 10.0));
            rect
        });
        assert!(inside.decide(InputPhase::Activate).allows_viewport());

        let outside = input_gate_for_pointer(false, None, ViewportRect::empty());
        assert!(!outside.decide(InputPhase::Activate).allows_viewport());

        let captured = input_gate_for_pointer(true, Some(Vec2::new(5.0, 5.0)), {
            let mut rect = ViewportRect::empty();
            rect.set_physical_rect(Vec2::ZERO, Vec2::new(10.0, 10.0));
            rect
        });
        assert!(!captured.decide(InputPhase::Activate).allows_viewport());
    }

    #[test]
    fn egui_capture_helpers_are_conservative_without_resource() {
        assert!(!egui_pointer_capture(None));
        assert!(!egui_pointer_over_area(None));
    }

    fn egui_capture_probe_context(with_window: bool) -> (egui::Context, egui::Pos2) {
        let pointer = egui::pos2(400.0, 300.0);
        let ctx = egui::Context::default();
        for first_pass in [true, false] {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(800.0, 600.0),
                )),
                events: first_pass
                    .then(|| egui::Event::PointerMoved(pointer))
                    .into_iter()
                    .collect(),
                ..Default::default()
            };
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE)
                    .show(ctx, |_ui| {});
                if with_window {
                    egui::Window::new("probe window")
                        .fixed_pos(egui::pos2(360.0, 260.0))
                        .show(ctx, |ui| {
                            ui.label("interactive egui window");
                        });
                }
            });
        }
        (ctx, pointer)
    }

    #[test]
    fn passive_background_central_panel_does_not_capture_viewport_input() {
        let (ctx, pointer) = egui_capture_probe_context(false);
        assert_eq!(
            ctx.layer_id_at(pointer).map(|layer| layer.order),
            Some(egui::Order::Background),
            "the probe must reproduce egui's background central-panel layer before testing the exception"
        );
        assert!(ctx.is_pointer_over_area());
        assert!(ctx.wants_pointer_input());

        let position = Vec2::new(pointer.x, pointer.y);
        assert!(!egui_pointer_capture_in_viewport(
            None,
            Some(&ctx),
            position
        ));
        assert!(!egui_pointer_over_area_in_viewport(
            None,
            Some(&ctx),
            position
        ));
    }

    #[test]
    fn floating_window_above_central_panel_captures_viewport_input() {
        let (ctx, pointer) = egui_capture_probe_context(true);
        assert_eq!(
            ctx.layer_id_at(pointer).map(|layer| layer.order),
            Some(egui::Order::Middle),
            "the probe window must actually cover the pointer before testing capture"
        );

        let position = Vec2::new(pointer.x, pointer.y);
        assert!(egui_pointer_capture_in_viewport(None, Some(&ctx), position));
        assert!(egui_pointer_over_area_in_viewport(
            None,
            Some(&ctx),
            position
        ));
    }

    #[test]
    fn missing_egui_context_falls_back_to_legacy_conservative_capture_bits() {
        let position = Vec2::new(400.0, 300.0);
        assert!(!egui_pointer_capture_in_viewport(None, None, position));
        assert!(!egui_pointer_over_area_in_viewport(None, None, position));
    }

    #[test]
    fn pointer_modifiers_map_both_sides_of_shift_and_ctrl() {
        let mut keys = ButtonInput::<KeyCode>::default();
        assert!(!pointer_modifiers(&keys).shift);
        keys.press(KeyCode::ShiftRight);
        assert!(pointer_modifiers(&keys).shift);
        keys.press(KeyCode::ControlLeft);
        assert!(pointer_modifiers(&keys).ctrl);
    }

    #[test]
    fn back_and_forward_buttons_are_not_invented_as_other() {
        assert_eq!(viewport_button_from_bevy(MouseButton::Back), None);
        assert_eq!(viewport_button_from_bevy(MouseButton::Forward), None);
        assert_eq!(
            viewport_button_from_bevy(MouseButton::Other(17)),
            Some(ViewportButton::Other(17))
        );
        assert_eq!(
            viewport_button_from_bevy(MouseButton::Middle),
            Some(ViewportButton::Middle)
        );
    }

    #[test]
    fn clean_small_release_is_a_click() {
        let mut tracker = ViewportLeftClickTracker::default();
        let press = Vec2::new(100.0, 100.0);
        tracker.begin(press, inside_gate(), false);
        assert!(tracker.is_tracking());
        tracker.track(Vec2::new(102.0, 101.0), false);
        assert!(tracker.finish(Vec2::new(102.0, 101.0), inside_gate(), false));
        assert!(!tracker.is_tracking());
    }

    #[test]
    fn release_beyond_five_physical_pixels_is_not_a_click() {
        let mut tracker = ViewportLeftClickTracker::default();
        tracker.begin(Vec2::new(100.0, 100.0), inside_gate(), false);
        tracker.track(Vec2::new(106.1, 100.0), false);
        assert!(!tracker.finish(Vec2::new(106.1, 100.0), inside_gate(), false));
    }

    #[test]
    fn exactly_five_pixels_remains_a_click() {
        let mut tracker = ViewportLeftClickTracker::default();
        tracker.begin(Vec2::new(100.0, 100.0), inside_gate(), false);
        assert!(
            tracker.finish(Vec2::new(105.0, 100.0), inside_gate(), false),
            "the displacement rule is a maximum, matching the context-menu rule"
        );
    }

    #[test]
    fn ui_capture_during_drag_suppresses_click() {
        let mut tracker = ViewportLeftClickTracker::default();
        tracker.begin(Vec2::new(100.0, 100.0), inside_gate(), false);
        tracker.track(Vec2::new(101.0, 100.0), true);
        assert!(!tracker.finish(Vec2::new(101.0, 100.0), inside_gate(), false));
    }

    #[test]
    fn placement_activity_suppresses_click_gesture() {
        let mut tracker = ViewportLeftClickTracker::default();
        tracker.begin(Vec2::new(100.0, 100.0), inside_gate(), true);
        assert!(!tracker.is_tracking());
        tracker.begin(Vec2::new(100.0, 100.0), inside_gate(), false);
        assert!(!tracker.finish(Vec2::new(100.0, 100.0), inside_gate(), true));
    }

    #[test]
    fn press_beginning_outside_viewport_is_not_a_click() {
        let mut tracker = ViewportLeftClickTracker::default();
        let outside_gate = InputGate {
            ui_captured: false,
            pointer_in_viewport: false,
        };
        tracker.begin(Vec2::new(100.0, 100.0), outside_gate, false);
        assert!(!tracker.is_tracking());
    }

    #[test]
    fn arrow_keys_orbit_with_documented_direction_and_rate() {
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::ArrowRight);

        let commands = keyboard_navigation_commands(&keys, 0.05);

        assert_eq!(
            commands,
            vec![InteractionCommand::Orbit {
                delta_pixels: Vec2::new(KEYBOARD_NAVIGATION_PIXELS_PER_SECOND * 0.05, 0.0)
            }]
        );
    }

    #[test]
    fn vertical_arrow_orbit_intentionally_shares_inverted_pointer_pitch_response() {
        use crate::interaction::{CameraRig, ORBIT_RADIANS_PER_PIXEL, apply_camera_command};

        for (key, vertical_sign) in [(KeyCode::ArrowDown, 1.0_f32), (KeyCode::ArrowUp, -1.0_f32)] {
            let mut keys = ButtonInput::<KeyCode>::default();
            keys.press(key);
            let commands = keyboard_navigation_commands(&keys, 0.05);
            let expected_delta = Vec2::new(
                0.0,
                vertical_sign * KEYBOARD_NAVIGATION_PIXELS_PER_SECOND * 0.05,
            );
            assert_eq!(
                commands,
                vec![InteractionCommand::Orbit {
                    delta_pixels: expected_delta
                }],
                "arrow keys remain digital equivalents of same-direction mouse drags"
            );

            let mut rig = CameraRig::new(Vec3::ZERO, 0.25, 0.0, 10.0);
            assert!(apply_camera_command(&mut rig, commands[0]));

            assert_eq!(rig.yaw_radians(), 0.25);
            let expected_pitch = vertical_sign
                * KEYBOARD_NAVIGATION_PIXELS_PER_SECOND
                * 0.05
                * ORBIT_RADIANS_PER_PIXEL;
            assert!(
                (rig.pitch_radians() - expected_pitch).abs() < 1.0e-5,
                "expected pitch {expected_pitch}, got {}",
                rig.pitch_radians()
            );
        }
    }

    #[test]
    fn shift_arrow_keys_pan_instead_of_orbit() {
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::ShiftRight);
        keys.press(KeyCode::ArrowDown);

        let commands = keyboard_navigation_commands(&keys, 0.025);

        assert_eq!(
            commands,
            vec![InteractionCommand::Pan {
                delta_pixels: Vec2::new(0.0, KEYBOARD_NAVIGATION_PIXELS_PER_SECOND * 0.025)
            }]
        );
    }

    #[test]
    fn opposing_navigation_keys_cancel_exactly() {
        let mut keys = ButtonInput::<KeyCode>::default();
        for key in [
            KeyCode::ArrowRight,
            KeyCode::ArrowLeft,
            KeyCode::ArrowDown,
            KeyCode::ArrowUp,
            KeyCode::PageUp,
            KeyCode::PageDown,
        ] {
            keys.press(key);
        }

        let input = keyboard_navigation_input(&keys);

        assert_eq!(input.arrow_direction, Vec2::ZERO);
        assert_eq!(input.zoom_direction, 0);
        assert!(input.commands(1.0).is_empty());
    }

    #[test]
    fn diagonal_keyboard_motion_is_normalized_to_the_documented_rate() {
        let commands = KeyboardNavigationInput {
            arrow_direction: Vec2::new(1.0, 1.0),
            zoom_direction: 0,
            pan_instead_of_orbit: false,
        }
        .commands(0.05);

        let [InteractionCommand::Orbit { delta_pixels }] = commands.as_slice() else {
            panic!("expected exactly one orbit command, got {commands:?}");
        };
        assert!(
            (delta_pixels.length() - KEYBOARD_NAVIGATION_PIXELS_PER_SECOND * 0.05).abs() < 1.0e-4
        );
        assert!(delta_pixels.x > 0.0);
        assert_eq!(delta_pixels.x, delta_pixels.y);
    }

    #[test]
    fn long_frames_are_capped_for_keyboard_navigation() {
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::ArrowRight);
        keys.press(KeyCode::NumpadAdd);

        let commands = keyboard_navigation_commands(&keys, 5.0);

        assert_eq!(commands.len(), 2);
        assert!(commands.iter().any(|command| matches!(
            command,
            InteractionCommand::Orbit { delta_pixels }
                if *delta_pixels
                    == Vec2::new(
                        KEYBOARD_NAVIGATION_PIXELS_PER_SECOND
                            * KEYBOARD_NAVIGATION_MAX_FRAME_SECONDS,
                        0.0
                    )
        )));
        assert!(commands.iter().any(|command| matches!(
            command,
            InteractionCommand::Zoom { wheel_steps }
                if (*wheel_steps
                    - KEYBOARD_ZOOM_STEPS_PER_SECOND * KEYBOARD_NAVIGATION_MAX_FRAME_SECONDS)
                    .abs()
                    < f32::EPSILON
        )));
    }

    #[test]
    fn zoom_keys_use_documented_sign_and_cancel_opposites() {
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::PageUp);
        assert_eq!(keyboard_navigation_input(&keys).zoom_direction, 1);
        keys.press(KeyCode::Equal);
        assert_eq!(keyboard_navigation_input(&keys).zoom_direction, 1);
        keys.press(KeyCode::Minus);
        assert_eq!(keyboard_navigation_input(&keys).zoom_direction, 0);
        keys.reset(KeyCode::Minus);
        keys.press(KeyCode::NumpadSubtract);
        assert_eq!(keyboard_navigation_input(&keys).zoom_direction, 0);
        keys.reset(KeyCode::PageUp);
        keys.reset(KeyCode::Equal);
        assert_eq!(keyboard_navigation_input(&keys).zoom_direction, -1);
    }

    #[test]
    fn invalid_or_zero_frame_times_produce_no_keyboard_camera_motion() {
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::ArrowRight);
        keys.press(KeyCode::PageUp);
        for seconds in [0.0, -0.1, f32::NAN, f32::INFINITY] {
            assert!(keyboard_navigation_commands(&keys, seconds).is_empty());
        }
    }

    #[test]
    fn context_menu_accepts_menu_key_and_shift_f10_as_edge_triggered_shortcuts() {
        let mut keys = ButtonInput::<KeyCode>::default();
        assert!(!keyboard_context_menu_requested(&keys));

        keys.press(KeyCode::ContextMenu);
        assert!(keyboard_context_menu_requested(&keys));
        keys.clear();
        assert!(
            !keyboard_context_menu_requested(&keys),
            "holding the menu key must not repeatedly open menus"
        );
        keys.reset_all();

        keys.press(KeyCode::F10);
        assert!(
            !keyboard_context_menu_requested(&keys),
            "plain F10 is not the documented shortcut"
        );
        keys.reset(KeyCode::F10);
        keys.press(KeyCode::ShiftLeft);
        keys.press(KeyCode::F10);
        assert!(keyboard_context_menu_requested(&keys));
    }

    #[test]
    fn keyboard_help_lists_exact_bindings_capture_rule_and_remaining_gaps() {
        let help = keyboard_help_lines().join("\n");

        for required in [
            "Arrow keys (held): orbit",
            "Shift+Arrow keys (held): pan",
            "PageUp, =, or numpad + (held): zoom in",
            "PageDown, -, or numpad - (held): zoom out",
            "F: frame the current",
            "Ctrl+Tab / Ctrl+Shift+Tab: cycle keyboard object focus",
            "Escape: cancel placement",
            "ContextMenu key or Shift+F10",
            "Delete: delete a focused atom or molecule-scale connected component",
            "Ctrl+Z: undo; Ctrl+Y or Ctrl+Shift+Z: redo",
            "inactive whenever egui wants keyboard input",
            "first enabled menu row receives initial keyboard focus",
            "do not require the mouse cursor to be inside the viewport",
            "keyboard-opened menu is not closed merely because the cursor is outside",
            "egui consumes the first Escape to leave that widget",
            "Atom keyboard aim-and-place:",
            "arrow keys move the crosshair",
            "Enter places the atom at the crosshair using the same placement-plane, drop-validation, and overlap rules as a pointer drop",
            "camera navigation or zoom also cancels placement",
            "Remaining keyboard gaps:",
        ] {
            assert!(
                help.contains(required),
                "help is missing `{required}`:\n{help}"
            );
        }
        assert!(
            !help.contains("only viewport-navigation shortcut"),
            "stale help must not claim that F is the only navigation shortcut"
        );
        assert!(
            !help.contains("no keyboard-only pointer placement"),
            "stale help must not claim keyboard placement is absent now that aim-and-place exists"
        );
        assert!(
            help.contains("no keyboard picking of an arbitrary screen position"),
            "the remaining arbitrary-picking gap must stay documented honestly"
        );
    }

    #[test]
    fn keyboard_aim_direction_cancels_opposing_arrows_and_uses_screen_signs() {
        let mut keys = ButtonInput::<KeyCode>::default();
        assert_eq!(keyboard_aim_direction(&keys), AimDirection::new(0.0, 0.0));

        keys.press(KeyCode::ArrowRight);
        assert_eq!(keyboard_aim_direction(&keys), AimDirection::new(1.0, 0.0));
        keys.press(KeyCode::ArrowLeft);
        assert_eq!(
            keyboard_aim_direction(&keys),
            AimDirection::new(0.0, 0.0),
            "opposing horizontal arrows cancel exactly"
        );

        keys.reset_all();
        keys.press(KeyCode::ArrowDown);
        assert_eq!(
            keyboard_aim_direction(&keys),
            AimDirection::new(0.0, 1.0),
            "positive Y is downward in the aim coordinate contract"
        );
        keys.press(KeyCode::ArrowUp);
        assert_eq!(keyboard_aim_direction(&keys), AimDirection::new(0.0, 0.0));
    }

    #[test]
    fn keyboard_aim_speed_selects_slow_rate_only_while_shift_is_held() {
        let mut keys = ButtonInput::<KeyCode>::default();
        assert_eq!(
            keyboard_aim_speed_pixels_per_second(&keys),
            KEYBOARD_AIM_PIXELS_PER_SECOND
        );
        keys.press(KeyCode::ShiftLeft);
        assert_eq!(
            keyboard_aim_speed_pixels_per_second(&keys),
            KEYBOARD_AIM_SLOW_PIXELS_PER_SECOND
        );
        keys.reset(KeyCode::ShiftLeft);
        keys.press(KeyCode::ShiftRight);
        assert_eq!(
            keyboard_aim_speed_pixels_per_second(&keys),
            KEYBOARD_AIM_SLOW_PIXELS_PER_SECOND
        );
        const { assert!(KEYBOARD_AIM_SLOW_PIXELS_PER_SECOND < KEYBOARD_AIM_PIXELS_PER_SECOND) };
    }

    #[test]
    fn keyboard_aim_confirm_is_edge_triggered_and_accepts_both_enter_keys() {
        let mut keys = ButtonInput::<KeyCode>::default();
        assert!(!keyboard_aim_confirm_requested(&keys));

        keys.press(KeyCode::Enter);
        assert!(keyboard_aim_confirm_requested(&keys));
        keys.clear();
        assert!(
            !keyboard_aim_confirm_requested(&keys),
            "holding Enter must not repeatedly confirm"
        );
        keys.reset_all();

        keys.press(KeyCode::NumpadEnter);
        assert!(keyboard_aim_confirm_requested(&keys));
    }

    #[test]
    fn keyboard_aim_bounds_convert_egui_points_to_physical_pixels() {
        let bounds = keyboard_aim_bounds_from_viewport_rect(
            Vec2::new(10.0, 20.0),
            Vec2::new(110.0, 70.0),
            2.0,
        )
        .expect("positive rectangle converts");

        assert_eq!(bounds.min(), PhysicalPosition::new(20.0, 40.0));
        assert_eq!(bounds.max(), PhysicalPosition::new(220.0, 140.0));
        assert_eq!(bounds.center(), PhysicalPosition::new(120.0, 90.0));
    }

    #[test]
    fn keyboard_aim_bounds_reject_empty_or_invalid_rectangles() {
        assert!(
            keyboard_aim_bounds_from_viewport_rect(Vec2::ZERO, Vec2::ZERO, 1.0).is_none(),
            "a minimized zero-size viewport has no valid aim bounds"
        );
        assert!(
            keyboard_aim_bounds_from_viewport_rect(Vec2::ZERO, Vec2::new(10.0, 10.0), 0.0)
                .is_none()
        );
        assert!(
            keyboard_aim_bounds_from_viewport_rect(
                Vec2::new(f32::NAN, 0.0),
                Vec2::new(10.0, 10.0),
                1.0
            )
            .is_none()
        );
        assert!(
            keyboard_aim_bounds_from_viewport_rect(Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), 1.0)
                .is_none(),
            "a zero-height rectangle has no positive area"
        );
    }

    #[test]
    fn shrinking_viewport_bounds_clamp_an_active_aim_position() {
        use crate::interaction::{BoundaryPolicy, KeyboardAim};

        let wide = keyboard_aim_bounds_from_viewport_rect(
            Vec2::new(0.0, 0.0),
            Vec2::new(200.0, 100.0),
            1.0,
        )
        .expect("wide bounds");
        let mut aim = KeyboardAim::new(wide, BoundaryPolicy::Clamp);
        aim.activate(PhysicalPosition::new(180.0, 90.0))
            .expect("activation inside wide bounds");

        let narrow = keyboard_aim_bounds_from_viewport_rect(
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 50.0),
            1.0,
        )
        .expect("narrow bounds");
        let event = aim
            .set_bounds(narrow)
            .expect("the active position outside the resized viewport is clamped");

        assert_eq!(aim.position(), Some(PhysicalPosition::new(100.0, 50.0)));
        assert!(matches!(
            event,
            crate::interaction::AimEvent::Moved {
                source: crate::interaction::AimMoveSource::BoundsChange,
                ..
            }
        ));
    }

    #[test]
    fn aim_override_removes_only_arrow_camera_motion() {
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::ArrowRight);
        keys.press(KeyCode::PageUp);

        let overridden = keyboard_navigation_input_with_aim_override(&keys, true);
        assert_eq!(overridden.arrow_direction, Vec2::ZERO);
        assert_eq!(
            overridden.zoom_direction, 1,
            "zoom keys are outside the arrow override; they still navigate and therefore cancel placement"
        );
        assert!(
            overridden.commands(0.05).iter().all(|command| !matches!(
                command,
                InteractionCommand::Orbit { .. } | InteractionCommand::Pan { .. }
            )),
            "aim-active arrows must not orbit or pan the camera"
        );

        let inactive = keyboard_navigation_input_with_aim_override(&keys, false);
        assert_eq!(inactive.arrow_direction, Vec2::new(1.0, 0.0));
    }

    fn input_test_world() -> World {
        let mut world = World::new();
        world.init_resource::<Messages<CursorMoved>>();
        world.init_resource::<Messages<MouseButtonInput>>();
        world.init_resource::<Messages<MouseWheel>>();
        world.init_resource::<Messages<CursorLeft>>();
        world.init_resource::<Messages<WindowFocused>>();
        world.init_resource::<Messages<ViewportLeftClick>>();
        world.init_resource::<Messages<ViewportContextMenuRequest>>();
        world.init_resource::<Messages<ViewportPlacementCancelled>>();
        world.init_resource::<ButtonInput<KeyCode>>();
        world.init_resource::<ViewportRect>();
        world.init_resource::<ViewportPointer>();
        world.init_resource::<ViewportLeftClickTracker>();
        world.init_resource::<ViewportState>();
        world
    }

    fn spawn_primary_window(world: &mut World) -> Entity {
        world.spawn((Window::default(), PrimaryWindow)).id()
    }

    fn write_mouse_button(world: &mut World, window: Entity, state: ButtonState) {
        world
            .resource_mut::<Messages<MouseButtonInput>>()
            .write(MouseButtonInput {
                button: MouseButton::Left,
                state,
                window,
            });
    }

    fn write_cursor_moved(world: &mut World, window: Entity, position: Vec2) {
        world
            .resource_mut::<Messages<CursorMoved>>()
            .write(CursorMoved {
                window,
                position,
                delta: None,
            });
    }

    fn translation_schedule() -> Schedule {
        let mut schedule = Schedule::default();
        schedule.add_systems(translate_viewport_input_system);
        schedule
    }

    #[test]
    fn translate_system_emits_left_click_for_clean_press_release() {
        let mut world = input_test_world();
        let window = spawn_primary_window(&mut world);
        world
            .resource_mut::<ViewportRect>()
            .set_physical_rect(Vec2::ZERO, Vec2::new(800.0, 600.0));

        let mut schedule = translation_schedule();
        write_cursor_moved(&mut world, window, Vec2::new(100.0, 100.0));
        write_mouse_button(&mut world, window, ButtonState::Pressed);
        schedule.run(&mut world);
        write_mouse_button(&mut world, window, ButtonState::Released);
        schedule.run(&mut world);

        let clicks: Vec<_> = world
            .resource_mut::<Messages<ViewportLeftClick>>()
            .drain()
            .collect();
        assert_eq!(clicks.len(), 1);
        assert_eq!(clicks[0].position_physical, Vec2::new(100.0, 100.0));
    }

    #[test]
    fn translate_system_suppresses_click_outside_viewport_rect() {
        let mut world = input_test_world();
        let window = spawn_primary_window(&mut world);
        // The viewport occupies only the left half of the window.
        world
            .resource_mut::<ViewportRect>()
            .set_physical_rect(Vec2::ZERO, Vec2::new(50.0, 600.0));

        let mut schedule = translation_schedule();
        write_cursor_moved(&mut world, window, Vec2::new(100.0, 100.0));
        write_mouse_button(&mut world, window, ButtonState::Pressed);
        schedule.run(&mut world);
        write_mouse_button(&mut world, window, ButtonState::Released);
        schedule.run(&mut world);

        assert!(
            world
                .resource_mut::<Messages<ViewportLeftClick>>()
                .drain()
                .next()
                .is_none(),
            "a press beginning outside the viewport must not produce a click"
        );
    }

    #[test]
    fn translate_system_cancels_gesture_on_window_focus_loss() {
        let mut world = input_test_world();
        let window = spawn_primary_window(&mut world);
        world
            .resource_mut::<ViewportRect>()
            .set_physical_rect(Vec2::ZERO, Vec2::new(800.0, 600.0));

        let mut schedule = translation_schedule();
        write_cursor_moved(&mut world, window, Vec2::new(100.0, 100.0));
        write_mouse_button(&mut world, window, ButtonState::Pressed);
        schedule.run(&mut world);
        world
            .resource_mut::<Messages<WindowFocused>>()
            .write(WindowFocused {
                window,
                focused: false,
            });
        write_mouse_button(&mut world, window, ButtonState::Released);
        schedule.run(&mut world);

        assert!(
            world
                .resource_mut::<Messages<ViewportLeftClick>>()
                .drain()
                .next()
                .is_none(),
            "focus loss must conservatively cancel the in-progress click"
        );
        assert!(
            world
                .resource::<ViewportPointer>()
                .physical_position()
                .is_none()
        );
    }

    #[test]
    fn translate_system_processes_mixed_wheel_units_per_event() {
        use crate::interaction::{PIXELS_PER_WHEEL_STEP, ZOOM_FACTOR_PER_WHEEL_STEP};

        let mut world = input_test_world();
        let window = spawn_primary_window(&mut world);
        world
            .resource_mut::<ViewportRect>()
            .set_physical_rect(Vec2::ZERO, Vec2::new(800.0, 600.0));
        let initial_distance = world.resource::<ViewportState>().camera_rig().distance();

        write_cursor_moved(&mut world, window, Vec2::new(100.0, 100.0));
        {
            let mut wheel_messages = world.resource_mut::<Messages<MouseWheel>>();
            wheel_messages.write(MouseWheel {
                unit: BevyMouseScrollUnit::Line,
                x: 0.0,
                y: 1.0,
                window,
            });
            wheel_messages.write(MouseWheel {
                unit: BevyMouseScrollUnit::Pixel,
                x: 0.0,
                y: PIXELS_PER_WHEEL_STEP * 2.0,
                window,
            });
        }

        let mut schedule = translation_schedule();
        schedule.run(&mut world);

        let expected = initial_distance / ZOOM_FACTOR_PER_WHEEL_STEP.powf(3.0);
        let actual = world.resource::<ViewportState>().camera_rig().distance();
        assert!(
            (actual - expected).abs() < 1.0e-5,
            "one line step plus {PIXELS_PER_WHEEL_STEP}×2 pixel deltas must normalize to three wheel steps: expected {expected}, got {actual}"
        );
    }

    #[test]
    fn sync_viewport_render_rect_system_is_valid_and_writes_camera_viewport() {
        let mut world = World::new();
        world.init_resource::<ViewportRect>();
        world
            .resource_mut::<ViewportRect>()
            .set_physical_rect(Vec2::new(10.0, 20.0), Vec2::new(410.0, 320.0));
        let camera = world.spawn((Camera::default(), ViewportCamera)).id();

        let mut schedule = Schedule::default();
        schedule.add_systems(sync_viewport_render_rect_system);
        schedule.run(&mut world);

        let viewport = world
            .get::<Camera>(camera)
            .and_then(|camera| camera.viewport.clone())
            .expect("system writes a render viewport");
        assert_eq!(viewport.physical_position, UVec2::new(10, 20));
        assert_eq!(viewport.physical_size, UVec2::new(400, 300));
    }
}
