//! Pure keyboard-driven viewport aim state.
//!
//! The state machine in this module represents an arbitrary two-dimensional aim
//! position in **physical pixels**.  Positions use the same absolute coordinate
//! space chosen by integration for viewport pointer input and picking—normally
//! primary-window physical pixels—with positive X rightward and positive Y
//! downward.  The model does not convert logical pixels, subtract viewport
//! origins, project camera rays, render a cursor/crosshair, or inspect Bevy,
//! egui, windows, or keyboard devices.
//!
//! Shell/integration code remains responsible for all product routing and key
//! decisions: which key activates aim, which keys nudge it, key-repeat behavior,
//! UI keyboard capture, whether confirm means picking or atom placement, and
//! whether aim should deactivate after a confirmation.  This module only
//! provides deterministic state transitions and confirm events that integration
//! can map to picking or placement.
//!
//! # Movement semantics
//!
//! Absolute moves use explicit physical-pixel positions.  Nudges use the exact
//! `f32` formula
//!
//! ```text
//! displacement = scaled_direction * speed_pixels_per_second * delta_seconds
//! ```
//!
//! Positive direction Y moves downward.  Direction vectors longer than one are
//! normalized so digital diagonal movement is not faster by `sqrt(2)`;
//! directions with length at most one retain their magnitude so integration may
//! use analog input.  Opposing-key cancellation is deliberately *not* performed
//! here because the model does not know key bindings.  There is no hidden frame
//! cap: every finite non-negative `delta_seconds` is used exactly as supplied,
//! and integration may apply its own documented cap before calling if desired.
//!
//! Bounds are inclusive continuous rectangles.  With
//! [`BoundaryPolicy::Clamp`], each axis is clamped independently and successful
//! events report whether the requested position merely touched a boundary or
//! was actually clamped.  With [`BoundaryPolicy::Reject`], an activation or
//! user-initiated move whose final position is outside the bounds is rejected
//! as a whole and the existing position remains unchanged.  Administrative
//! bounds updates (for example viewport resize) always clamp an active position
//! so the state invariant is preserved; integration that prefers cancellation
//! can cancel before applying the new bounds.
//!
//! Confirming emits [`AimEvent::ConfirmRequested`] but intentionally does not
//! deactivate aim.  That leaves one-shot versus repeated-confirm behavior as a
//! shell product decision.

use std::fmt;

/// Continuous two-dimensional position in physical pixels.
///
/// The coordinates are absolute in whatever coordinate space integration uses
/// for viewport picking; no viewport-origin or logical/physical conversion is
/// performed by this module.  Positive X is rightward and positive Y downward.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PhysicalPosition {
    /// Horizontal physical-pixel coordinate.
    pub x: f32,
    /// Vertical physical-pixel coordinate, positive downward.
    pub y: f32,
}

impl PhysicalPosition {
    /// Creates a physical-pixel position.
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    /// Whether both coordinates are finite.
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
}

/// Unitless direction input for a keyboard or analog nudge.
///
/// Positive X is rightward and positive Y downward.  Digital shell code will
/// normally use components in `{-1, 0, 1}` after canceling opposing keys, but
/// this model does not require or know that mapping.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AimDirection {
    /// Horizontal direction component.
    pub x: f32,
    /// Vertical direction component.
    pub y: f32,
}

impl AimDirection {
    /// Creates a direction input.
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    /// Whether both components are finite.
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    fn length(self) -> f32 {
        self.x.hypot(self.y)
    }
}

/// Error produced when constructing invalid aim bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AimBoundsError {
    /// A corner contained NaN or infinity.
    NonFinite,
    /// The minimum coordinate was greater than the corresponding maximum.
    Inverted,
    /// Width or height was zero.  Aim bounds must have positive area.
    Empty,
}

impl fmt::Display for AimBoundsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => write!(formatter, "aim bounds contain a non-finite coordinate"),
            Self::Inverted => write!(formatter, "aim bounds minimum exceeds maximum"),
            Self::Empty => write!(formatter, "aim bounds must have positive width and height"),
        }
    }
}

impl std::error::Error for AimBoundsError {}

/// Validated inclusive rectangular bounds for an aim position.
///
/// Both minimum and maximum edges are valid aim positions.  These are
/// continuous crosshair bounds, not half-open rasterized pixel rectangles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AimBounds {
    min: PhysicalPosition,
    max: PhysicalPosition,
}

impl AimBounds {
    /// Creates inclusive bounds.  Width and height must both be positive and
    /// all coordinates finite.
    pub fn new(min: PhysicalPosition, max: PhysicalPosition) -> Result<Self, AimBoundsError> {
        if !min.is_finite() || !max.is_finite() {
            return Err(AimBoundsError::NonFinite);
        }
        if min.x > max.x || min.y > max.y {
            return Err(AimBoundsError::Inverted);
        }
        if min.x == max.x || min.y == max.y {
            return Err(AimBoundsError::Empty);
        }
        Ok(Self { min, max })
    }

    /// Inclusive minimum corner.
    pub const fn min(self) -> PhysicalPosition {
        self.min
    }

    /// Inclusive maximum corner.
    pub const fn max(self) -> PhysicalPosition {
        self.max
    }

    /// Positive width in physical pixels.
    pub fn width(self) -> f32 {
        self.max.x - self.min.x
    }

    /// Positive height in physical pixels.
    pub fn height(self) -> f32 {
        self.max.y - self.min.y
    }

    /// Continuous center position, useful as an integration-chosen activation
    /// position.
    pub fn center(self) -> PhysicalPosition {
        PhysicalPosition::new(
            self.min.x * 0.5 + self.max.x * 0.5,
            self.min.y * 0.5 + self.max.y * 0.5,
        )
    }

    /// Whether a finite position is inside the inclusive rectangle.
    pub fn contains(self, position: PhysicalPosition) -> bool {
        position.is_finite()
            && position.x >= self.min.x
            && position.x <= self.max.x
            && position.y >= self.min.y
            && position.y <= self.max.y
    }

    /// Clamps each axis independently to the inclusive rectangle.
    pub fn clamp(self, position: PhysicalPosition) -> PhysicalPosition {
        PhysicalPosition::new(
            clamp_axis(position.x, self.min.x, self.max.x),
            clamp_axis(position.y, self.min.y, self.max.y),
        )
    }
}

fn clamp_axis(value: f32, minimum: f32, maximum: f32) -> f32 {
    if value < minimum {
        minimum
    } else if value > maximum {
        maximum
    } else {
        value
    }
}

/// Inclusive edges touched by a final aim position.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct BoundaryContact {
    /// Position lies on the minimum-X edge.
    pub left: bool,
    /// Position lies on the maximum-X edge.
    pub right: bool,
    /// Position lies on the minimum-Y edge.
    pub top: bool,
    /// Position lies on the maximum-Y edge.
    pub bottom: bool,
}

impl BoundaryContact {
    /// No boundary edge is touched.
    pub const NONE: Self = Self {
        left: false,
        right: false,
        top: false,
        bottom: false,
    };

    /// Computes exact inclusive-edge contact for a position.
    pub fn for_position(position: PhysicalPosition, bounds: AimBounds) -> Self {
        Self {
            left: position.x == bounds.min().x,
            right: position.x == bounds.max().x,
            top: position.y == bounds.min().y,
            bottom: position.y == bounds.max().y,
        }
    }

    /// Whether any edge is touched.
    pub const fn any(self) -> bool {
        self.left || self.right || self.top || self.bottom
    }

    /// Whether a horizontal-coordinate boundary (left or right) is touched.
    pub const fn horizontal(self) -> bool {
        self.left || self.right
    }

    /// Whether a vertical-coordinate boundary (top or bottom) is touched.
    pub const fn vertical(self) -> bool {
        self.top || self.bottom
    }
}

/// Boundary result of a successful activation or movement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BoundaryOutcome {
    /// Final position is strictly inside the bounds.
    Inside,
    /// Requested position was already valid and final position exactly touches
    /// at least one inclusive edge without requiring clamping.
    AtBoundary(BoundaryContact),
    /// Requested position was outside and at least one axis was clamped.  The
    /// contact describes the final clamped position.
    Clamped(BoundaryContact),
}

impl BoundaryOutcome {
    /// Whether the requested position was changed by clamping.
    pub const fn is_clamped(self) -> bool {
        matches!(self, Self::Clamped(_))
    }

    /// Boundary contact, if the final position touches an edge.
    pub const fn contact(self) -> Option<BoundaryContact> {
        match self {
            Self::Inside => None,
            Self::AtBoundary(contact) | Self::Clamped(contact) => Some(contact),
        }
    }
}

/// Policy for positions outside the inclusive viewport bounds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum BoundaryPolicy {
    /// Clamp each axis independently.  This is the default.
    #[default]
    Clamp,
    /// Reject the entire activation or user-initiated movement when its final
    /// requested position is outside the bounds.  The pre-move aim position is
    /// retained even if one axis was still inside.
    Reject,
}

/// Reason an aim input was rejected without changing state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AimRejection {
    /// Requested position contained NaN or infinity.
    NonFinitePosition,
    /// Requested final position was outside the bounds while
    /// [`BoundaryPolicy::Reject`] was active.
    OutsideBounds,
    /// Nudge direction contained NaN or infinity, or its length could not be
    /// represented finite.
    NonFiniteDirection,
    /// Speed was negative, NaN, or infinite.  Zero is valid and produces a
    /// no-op.
    InvalidSpeed,
    /// Frame duration was negative, NaN, or infinite.  Zero is valid and
    /// produces a no-op.
    InvalidDeltaSeconds,
    /// Finite inputs produced non-finite displacement or position through
    /// floating-point overflow.
    NonFiniteMovement,
}

impl fmt::Display for AimRejection {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinitePosition => write!(formatter, "aim position is not finite"),
            Self::OutsideBounds => write!(formatter, "aim position is outside the viewport bounds"),
            Self::NonFiniteDirection => write!(formatter, "aim direction is not finite"),
            Self::InvalidSpeed => write!(formatter, "aim speed must be finite and non-negative"),
            Self::InvalidDeltaSeconds => {
                write!(
                    formatter,
                    "aim frame duration must be finite and non-negative"
                )
            }
            Self::NonFiniteMovement => {
                write!(formatter, "aim movement produced a non-finite position")
            }
        }
    }
}

impl std::error::Error for AimRejection {}

/// Cause of a successful position update.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AimMoveSource {
    /// Caller supplied an absolute physical-pixel position.
    Absolute,
    /// Position changed because of a speed/dt keyboard or analog nudge.
    Nudge,
    /// Position was administratively clamped after the bounds changed.
    BoundsChange,
}

/// Successful event emitted by the keyboard aim state machine.
///
/// Rejected inputs are returned as [`AimRejection`] errors rather than events.
/// Inactive movement/confirmation/cancellation and repeated activation are
/// no-ops returning `Ok(None)` or `None` as documented by each method.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AimEvent {
    /// Aim transitioned from inactive to active.
    Activated {
        /// Position requested by the caller before boundary handling.
        requested: PhysicalPosition,
        /// Active position after boundary handling.
        position: PhysicalPosition,
        /// Boundary result of activation.
        boundary: BoundaryOutcome,
    },
    /// Active aim position changed or was re-applied.
    Moved {
        /// What caused the movement.
        source: AimMoveSource,
        /// Position before the move.
        previous: PhysicalPosition,
        /// Position requested before boundary handling.
        requested: PhysicalPosition,
        /// Position after boundary handling.
        position: PhysicalPosition,
        /// Boundary result of the final position.
        boundary: BoundaryOutcome,
    },
    /// User confirmed the current aim.  Integration may map this to analytic
    /// picking, atom placement, or another operation.  Aim remains active.
    ConfirmRequested {
        /// Confirmed active position.
        position: PhysicalPosition,
    },
    /// Aim was programmatically deactivated without a cancellation meaning.
    Deactivated {
        /// Position at deactivation time.
        position: PhysicalPosition,
    },
    /// User cancelled aim.
    Cancelled {
        /// Position at cancellation time.
        position: PhysicalPosition,
    },
}

/// Stateful, backend-independent keyboard aim model.
///
/// While active, the stored position is always finite and inside the inclusive
/// bounds.  Movement methods return `Ok(None)` while inactive; they do not
/// validate or reinterpret input for a mode that is not active.  Calling
/// [`Self::activate`] while already active is also a no-op.  Use
/// [`Self::move_to`] for deliberate repositioning.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyboardAim {
    bounds: AimBounds,
    boundary_policy: BoundaryPolicy,
    active_position: Option<PhysicalPosition>,
}

impl KeyboardAim {
    /// Creates an inactive aim model with validated bounds and a boundary
    /// policy.
    pub const fn new(bounds: AimBounds, boundary_policy: BoundaryPolicy) -> Self {
        Self {
            bounds,
            boundary_policy,
            active_position: None,
        }
    }

    /// Current inclusive bounds.
    pub const fn bounds(&self) -> AimBounds {
        self.bounds
    }

    /// Current boundary policy.
    pub const fn boundary_policy(&self) -> BoundaryPolicy {
        self.boundary_policy
    }

    /// Replaces the boundary policy.  Existing positions already satisfy the
    /// state invariant, so this does not move or deactivate aim.
    pub fn set_boundary_policy(&mut self, boundary_policy: BoundaryPolicy) {
        self.boundary_policy = boundary_policy;
    }

    /// Whether aim is active.
    pub const fn is_active(&self) -> bool {
        self.active_position.is_some()
    }

    /// Current active position, if any.
    pub const fn position(&self) -> Option<PhysicalPosition> {
        self.active_position
    }

    /// Replaces bounds, for example after viewport resize.
    ///
    /// If aim is active and now lies outside the new bounds, it is always
    /// clamped—even under [`BoundaryPolicy::Reject`]—so the active-position
    /// invariant is preserved.  The emitted movement has
    /// [`AimMoveSource::BoundsChange`].  No event is emitted when the bounds do
    /// not change, aim is inactive, or the active position remains valid.
    pub fn set_bounds(&mut self, bounds: AimBounds) -> Option<AimEvent> {
        if self.bounds == bounds {
            return None;
        }
        self.bounds = bounds;

        let previous = self.active_position?;
        let position = bounds.clamp(previous);
        if position == previous {
            return None;
        }

        self.active_position = Some(position);
        Some(AimEvent::Moved {
            source: AimMoveSource::BoundsChange,
            previous,
            requested: previous,
            position,
            boundary: boundary_outcome(previous, position, bounds),
        })
    }

    /// Activates aim at a requested physical-pixel position.
    ///
    /// Repeated activation while already active is a no-op returning
    /// `Ok(None)`; it does not move the aim to the new position.  Under the
    /// clamp policy a finite position outside the bounds activates at the
    /// nearest clamped position.  Under the reject policy it returns
    /// [`AimRejection::OutsideBounds`] and remains inactive.
    pub fn activate(
        &mut self,
        requested: PhysicalPosition,
    ) -> Result<Option<AimEvent>, AimRejection> {
        if self.is_active() {
            return Ok(None);
        }

        let position = self.admit_position(requested)?;
        self.active_position = Some(position);
        Ok(Some(AimEvent::Activated {
            requested,
            position,
            boundary: boundary_outcome(requested, position, self.bounds),
        }))
    }

    /// Programmatically deactivates aim without assigning cancellation meaning.
    /// Returns `None` when already inactive.
    pub fn deactivate(&mut self) -> Option<AimEvent> {
        self.active_position
            .take()
            .map(|position| AimEvent::Deactivated { position })
    }

    /// Cancels aim as an explicit user abort.  The distinct event lets
    /// integration distinguish cancellation from programmatic deactivation.
    /// Returns `None` when already inactive.
    pub fn cancel(&mut self) -> Option<AimEvent> {
        self.active_position
            .take()
            .map(|position| AimEvent::Cancelled { position })
    }

    /// Emits a confirmation for the current position without changing active
    /// state.  Returns `None` while inactive.
    ///
    /// Integration chooses whether this means picking, placement, or another
    /// operation and whether to call [`Self::deactivate`] or [`Self::cancel`]
    /// afterwards.
    pub fn confirm(&self) -> Option<AimEvent> {
        self.active_position
            .map(|position| AimEvent::ConfirmRequested { position })
    }

    /// Moves active aim to an absolute physical-pixel position.
    ///
    /// Returns `Ok(None)` while inactive.  Every valid move while active emits
    /// a [`AimEvent::Moved`], even when the final position equals the previous
    /// position; this makes event ordering explicit for renderers.  Boundary
    /// handling follows the configured policy.
    pub fn move_to(
        &mut self,
        requested: PhysicalPosition,
    ) -> Result<Option<AimEvent>, AimRejection> {
        if !self.is_active() {
            return Ok(None);
        }
        self.move_active_position(requested, AimMoveSource::Absolute)
    }

    /// Nudges active aim using explicit speed and frame duration.
    ///
    /// `speed_pixels_per_second` must be finite and non-negative.
    /// `delta_seconds` must be finite and non-negative and is used exactly; no
    /// hidden maximum frame time is imposed.  Zero direction, zero speed, or
    /// zero duration is a valid no-op returning `Ok(None)`.  Negative or
    /// non-finite values are rejected.  Direction vectors longer than one are
    /// normalized; shorter vectors retain their magnitude.
    ///
    /// Returns `Ok(None)` while inactive.  Otherwise a non-zero valid nudge
    /// emits [`AimEvent::Moved`] after clamping, or leaves state unchanged and
    /// returns [`AimRejection::OutsideBounds`] under the reject policy.
    pub fn nudge(
        &mut self,
        direction: AimDirection,
        delta_seconds: f32,
        speed_pixels_per_second: f32,
    ) -> Result<Option<AimEvent>, AimRejection> {
        if !self.is_active() {
            return Ok(None);
        }
        if !direction.is_finite() {
            return Err(AimRejection::NonFiniteDirection);
        }
        if !delta_seconds.is_finite() || delta_seconds < 0.0 {
            return Err(AimRejection::InvalidDeltaSeconds);
        }
        if !speed_pixels_per_second.is_finite() || speed_pixels_per_second < 0.0 {
            return Err(AimRejection::InvalidSpeed);
        }

        let length = direction.length();
        if !length.is_finite() {
            return Err(AimRejection::NonFiniteDirection);
        }
        if length == 0.0 || delta_seconds == 0.0 || speed_pixels_per_second == 0.0 {
            return Ok(None);
        }

        let scale = if length > 1.0 { 1.0 / length } else { 1.0 };
        let distance = speed_pixels_per_second * delta_seconds;
        let delta_x = direction.x * scale * distance;
        let delta_y = direction.y * scale * distance;
        if !delta_x.is_finite() || !delta_y.is_finite() {
            return Err(AimRejection::NonFiniteMovement);
        }

        let previous = self
            .active_position
            .expect("active state was checked before nudge validation");
        let requested = PhysicalPosition::new(previous.x + delta_x, previous.y + delta_y);
        if !requested.is_finite() {
            return Err(AimRejection::NonFiniteMovement);
        }

        self.move_active_position(requested, AimMoveSource::Nudge)
    }

    fn admit_position(
        &self,
        requested: PhysicalPosition,
    ) -> Result<PhysicalPosition, AimRejection> {
        if !requested.is_finite() {
            return Err(AimRejection::NonFinitePosition);
        }

        match self.boundary_policy {
            BoundaryPolicy::Clamp => Ok(self.bounds.clamp(requested)),
            BoundaryPolicy::Reject if self.bounds.contains(requested) => Ok(requested),
            BoundaryPolicy::Reject => Err(AimRejection::OutsideBounds),
        }
    }

    fn move_active_position(
        &mut self,
        requested: PhysicalPosition,
        source: AimMoveSource,
    ) -> Result<Option<AimEvent>, AimRejection> {
        let Some(previous) = self.active_position else {
            return Ok(None);
        };
        let position = self.admit_position(requested)?;
        self.active_position = Some(position);

        Ok(Some(AimEvent::Moved {
            source,
            previous,
            requested,
            position,
            boundary: boundary_outcome(requested, position, self.bounds),
        }))
    }
}

fn boundary_outcome(
    requested: PhysicalPosition,
    position: PhysicalPosition,
    bounds: AimBounds,
) -> BoundaryOutcome {
    let contact = BoundaryContact::for_position(position, bounds);
    if requested != position {
        BoundaryOutcome::Clamped(contact)
    } else if contact.any() {
        BoundaryOutcome::AtBoundary(contact)
    } else {
        BoundaryOutcome::Inside
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pos(x: f32, y: f32) -> PhysicalPosition {
        PhysicalPosition::new(x, y)
    }

    fn bounds() -> AimBounds {
        AimBounds::new(pos(10.0, 20.0), pos(110.0, 80.0)).expect("valid test bounds")
    }

    fn active_aim() -> KeyboardAim {
        let mut aim = KeyboardAim::new(bounds(), BoundaryPolicy::Clamp);
        aim.activate(pos(60.0, 50.0))
            .expect("activation inside bounds should succeed");
        aim
    }

    fn contact(left: bool, right: bool, top: bool, bottom: bool) -> BoundaryContact {
        BoundaryContact {
            left,
            right,
            top,
            bottom,
        }
    }

    #[test]
    fn bounds_validation_rejects_nonfinite_inverted_and_empty_rectangles() {
        assert_eq!(
            AimBounds::new(pos(f32::NAN, 0.0), pos(1.0, 1.0)),
            Err(AimBoundsError::NonFinite)
        );
        assert_eq!(
            AimBounds::new(pos(0.0, 0.0), pos(0.0, f32::INFINITY)),
            Err(AimBoundsError::NonFinite)
        );
        assert_eq!(
            AimBounds::new(pos(2.0, 0.0), pos(1.0, 1.0)),
            Err(AimBoundsError::Inverted)
        );
        assert_eq!(
            AimBounds::new(pos(0.0, 0.0), pos(0.0, 1.0)),
            Err(AimBoundsError::Empty)
        );
        assert_eq!(
            AimBounds::new(pos(0.0, 0.0), pos(1.0, 0.0)),
            Err(AimBoundsError::Empty)
        );
    }

    #[test]
    fn bounds_report_size_center_containment_and_inclusive_edges() {
        let bounds = bounds();

        assert_eq!(bounds.width(), 100.0);
        assert_eq!(bounds.height(), 60.0);
        assert_eq!(bounds.center(), pos(60.0, 50.0));
        assert!(bounds.contains(pos(10.0, 20.0)));
        assert!(bounds.contains(pos(110.0, 80.0)));
        assert!(!bounds.contains(pos(110.1, 80.0)));
    }

    #[test]
    fn activation_inside_bounds_emits_inside_activation() {
        let mut aim = KeyboardAim::new(bounds(), BoundaryPolicy::Clamp);

        let event = aim
            .activate(pos(40.0, 30.0))
            .expect("inside activation should not be rejected")
            .expect("activation should emit an event");

        assert_eq!(
            event,
            AimEvent::Activated {
                requested: pos(40.0, 30.0),
                position: pos(40.0, 30.0),
                boundary: BoundaryOutcome::Inside,
            }
        );
        assert!(aim.is_active());
        assert_eq!(aim.position(), Some(pos(40.0, 30.0)));
    }

    #[test]
    fn activation_exactly_on_inclusive_edge_reports_boundary_without_clamping() {
        let mut aim = KeyboardAim::new(bounds(), BoundaryPolicy::Clamp);

        let event = aim
            .activate(pos(10.0, 50.0))
            .expect("edge activation should be valid")
            .expect("activation should emit an event");

        assert_eq!(
            event,
            AimEvent::Activated {
                requested: pos(10.0, 50.0),
                position: pos(10.0, 50.0),
                boundary: BoundaryOutcome::AtBoundary(contact(true, false, false, false)),
            }
        );
    }

    #[test]
    fn clamp_policy_activation_clamps_each_axis_independently() {
        let mut aim = KeyboardAim::new(bounds(), BoundaryPolicy::Clamp);

        let event = aim
            .activate(pos(0.0, 100.0))
            .expect("clamp activation should succeed")
            .expect("activation should emit an event");

        assert_eq!(
            event,
            AimEvent::Activated {
                requested: pos(0.0, 100.0),
                position: pos(10.0, 80.0),
                boundary: BoundaryOutcome::Clamped(contact(true, false, false, true)),
            }
        );
        assert_eq!(aim.position(), Some(pos(10.0, 80.0)));
    }

    #[test]
    fn reject_policy_activation_outside_bounds_is_rejected_without_activation() {
        let mut aim = KeyboardAim::new(bounds(), BoundaryPolicy::Reject);

        let result = aim.activate(pos(120.0, 50.0));

        assert_eq!(result, Err(AimRejection::OutsideBounds));
        assert!(!aim.is_active());
        assert_eq!(aim.position(), None);
    }

    #[test]
    fn nonfinite_activation_is_rejected() {
        let mut aim = KeyboardAim::new(bounds(), BoundaryPolicy::Clamp);

        assert_eq!(
            aim.activate(pos(f32::NAN, 50.0)),
            Err(AimRejection::NonFinitePosition)
        );
        assert!(!aim.is_active());
    }

    #[test]
    fn repeated_activation_is_noop_and_does_not_reposition() {
        let mut aim = active_aim();

        let result = aim.activate(pos(20.0, 30.0));

        assert_eq!(result, Ok(None));
        assert_eq!(aim.position(), Some(pos(60.0, 50.0)));
    }

    #[test]
    fn absolute_move_inside_bounds_emits_absolute_move_event() {
        let mut aim = active_aim();

        let event = aim
            .move_to(pos(70.0, 60.0))
            .expect("inside move should not be rejected")
            .expect("move should emit an event");

        assert_eq!(
            event,
            AimEvent::Moved {
                source: AimMoveSource::Absolute,
                previous: pos(60.0, 50.0),
                requested: pos(70.0, 60.0),
                position: pos(70.0, 60.0),
                boundary: BoundaryOutcome::Inside,
            }
        );
        assert_eq!(aim.position(), Some(pos(70.0, 60.0)));
    }

    #[test]
    fn absolute_move_clamps_outside_position_and_reports_contacted_edges() {
        let mut aim = active_aim();

        let event = aim
            .move_to(pos(200.0, 0.0))
            .expect("clamp move should succeed")
            .expect("move should emit an event");

        assert_eq!(
            event,
            AimEvent::Moved {
                source: AimMoveSource::Absolute,
                previous: pos(60.0, 50.0),
                requested: pos(200.0, 0.0),
                position: pos(110.0, 20.0),
                boundary: BoundaryOutcome::Clamped(contact(false, true, true, false)),
            }
        );
        assert_eq!(aim.position(), Some(pos(110.0, 20.0)));
    }

    #[test]
    fn absolute_move_exactly_to_edge_reports_at_boundary_not_clamped() {
        let mut aim = active_aim();

        let event = aim
            .move_to(pos(110.0, 80.0))
            .expect("edge move should succeed")
            .expect("move should emit an event");

        assert_eq!(
            event,
            AimEvent::Moved {
                source: AimMoveSource::Absolute,
                previous: pos(60.0, 50.0),
                requested: pos(110.0, 80.0),
                position: pos(110.0, 80.0),
                boundary: BoundaryOutcome::AtBoundary(contact(false, true, false, true)),
            }
        );
    }

    #[test]
    fn reject_policy_rejects_entire_absolute_move_without_partial_motion() {
        let mut aim = KeyboardAim::new(bounds(), BoundaryPolicy::Reject);
        aim.activate(pos(100.0, 50.0))
            .expect("inside activation should succeed");

        let result = aim.move_to(pos(120.0, 60.0));

        assert_eq!(result, Err(AimRejection::OutsideBounds));
        assert_eq!(aim.position(), Some(pos(100.0, 50.0)));
    }

    #[test]
    fn nonfinite_absolute_move_is_rejected_and_position_is_unchanged() {
        let mut aim = active_aim();

        assert_eq!(
            aim.move_to(pos(60.0, f32::NEG_INFINITY)),
            Err(AimRejection::NonFinitePosition)
        );
        assert_eq!(aim.position(), Some(pos(60.0, 50.0)));
    }

    #[test]
    fn movement_inputs_are_ignored_while_inactive_even_if_invalid() {
        let mut aim = KeyboardAim::new(bounds(), BoundaryPolicy::Clamp);

        assert_eq!(aim.move_to(pos(f32::NAN, 0.0)), Ok(None));
        assert_eq!(
            aim.nudge(AimDirection::new(f32::NAN, 0.0), -1.0, -1.0),
            Ok(None)
        );
        assert_eq!(aim.position(), None);
    }

    #[test]
    fn nudge_uses_exact_speed_times_dt_and_positive_y_downward() {
        let mut aim = active_aim();

        aim.nudge(AimDirection::new(1.0, 0.0), 0.5, 100.0)
            .expect("horizontal nudge should succeed");
        assert_eq!(aim.position(), Some(pos(110.0, 50.0)));

        aim.nudge(AimDirection::new(0.0, 1.0), 0.2, 50.0)
            .expect("vertical nudge should succeed");
        assert_eq!(aim.position(), Some(pos(110.0, 60.0)));
    }

    #[test]
    fn diagonal_direction_longer_than_one_is_normalized() {
        let mut aim = active_aim();

        aim.nudge(AimDirection::new(1.0, 1.0), 0.5, 50.0)
            .expect("diagonal nudge should succeed");

        let position = aim.position().expect("aim remains active");
        let expected_axis_delta = 25.0 / (2.0_f32).sqrt();
        assert!((position.x - (60.0 + expected_axis_delta)).abs() < 0.001);
        assert!((position.y - (50.0 + expected_axis_delta)).abs() < 0.001);
    }

    #[test]
    fn long_cardinal_direction_is_normalized_but_subunit_magnitude_is_preserved() {
        let mut long = active_aim();
        long.nudge(AimDirection::new(2.0, 0.0), 1.0, 100.0)
            .expect("long direction should be valid");
        // Length 2 normalizes to length 1; it does not double the speed.  The
        // movement clamps at the right edge in these bounds, so use a smaller
        // time step for the exact comparison in a fresh state below.
        assert_eq!(long.position(), Some(pos(110.0, 50.0)));

        let mut normalized = active_aim();
        normalized
            .nudge(AimDirection::new(2.0, 0.0), 0.25, 100.0)
            .expect("normalized cardinal nudge should succeed");
        assert_eq!(normalized.position(), Some(pos(85.0, 50.0)));

        let mut analog = active_aim();
        analog
            .nudge(AimDirection::new(0.5, 0.0), 1.0, 100.0)
            .expect("subunit direction should remain analog");
        assert_eq!(analog.position(), Some(pos(110.0, 50.0)));

        let mut analog_unclamped = active_aim();
        analog_unclamped
            .nudge(AimDirection::new(0.5, 0.0), 0.5, 100.0)
            .expect("subunit direction should remain analog");
        assert_eq!(analog_unclamped.position(), Some(pos(85.0, 50.0)));
    }

    #[test]
    fn zero_direction_speed_or_dt_are_valid_noops() {
        let mut aim = active_aim();

        assert_eq!(aim.nudge(AimDirection::new(0.0, 0.0), 1.0, 100.0), Ok(None));
        assert_eq!(aim.nudge(AimDirection::new(1.0, 0.0), 0.0, 100.0), Ok(None));
        assert_eq!(aim.nudge(AimDirection::new(1.0, 0.0), 1.0, 0.0), Ok(None));
        assert_eq!(aim.position(), Some(pos(60.0, 50.0)));
    }

    #[test]
    fn invalid_nudge_direction_speed_or_dt_are_rejected() {
        let mut aim = active_aim();

        assert_eq!(
            aim.nudge(AimDirection::new(f32::NAN, 0.0), 1.0, 100.0),
            Err(AimRejection::NonFiniteDirection)
        );
        assert_eq!(
            aim.nudge(AimDirection::new(1.0, 0.0), -0.1, 100.0),
            Err(AimRejection::InvalidDeltaSeconds)
        );
        assert_eq!(
            aim.nudge(AimDirection::new(1.0, 0.0), f32::NAN, 100.0),
            Err(AimRejection::InvalidDeltaSeconds)
        );
        assert_eq!(
            aim.nudge(AimDirection::new(1.0, 0.0), 1.0, -1.0),
            Err(AimRejection::InvalidSpeed)
        );
        assert_eq!(
            aim.nudge(AimDirection::new(1.0, 0.0), 1.0, f32::INFINITY),
            Err(AimRejection::InvalidSpeed)
        );
        assert_eq!(aim.position(), Some(pos(60.0, 50.0)));
    }

    #[test]
    fn overflowing_nudge_is_rejected_as_nonfinite_movement() {
        let mut aim = active_aim();

        let result = aim.nudge(AimDirection::new(1.0, 0.0), 2.0, f32::MAX);

        assert_eq!(result, Err(AimRejection::NonFiniteMovement));
        assert_eq!(aim.position(), Some(pos(60.0, 50.0)));
    }

    #[test]
    fn nudge_clamps_at_boundary_under_clamp_policy() {
        let mut aim = active_aim();

        let event = aim
            .nudge(AimDirection::new(1.0, -1.0), 1.0, 100.0)
            .expect("clamped nudge should succeed")
            .expect("nudge should emit an event");

        let AimEvent::Moved {
            source,
            previous,
            position,
            boundary,
            ..
        } = event
        else {
            panic!("expected move event, got {event:?}");
        };
        assert_eq!(source, AimMoveSource::Nudge);
        assert_eq!(previous, pos(60.0, 50.0));
        assert_eq!(position, pos(110.0, 20.0));
        assert_eq!(
            boundary,
            BoundaryOutcome::Clamped(contact(false, true, true, false))
        );
    }

    #[test]
    fn nudge_crossing_bounds_is_rejected_without_partial_motion_under_reject_policy() {
        let mut aim = KeyboardAim::new(bounds(), BoundaryPolicy::Reject);
        aim.activate(pos(100.0, 50.0))
            .expect("inside activation should succeed");

        let result = aim.nudge(AimDirection::new(1.0, 0.0), 0.2, 100.0);

        assert_eq!(result, Err(AimRejection::OutsideBounds));
        assert_eq!(aim.position(), Some(pos(100.0, 50.0)));
    }

    #[test]
    fn confirm_emits_position_and_remains_active() {
        let mut aim = active_aim();
        aim.move_to(pos(75.0, 65.0)).expect("move should succeed");

        let event = aim.confirm().expect("active aim should confirm");

        assert_eq!(
            event,
            AimEvent::ConfirmRequested {
                position: pos(75.0, 65.0)
            }
        );
        assert!(aim.is_active());
        assert_eq!(aim.position(), Some(pos(75.0, 65.0)));
    }

    #[test]
    fn confirm_cancel_and_deactivate_are_none_while_inactive() {
        let mut aim = KeyboardAim::new(bounds(), BoundaryPolicy::Clamp);

        assert_eq!(aim.confirm(), None);
        assert_eq!(aim.cancel(), None);
        assert_eq!(aim.deactivate(), None);
    }

    #[test]
    fn cancel_deactivates_with_distinct_cancel_event() {
        let mut aim = active_aim();

        let event = aim.cancel().expect("active aim should cancel");

        assert_eq!(
            event,
            AimEvent::Cancelled {
                position: pos(60.0, 50.0)
            }
        );
        assert!(!aim.is_active());
        assert_eq!(aim.position(), None);
    }

    #[test]
    fn programmatic_deactivate_has_distinct_event_from_cancel() {
        let mut aim = active_aim();

        let event = aim.deactivate().expect("active aim should deactivate");

        assert_eq!(
            event,
            AimEvent::Deactivated {
                position: pos(60.0, 50.0)
            }
        );
        assert!(!aim.is_active());
    }

    #[test]
    fn bounds_update_clamps_active_position_even_under_reject_policy() {
        let mut aim = KeyboardAim::new(bounds(), BoundaryPolicy::Reject);
        aim.activate(pos(100.0, 70.0))
            .expect("inside activation should succeed");
        let smaller =
            AimBounds::new(pos(10.0, 20.0), pos(90.0, 60.0)).expect("smaller valid bounds");

        let event = aim
            .set_bounds(smaller)
            .expect("active position outside new bounds should be clamped");

        assert_eq!(
            event,
            AimEvent::Moved {
                source: AimMoveSource::BoundsChange,
                previous: pos(100.0, 70.0),
                requested: pos(100.0, 70.0),
                position: pos(90.0, 60.0),
                boundary: BoundaryOutcome::Clamped(contact(false, true, false, true)),
            }
        );
        assert_eq!(aim.bounds(), smaller);
        assert_eq!(aim.position(), Some(pos(90.0, 60.0)));
    }

    #[test]
    fn bounds_update_is_none_when_position_remains_inside_or_aim_inactive() {
        let mut inactive = KeyboardAim::new(bounds(), BoundaryPolicy::Clamp);
        let other = AimBounds::new(pos(0.0, 0.0), pos(200.0, 200.0)).expect("valid bounds");
        assert_eq!(inactive.set_bounds(other), None);

        let mut active = active_aim();
        assert_eq!(active.set_bounds(other), None);
        assert_eq!(active.position(), Some(pos(60.0, 50.0)));
    }

    #[test]
    fn identical_bounds_update_is_noop() {
        let mut aim = active_aim();

        assert_eq!(aim.set_bounds(bounds()), None);
        assert_eq!(aim.position(), Some(pos(60.0, 50.0)));
    }

    #[test]
    fn boundary_outcome_contact_helpers_are_explicit() {
        let clamped = BoundaryOutcome::Clamped(contact(false, true, true, false));

        assert!(clamped.is_clamped());
        assert_eq!(clamped.contact(), Some(contact(false, true, true, false)));
        assert!(contact(false, true, true, false).any());
        assert!(contact(false, true, true, false).horizontal());
        assert!(contact(false, true, true, false).vertical());
        assert!(!BoundaryContact::NONE.any());
    }
}
