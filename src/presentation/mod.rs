//! Rendering, panels, inspectors, menus and display preferences.
//!
//! The currently implemented pieces are UI-independent form logic and viewport
//! geometry/picking mathematics. Bevy/egui shell integration owns entities,
//! meshes, panels and event translation.

pub mod add_atom;
pub mod backend_feedback;
pub mod bond_color;
pub mod control_bar;
pub mod geometry;
pub mod inspector;
pub mod menu;
pub mod periodic_table;
pub mod picking_bridge;
pub mod placement_overlap;
pub mod scene_render;
pub mod settings_ui;
pub mod ui_common;
pub mod viewport_input;
pub mod viewport_state;
