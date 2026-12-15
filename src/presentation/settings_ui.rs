//! Hierarchical implementation-decision settings UI.
//!
//! These controls are **implementation-process controls**, not runtime chemistry
//! settings and not backend configuration. The scientific boundary is part of
//! the interface: checked means `skip`, unchecked means `ask`, and skipping
//! leaves dependent work blocked or unavailable instead of supplying a default.
//! In particular, no checkbox in this module selects xTB/tblite, PySCF, an
//! approximation, or permission to pass the implementation plan's backend hard
//! stop.
//!
//! The module adapts the pure reducer in `crate::settings` to egui. Pointer
//! activation, expansion, apply and reset are routed through
//! [`SettingsEvent`] transitions. Arrow keys are also routed through the pure
//! reducer. Space activation is intentionally collected as the focused egui
//! checkbox's click event (egui translates Space/Enter on focused clickable
//! widgets into clicks), then converted into [`SettingsEvent::ToggleNode`], so
//! it cannot double-toggle the model.

use std::collections::BTreeMap;

use bevy_egui::egui::{self, Color32, Id, Stroke, StrokeKind};

use crate::i18n::{tr, tr_args};
use crate::settings::{
    CheckboxState, DecisionNodeId, EffectiveBehavior, ImplementationDecisionSettingsDocument,
    ImplementationDecisionSettingsState, SettingsEvent, SettingsKey, accessibility_info,
    skip_blocks_dependent_work_explanation,
};

/// One visible row in the settings tree, with all text needed by both sighted
/// users and accessibility adapters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SettingsRowView {
    /// Exact hierarchy node.
    pub node: DecisionNodeId,
    /// Visual depth: root 0, group 1, leaf 2.
    pub depth: usize,
    /// Whether this node can expand/collapse and aggregate descendants.
    pub is_parent: bool,
    /// Current expansion state for parents; false for leaves.
    pub expanded: bool,
    /// Checked/unchecked/mixed aggregate state.
    pub checkbox_state: CheckboxState,
    /// Exact machine identifier.
    pub identifier: &'static str,
    /// Localized short label.
    pub label: String,
    /// Checkbox label including explicit state text, so mixed state is not
    /// communicated by the indeterminate mark alone.
    pub accessible_label: String,
    /// Localized state value text supplied by the backend-independent model.
    pub value_text: String,
    /// Current focus/state announcement supplied by the backend-independent model.
    pub announcement: String,
    /// Localized leaf decision subject, if this is a leaf.
    pub decision: Option<String>,
    /// Localized leaf-specific blocked-work consequence, if this is a leaf.
    pub skip_consequence: Option<String>,
}

impl SettingsRowView {
    /// Whether egui should draw the checkbox indeterminate mark.
    pub const fn indeterminate(&self) -> bool {
        matches!(self.checkbox_state, CheckboxState::Mixed)
    }

    /// Whether the box is logically checked. Mixed parents use false here and
    /// rely on the indeterminate mark plus visible/accessibility text.
    pub const fn checked(&self) -> bool {
        matches!(self.checkbox_state, CheckboxState::Checked)
    }
}

fn node_depth(node: DecisionNodeId) -> usize {
    match node {
        DecisionNodeId::Root => 0,
        DecisionNodeId::Group(_) => 1,
        DecisionNodeId::Leaf(_) => 2,
    }
}

/// Build row descriptors for currently visible nodes. Expansion affects only
/// visibility here; checkbox values come exclusively from the draft settings.
pub fn visible_row_views(state: &ImplementationDecisionSettingsState) -> Vec<SettingsRowView> {
    let expansion = state.expansion();
    state
        .visible_nodes()
        .into_iter()
        .map(|node| {
            let info = accessibility_info(state.draft(), node);
            let (decision, skip_consequence) = match node {
                DecisionNodeId::Leaf(leaf) => (
                    Some(leaf.spec().decision()),
                    Some(leaf.spec().skip_consequence()),
                ),
                _ => (None, None),
            };
            let args = crate::i18n_args!(
                "label" => info.label.clone(),
                "value-text" => info.value_text.clone(),
            );
            let accessible_label = tr_args("settings-ui-row-accessible-label", &args);
            SettingsRowView {
                node,
                depth: node_depth(node),
                is_parent: node.is_parent(),
                expanded: expansion.is_expanded(node),
                checkbox_state: info.state,
                identifier: info.identifier,
                label: info.label,
                accessible_label,
                value_text: info.value_text,
                announcement: info.announcement,
                decision,
                skip_consequence,
            }
        })
        .collect()
}

/// egui-local state that is not part of the serializable decision model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SettingsUiState {
    /// Most recent reducer/user-facing announcement. It is also rendered as
    /// visible text so announcements are not dependent on tooltip access.
    pub last_announcement: Option<String>,
    /// Whether the preview disclosure starts open.
    pub preview_open: bool,
    /// Request focus on the root row the first time the panel is shown.
    pub focus_on_open: bool,
    /// Last logical tree focus synchronized into egui focus.
    pub last_logical_focus: Option<DecisionNodeId>,
    /// Row that should receive focus after an expansion click.
    pub forced_focus_node: Option<DecisionNodeId>,
    /// Actual egui widget IDs observed in the previous/current frame. egui does
    /// not expose a supported way to overwrite a checkbox response ID, so the
    /// adapter remembers the IDs it rendered and uses them for keyboard-focus
    /// detection on the next frame.
    pub row_widget_ids: BTreeMap<DecisionNodeId, Id>,
}

impl Default for SettingsUiState {
    fn default() -> Self {
        Self {
            last_announcement: None,
            preview_open: true,
            focus_on_open: true,
            last_logical_focus: None,
            forced_focus_node: None,
            row_widget_ids: BTreeMap::new(),
        }
    }
}

/// Result of rendering one settings frame. The pure settings state has already
/// been mutated through its reducer for state transitions; these fields tell
/// integration code what happened and what persistence work remains external.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SettingsUiOutput {
    /// Announcements produced by reducer transitions or explicit restore.
    pub announcements: Vec<String>,
    /// Nodes toggled through pointer/keyboard activation.
    pub toggled_nodes: Vec<DecisionNodeId>,
    /// Parent nodes whose expansion changed. Expansion never changes values.
    pub expansion_changes: Vec<DecisionNodeId>,
    /// Whether the draft was applied this frame.
    pub applied: bool,
    /// Whether pending draft edits were discarded this frame.
    pub reset: bool,
    /// Canonical JSON for the **applied** settings, produced when the save
    /// control was activated. Writing this string is application/integration IO.
    pub save_snapshot_json: Option<String>,
    /// Serialization error while saving, if any.
    pub save_error: Option<String>,
    /// Whether a supplied snapshot successfully replaced the settings state.
    pub restored: bool,
    /// Restore parse/validation error, if any.
    pub restore_error: Option<String>,
}

fn record_announcement(
    ui_state: &mut SettingsUiState,
    output: &mut SettingsUiOutput,
    announcement: Option<String>,
) {
    if let Some(announcement) = announcement {
        ui_state.last_announcement = Some(announcement.clone());
        output.announcements.push(announcement);
    }
}

fn reduce_event(
    settings_state: &mut ImplementationDecisionSettingsState,
    ui_state: &mut SettingsUiState,
    output: &mut SettingsUiOutput,
    event: SettingsEvent,
) {
    let announcement = settings_state.reduce(event);
    match event {
        SettingsEvent::ToggleNode(node) => output.toggled_nodes.push(node),
        SettingsEvent::SetExpanded { node, .. } | SettingsEvent::ToggleExpanded(node) => {
            output.expansion_changes.push(node);
        }
        SettingsEvent::Apply => output.applied = true,
        SettingsEvent::ResetDraft => output.reset = true,
        _ => {}
    }
    record_announcement(ui_state, output, announcement);
}

fn process_tree_keyboard(
    ui: &egui::Ui,
    settings_state: &mut ImplementationDecisionSettingsState,
    ui_state: &mut SettingsUiState,
    output: &mut SettingsUiOutput,
) {
    let visible = settings_state.visible_nodes();
    let focused_ids = visible
        .iter()
        .filter_map(|node| ui_state.row_widget_ids.get(node).copied())
        .collect::<Vec<_>>();
    let tree_has_focus = focused_ids
        .iter()
        .any(|&id| ui.ctx().memory(|memory| memory.has_focus(id)));
    if !tree_has_focus {
        return;
    }

    // Space is deliberately absent here. egui translates Space/Enter on a
    // focused clickable checkbox into `Response::clicked()`, and the row code
    // routes that click to ToggleNode. Handling Space here too would toggle
    // twice. Arrow keys are not checkbox activation in egui, so the pure
    // reducer owns their tree-navigation semantics.
    let keys = [
        (egui::Key::ArrowDown, SettingsKey::ArrowDown),
        (egui::Key::ArrowUp, SettingsKey::ArrowUp),
        (egui::Key::ArrowRight, SettingsKey::ArrowRight),
        (egui::Key::ArrowLeft, SettingsKey::ArrowLeft),
    ];
    for (egui_key, settings_key) in keys {
        if ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui_key)) {
            reduce_event(
                settings_state,
                ui_state,
                output,
                SettingsEvent::KeyPressed(settings_key),
            );
        }
    }
}

/// Localized user-facing effective behavior label.
pub fn effective_behavior_text(behavior: EffectiveBehavior) -> String {
    match behavior {
        EffectiveBehavior::AskOwner => tr("settings-ui-effective-behavior-ask-owner"),
        EffectiveBehavior::SkipAndBlockDependentWork => {
            tr("settings-ui-effective-behavior-skip-block-dependent-work")
        }
    }
}

/// Serialize the canonical **applied** settings document. Canonicalization
/// makes every leaf explicit so later edits to inherited parent defaults cannot
/// reinterpret individual restored selections.
pub fn serialize_applied_settings_snapshot(
    state: &ImplementationDecisionSettingsState,
) -> Result<String, serde_json::Error> {
    let mut json = serde_json::to_string_pretty(&state.saved_document())?;
    json.push('\n');
    Ok(json)
}

/// Restore a settings editing state from JSON produced by
/// [`serialize_applied_settings_snapshot`] or an equivalent canonical document.
///
/// The returned state has applied and draft values identical. Expansion starts
/// expanded and focus starts at the root, matching
/// [`ImplementationDecisionSettingsState::new`]. File IO and schema migration
/// remain integration responsibilities.
pub fn restore_settings_state_from_snapshot(
    json: &str,
) -> Result<ImplementationDecisionSettingsState, serde_json::Error> {
    let document: ImplementationDecisionSettingsDocument = serde_json::from_str(json)?;
    Ok(ImplementationDecisionSettingsState::new(
        document.implementation_decisions,
    ))
}

fn show_leaf_details(ui: &mut egui::Ui, row: &SettingsRowView) {
    if let (Some(decision), Some(skip_consequence)) =
        (row.decision.as_deref(), row.skip_consequence.as_deref())
    {
        ui.horizontal_wrapped(|ui| {
            ui.add_space(((row.depth + 1) * 18) as f32);
            let args = crate::i18n_args!("decision" => decision);
            ui.small(tr_args("settings-ui-decision-subject", &args));
        });
        ui.horizontal_wrapped(|ui| {
            ui.add_space(((row.depth + 1) * 18) as f32);
            let args = crate::i18n_args!("skip-consequence" => skip_consequence);
            ui.small(tr_args("settings-ui-if-checked-skipped", &args));
        });
    }
}

fn show_settings_row(
    ui: &mut egui::Ui,
    row: &SettingsRowView,
    focus_target: Option<DecisionNodeId>,
    logical_focus: Option<DecisionNodeId>,
    settings_state: &mut ImplementationDecisionSettingsState,
    ui_state: &mut SettingsUiState,
    output: &mut SettingsUiOutput,
) {
    ui.horizontal_wrapped(|ui| {
        ui.add_space((row.depth * 18) as f32);

        if row.is_parent {
            let expansion_label = if row.expanded {
                tr("settings-ui-collapse-button")
            } else {
                tr("settings-ui-expand-button")
            };
            let expansion_response = ui.small_button(expansion_label);
            expansion_response
                .clone()
                .on_hover_text(tr("settings-ui-expansion-hover"));
            if expansion_response.clicked() {
                reduce_event(
                    settings_state,
                    ui_state,
                    output,
                    SettingsEvent::ToggleExpanded(row.node),
                );
                ui_state.forced_focus_node = Some(row.node);
            }
        } else {
            ui.add_space(54.0);
        }

        let mut checked = row.checked();
        let checkbox = egui::Checkbox::new(&mut checked, row.accessible_label.clone())
            .indeterminate(row.indeterminate());
        let response = ui.add(checkbox);
        ui_state.row_widget_ids.insert(row.node, response.id);

        if response.clicked() {
            reduce_event(
                settings_state,
                ui_state,
                output,
                SettingsEvent::ToggleNode(row.node),
            );
        }
        if response.gained_focus() && settings_state.focused_node() != Some(row.node) {
            reduce_event(
                settings_state,
                ui_state,
                output,
                SettingsEvent::FocusNode(Some(row.node)),
            );
        }
        if focus_target == Some(row.node) {
            response.request_focus();
        }
        if logical_focus == Some(row.node) && response.has_focus() {
            ui.painter().rect_stroke(
                response.rect.expand(2.0),
                2.0,
                Stroke::new(2.0_f32, Color32::LIGHT_BLUE),
                StrokeKind::Inside,
            );
        }

        ui.weak(row.identifier);
    });

    show_leaf_details(ui, row);
}

fn show_behavior_preview(
    ui: &mut egui::Ui,
    state: &ImplementationDecisionSettingsState,
    preview_open: bool,
) {
    let preview = state.preview_effective_behavior();
    let heading_args = crate::i18n_args!("count" => preview.changed_count());
    let heading = tr_args("settings-ui-preview-heading", &heading_args);
    egui::CollapsingHeader::new(heading)
        .id_salt("implementation_decision_behavior_preview")
        .default_open(preview_open)
        .show(ui, |ui| {
            ui.label(preview.explanation.as_str());
            ui.small(tr("settings-ui-preview-inheritance-note"));
            egui::ScrollArea::vertical()
                .id_salt("implementation_decision_preview_scroll")
                .max_height(240.0)
                .show(ui, |ui| {
                    for entry in &preview.entries {
                        let change_text = if entry.changed_from_applied {
                            tr("settings-ui-change-changed-if-applied")
                        } else {
                            tr("settings-ui-change-unchanged")
                        };
                        ui.group(|ui| {
                            let args = crate::i18n_args!(
                                "label" => entry.leaf.spec().label(),
                                "selection" => entry.selection.as_str(),
                                "behavior" => effective_behavior_text(entry.behavior),
                                "change-text" => change_text.clone(),
                            );
                            ui.label(tr_args("settings-ui-preview-entry", &args));
                            ui.small(entry.effect_summary.as_str());
                        });
                    }
                });
        });
}

fn show_apply_reset_controls(
    ui: &mut egui::Ui,
    settings_state: &mut ImplementationDecisionSettingsState,
    ui_state: &mut SettingsUiState,
    output: &mut SettingsUiOutput,
) {
    let preview = settings_state.preview_effective_behavior();
    ui.horizontal_wrapped(|ui| {
        if ui.button(tr("settings-ui-apply-button")).clicked() {
            reduce_event(settings_state, ui_state, output, SettingsEvent::Apply);
        }

        let reset = ui.add_enabled(
            preview.has_unapplied_changes,
            egui::Button::new(tr("settings-ui-discard-button")),
        );
        if preview.has_unapplied_changes {
            reset
                .clone()
                .on_hover_text(tr("settings-ui-discard-hover-enabled"));
        } else {
            reset
                .clone()
                .on_disabled_hover_text(tr("settings-ui-discard-hover-disabled"));
        }
        if reset.clicked() {
            reduce_event(settings_state, ui_state, output, SettingsEvent::ResetDraft);
        }
    });
}

fn show_snapshot_controls(
    ui: &mut egui::Ui,
    settings_state: &mut ImplementationDecisionSettingsState,
    ui_state: &mut SettingsUiState,
    output: &mut SettingsUiOutput,
    restore_snapshot_json: Option<&str>,
) {
    ui.horizontal_wrapped(|ui| {
        let save = ui.button(tr("settings-ui-serialize-button"));
        save.clone()
            .on_hover_text(tr("settings-ui-serialize-hover"));
        if save.clicked() {
            match serialize_applied_settings_snapshot(settings_state) {
                Ok(json) => {
                    output.save_snapshot_json = Some(json);
                    output.save_error = None;
                    record_announcement(
                        ui_state,
                        output,
                        Some(tr("settings-ui-serialize-success-announcement")),
                    );
                }
                Err(error) => {
                    output.save_error = Some(error.to_string());
                }
            }
        }

        let restore = ui.add_enabled(
            restore_snapshot_json.is_some(),
            egui::Button::new(tr("settings-ui-restore-button")),
        );
        if restore_snapshot_json.is_some() {
            restore
                .clone()
                .on_hover_text(tr("settings-ui-restore-hover-enabled"));
        } else {
            restore
                .clone()
                .on_disabled_hover_text(tr("settings-ui-restore-hover-disabled"));
        }
        if restore.clicked()
            && let Some(json) = restore_snapshot_json
        {
            match restore_settings_state_from_snapshot(json) {
                Ok(restored) => {
                    *settings_state = restored;
                    output.restored = true;
                    output.restore_error = None;
                    ui_state.forced_focus_node = Some(DecisionNodeId::Root);
                    ui_state.last_logical_focus = None;
                    record_announcement(
                        ui_state,
                        output,
                        Some(tr("settings-ui-restore-success-announcement")),
                    );
                }
                Err(error) => {
                    let diagnostic = error.to_string();
                    output.restore_error = Some(diagnostic.clone());
                    let args = crate::i18n_args!("error" => diagnostic);
                    record_announcement(
                        ui_state,
                        output,
                        Some(tr_args("settings-ui-restore-error-announcement", &args)),
                    );
                }
            }
        }
    });
}

/// Render the implementation-decision settings editor.
///
/// `restore_snapshot_json` is optional application-owned persisted data. This
/// function performs no file IO. When the user chooses to save, the canonical
/// JSON is returned in [`SettingsUiOutput::save_snapshot_json`] for integration
/// code to write using the application's normal validated persistence path.
pub fn show_settings_ui(
    ui: &mut egui::Ui,
    settings_state: &mut ImplementationDecisionSettingsState,
    ui_state: &mut SettingsUiState,
    restore_snapshot_json: Option<&str>,
) -> SettingsUiOutput {
    let mut output = SettingsUiOutput::default();

    ui.heading(tr("settings-ui-heading"));
    ui.label(skip_blocks_dependent_work_explanation());
    ui.small(tr("settings-ui-implementation-controls-note"));

    if let Some(announcement) = &ui_state.last_announcement {
        ui.separator();
        let args = crate::i18n_args!("announcement" => announcement.as_str());
        let response = ui.label(tr_args("settings-ui-announcement-label", &args));
        ui.ctx().accesskit_node_builder(response.id, |builder| {
            builder.set_live(egui::accesskit::Live::Polite);
            builder.set_live_atomic();
        });
    }
    ui.separator();

    process_tree_keyboard(ui, settings_state, ui_state, &mut output);

    let rows = visible_row_views(settings_state);
    let logical_focus = settings_state.focused_node();
    let focus_target = ui_state.forced_focus_node.take().or_else(|| {
        if ui_state.focus_on_open || ui_state.last_logical_focus != logical_focus {
            logical_focus
        } else {
            None
        }
    });

    egui::ScrollArea::vertical()
        .id_salt("implementation_decision_tree_scroll")
        .max_height(430.0)
        .show(ui, |ui| {
            for row in &rows {
                show_settings_row(
                    ui,
                    row,
                    focus_target,
                    logical_focus,
                    settings_state,
                    ui_state,
                    &mut output,
                );
            }
        });

    ui_state.focus_on_open = false;
    ui_state.last_logical_focus = settings_state.focused_node();

    ui.separator();
    show_behavior_preview(ui, settings_state, ui_state.preview_open);
    show_apply_reset_controls(ui, settings_state, ui_state, &mut output);
    ui.separator();
    show_snapshot_controls(
        ui,
        settings_state,
        ui_state,
        &mut output,
        restore_snapshot_json,
    );

    if let Some(error) = &output.save_error {
        let args = crate::i18n_args!("error" => error.as_str());
        ui.colored_label(
            Color32::LIGHT_RED,
            tr_args("settings-ui-snapshot-save-error", &args),
        );
    }
    if let Some(error) = &output.restore_error {
        let args = crate::i18n_args!("error" => error.as_str());
        ui.colored_label(
            Color32::LIGHT_RED,
            tr_args("settings-ui-snapshot-restore-error", &args),
        );
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{DecisionValue, GroupId, ImplementationDecisionSettings, LeafId};

    #[test]
    fn expanded_tree_has_root_five_groups_and_thirteen_leaves() {
        let state =
            ImplementationDecisionSettingsState::new(ImplementationDecisionSettings::default());
        let rows = visible_row_views(&state);
        assert_eq!(rows.len(), 1 + 5 + 13);
        assert_eq!(rows[0].node, DecisionNodeId::Root);
        assert_eq!(rows[0].depth, 0);
        assert_eq!(rows[0].label, "All implementation decision specifications");
        assert!(
            rows.iter()
                .filter(|row| matches!(row.node, DecisionNodeId::Leaf(_)))
                .count()
                == 13
        );
    }

    #[test]
    fn collapse_hides_descendants_without_mutating_values() {
        let mut state =
            ImplementationDecisionSettingsState::new(ImplementationDecisionSettings::default());
        let before = LeafId::ALL
            .iter()
            .map(|&leaf| state.draft().effective_leaf(leaf))
            .collect::<Vec<_>>();
        state.reduce(SettingsEvent::ToggleExpanded(DecisionNodeId::Group(
            GroupId::Backend,
        )));
        let rows = visible_row_views(&state);
        assert!(
            !rows
                .iter()
                .any(|row| row.node == DecisionNodeId::Leaf(LeafId::BackendSelection))
        );
        let after = LeafId::ALL
            .iter()
            .map(|&leaf| state.draft().effective_leaf(leaf))
            .collect::<Vec<_>>();
        assert_eq!(before, after);
    }

    #[test]
    fn mixed_parent_is_explicitly_indeterminate_and_targets_skip() {
        let mut settings = ImplementationDecisionSettings::default();
        settings.set_leaf(LeafId::BackendSelection, DecisionValue::Skip);
        let state = ImplementationDecisionSettingsState::new(settings);
        let rows = visible_row_views(&state);
        let backend = rows
            .iter()
            .find(|row| row.node == DecisionNodeId::Group(GroupId::Backend))
            .expect("backend row visible");
        assert_eq!(backend.checkbox_state, CheckboxState::Mixed);
        assert!(backend.indeterminate());
        assert_eq!(backend.value_text, "mixed");
        assert!(backend.accessible_label.contains("mixed"));
        assert_eq!(backend.checkbox_state.toggle_target(), DecisionValue::Skip);
    }

    #[test]
    fn root_toggle_checks_every_descendant_in_draft_only() {
        let mut state =
            ImplementationDecisionSettingsState::new(ImplementationDecisionSettings::default());
        state.reduce(SettingsEvent::ToggleNode(DecisionNodeId::Root));
        assert!(
            LeafId::ALL
                .iter()
                .all(|&leaf| state.draft().effective_leaf(leaf) == DecisionValue::Skip)
        );
        assert!(
            LeafId::ALL
                .iter()
                .all(|&leaf| state.applied().effective_leaf(leaf) == DecisionValue::Ask)
        );
        assert_eq!(state.preview_effective_behavior().changed_count(), 13);
    }

    #[test]
    fn snapshot_round_trip_preserves_individual_selections() {
        let mut state =
            ImplementationDecisionSettingsState::new(ImplementationDecisionSettings::default());
        state.reduce(SettingsEvent::ToggleNode(DecisionNodeId::Leaf(
            LeafId::ReferenceSources,
        )));
        state.reduce(SettingsEvent::ToggleNode(DecisionNodeId::Leaf(
            LeafId::ReleaseScope,
        )));
        assert!(state.apply());

        let json = serialize_applied_settings_snapshot(&state).expect("snapshot serializes");
        assert!(json.ends_with('\n'));
        let restored = restore_settings_state_from_snapshot(&json).expect("snapshot restores");
        assert_eq!(
            restored.applied().effective_leaf(LeafId::ReferenceSources),
            DecisionValue::Skip
        );
        assert_eq!(
            restored
                .applied()
                .effective_leaf(LeafId::ReferenceTolerances),
            DecisionValue::Ask
        );
        assert_eq!(
            restored.applied().effective_leaf(LeafId::ReleaseScope),
            DecisionValue::Skip
        );
    }

    #[test]
    fn saved_snapshot_excludes_unapplied_draft_edits() {
        let mut state =
            ImplementationDecisionSettingsState::new(ImplementationDecisionSettings::default());
        state.reduce(SettingsEvent::ToggleNode(DecisionNodeId::Leaf(
            LeafId::BackendSelection,
        )));
        assert_eq!(
            state.draft().effective_leaf(LeafId::BackendSelection),
            DecisionValue::Skip
        );
        let json = serialize_applied_settings_snapshot(&state).expect("snapshot serializes");
        let restored = restore_settings_state_from_snapshot(&json).expect("snapshot restores");
        assert_eq!(
            restored.applied().effective_leaf(LeafId::BackendSelection),
            DecisionValue::Ask
        );
    }

    #[test]
    fn preview_never_describes_skip_as_a_default_or_backend_selection() {
        let mut state =
            ImplementationDecisionSettingsState::new(ImplementationDecisionSettings::default());
        state.reduce(SettingsEvent::ToggleNode(DecisionNodeId::Leaf(
            LeafId::BackendSelection,
        )));
        let preview = state.preview_effective_behavior();
        let backend_entry = preview
            .entries
            .iter()
            .find(|entry| entry.leaf == LeafId::BackendSelection)
            .expect("backend selection entry exists");
        assert_eq!(
            backend_entry.behavior,
            EffectiveBehavior::SkipAndBlockDependentWork
        );
        assert!(backend_entry.effect_summary.contains("blocked"));
        assert!(!backend_entry.effect_summary.contains("default backend"));
        assert!(
            preview
                .explanation
                .contains("dependent work remains blocked")
        );
    }
}
