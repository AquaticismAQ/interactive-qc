//! Owner-facing implementation-decision settings tool.
//!
//! This binary is a standalone implementation-process control panel,
//! deliberately separate from the chemistry application: these settings
//! control whether the implementation agent asks the owner for a decision,
//! and they are not runtime application settings. It hosts the hierarchical
//! checkbox UI from `presentation::settings_ui` in a small window and owns
//! the snapshot file integration that the UI deliberately leaves to callers.
//!
//! Usage: `implementation_settings [snapshot-path]`. Without an argument the
//! snapshot path is `implementation_decisions.json` in the current working
//! directory. A valid snapshot at that path is restored at startup; a missing
//! file simply means first-run defaults, while an unreadable or invalid file
//! is reported in the window and left untouched. Activating the UI's serialize
//! control writes the canonical applied-settings snapshot to the same path
//! through the persistence layer's atomic write pipeline, so a pre-existing
//! file survives any write failure.

use std::ffi::OsString;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use bevy::prelude::*;
use bevy_egui::{EguiContexts, EguiPlugin, EguiPrimaryContextPass, egui};

use interactive_qc::i18n::{tr, tr_args};
use interactive_qc::persistence::write_text_atomic;
use interactive_qc::presentation::settings_ui::{
    SettingsUiState, restore_settings_state_from_snapshot, show_settings_ui,
};
use interactive_qc::settings::{
    DecisionValue, ImplementationDecisionSettings, ImplementationDecisionSettingsState,
};

/// Snapshot file name used in the current working directory when no path
/// argument is supplied.
const DEFAULT_SNAPSHOT_FILE_NAME: &str = "implementation_decisions.json";

fn main() {
    let snapshot_path = snapshot_path_from_argument(std::env::args_os().nth(1));
    let tool = load_startup_snapshot(&snapshot_path).into_tool(snapshot_path);

    App::new()
        .insert_resource(tool)
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: tr("settings-tool-window-title"),
                resolution: (820, 860).into(),
                ..default()
            }),
            ..default()
        }))
        .add_plugins(EguiPlugin::default())
        .add_systems(Startup, spawn_camera)
        .add_systems(EguiPrimaryContextPass, settings_tool_ui)
        .run();
}

/// Resolve the snapshot path: the first command-line argument verbatim, or
/// `implementation_decisions.json` in the current working directory.
fn snapshot_path_from_argument(argument: Option<OsString>) -> PathBuf {
    match argument {
        Some(path) => PathBuf::from(path),
        None => PathBuf::from(DEFAULT_SNAPSHOT_FILE_NAME),
    }
}

/// Outcome of reading the snapshot file before the window opens.
#[derive(Debug)]
enum StartupSnapshot {
    /// No snapshot file exists yet; this is the normal first run.
    Absent,
    /// A valid snapshot was restored into the editing state, and its JSON
    /// remains available for the in-session restore control.
    Restored {
        state: ImplementationDecisionSettingsState,
        json: String,
    },
    /// A file exists but could not be read or is not a valid snapshot. The
    /// tool starts from defaults and reports the problem; nothing is modified.
    Invalid { warning: String },
}

impl StartupSnapshot {
    fn into_tool(self, snapshot_path: PathBuf) -> ImplementationSettingsTool {
        let default_state =
            || ImplementationDecisionSettingsState::new(ImplementationDecisionSettings::default());
        let (settings_state, restore_snapshot_json, file_notice) = match self {
            StartupSnapshot::Absent => (default_state(), None, None),
            StartupSnapshot::Restored { state, json } => {
                let args = interactive_qc::i18n_args!(
                    "path" => snapshot_path.display().to_string(),
                );
                (
                    state,
                    Some(json),
                    Some(tr_args("settings-tool-startup-restored-notice", &args)),
                )
            }
            StartupSnapshot::Invalid { warning } => (default_state(), None, Some(warning)),
        };
        ImplementationSettingsTool {
            settings_state,
            ui_state: SettingsUiState::default(),
            restore_snapshot_json,
            snapshot_path,
            file_notice,
        }
    }
}

/// Read and classify the snapshot file at `path` without modifying anything.
fn load_startup_snapshot(path: &Path) -> StartupSnapshot {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == ErrorKind::NotFound => return StartupSnapshot::Absent,
        Err(error) => {
            let args = interactive_qc::i18n_args!(
                "path" => path.display().to_string(),
                "error" => error.to_string(),
                "ask-value" => DecisionValue::Ask.as_str(),
            );
            return StartupSnapshot::Invalid {
                warning: tr_args("settings-tool-startup-read-error-warning", &args),
            };
        }
    };
    match restore_settings_state_from_snapshot(&text) {
        Ok(state) => StartupSnapshot::Restored { state, json: text },
        Err(error) => {
            let args = interactive_qc::i18n_args!(
                "path" => path.display().to_string(),
                "error" => error.to_string(),
                "ask-value" => DecisionValue::Ask.as_str(),
            );
            StartupSnapshot::Invalid {
                warning: tr_args("settings-tool-startup-invalid-warning", &args),
            }
        }
    }
}

/// Complete integration state for the tool window.
#[derive(Resource)]
struct ImplementationSettingsTool {
    settings_state: ImplementationDecisionSettingsState,
    ui_state: SettingsUiState,
    /// JSON of the last known valid persisted snapshot, supplied to the UI's
    /// restore control. `None` when no valid snapshot has been read or written.
    restore_snapshot_json: Option<String>,
    snapshot_path: PathBuf,
    /// Most recent file-integration status, shown as visible text.
    file_notice: Option<String>,
}

fn spawn_camera(mut commands: Commands) {
    commands.spawn(Camera2d);
}

fn settings_tool_ui(
    mut contexts: EguiContexts,
    mut tool: ResMut<ImplementationSettingsTool>,
) -> Result {
    let ctx = contexts.ctx_mut()?;
    egui::CentralPanel::default().show(ctx, |ui| {
        egui::ScrollArea::vertical()
            .id_salt("implementation_settings_tool_scroll")
            .show(ui, |ui| {
                let tool = &mut *tool;
                let args = interactive_qc::i18n_args!(
                    "path" => tool.snapshot_path.display().to_string(),
                );
                ui.small(tr_args("settings-tool-snapshot-file-label", &args));
                ui.small(tr("settings-tool-integration-note"));
                ui.separator();

                let output = show_settings_ui(
                    ui,
                    &mut tool.settings_state,
                    &mut tool.ui_state,
                    tool.restore_snapshot_json.as_deref(),
                );

                if let Some(json) = output.save_snapshot_json {
                    match write_text_atomic(&tool.snapshot_path, &json) {
                        Ok(()) => {
                            let args = interactive_qc::i18n_args!(
                                "path" => tool.snapshot_path.display().to_string(),
                            );
                            tool.file_notice =
                                Some(tr_args("settings-tool-write-success-notice", &args));
                            tool.restore_snapshot_json = Some(json);
                        }
                        Err(error) => {
                            let args = interactive_qc::i18n_args!("error" => error.to_string());
                            tool.file_notice =
                                Some(tr_args("settings-tool-write-error-notice", &args));
                        }
                    }
                }

                if let Some(notice) = &tool.file_notice {
                    ui.separator();
                    ui.label(notice);
                }
            });
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use interactive_qc::settings::{DecisionValue, LeafId};

    fn sample_snapshot_json() -> String {
        let mut settings = ImplementationDecisionSettings::default();
        settings.set_leaf(LeafId::ReferenceSources, DecisionValue::Skip);
        settings.set_leaf(LeafId::ReleaseScope, DecisionValue::Skip);
        let state = ImplementationDecisionSettingsState::new(settings);
        interactive_qc::presentation::settings_ui::serialize_applied_settings_snapshot(&state)
            .expect("snapshot serializes")
    }

    #[test]
    fn snapshot_path_defaults_to_working_directory_file_name() {
        assert_eq!(
            snapshot_path_from_argument(None),
            PathBuf::from("implementation_decisions.json")
        );
    }

    #[test]
    fn snapshot_path_uses_supplied_argument_verbatim() {
        let custom = OsString::from("custom/wherever/snapshot.json");
        assert_eq!(
            snapshot_path_from_argument(Some(custom)),
            PathBuf::from("custom/wherever/snapshot.json")
        );
    }

    #[test]
    fn missing_snapshot_file_is_absent_not_invalid() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("implementation_decisions.json");
        assert!(matches!(
            load_startup_snapshot(&path),
            StartupSnapshot::Absent
        ));
    }

    #[test]
    fn valid_snapshot_is_restored_with_json_available_for_restore_control() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("implementation_decisions.json");
        let json = sample_snapshot_json();
        fs::write(&path, &json).expect("write snapshot");

        match load_startup_snapshot(&path) {
            StartupSnapshot::Restored {
                state,
                json: restored_json,
            } => {
                assert_eq!(restored_json, json);
                assert_eq!(
                    state.applied().effective_leaf(LeafId::ReferenceSources),
                    DecisionValue::Skip
                );
                assert_eq!(
                    state.applied().effective_leaf(LeafId::ReferenceTolerances),
                    DecisionValue::Ask
                );
                assert_eq!(
                    state.applied().effective_leaf(LeafId::ReleaseScope),
                    DecisionValue::Skip
                );
                assert_eq!(state.applied(), state.draft());
            }
            other => panic!("expected restored snapshot, got {other:?}"),
        }
    }

    #[test]
    fn malformed_snapshot_is_invalid_and_mentions_the_path() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("implementation_decisions.json");
        fs::write(&path, "{ not json").expect("write malformed snapshot");

        match load_startup_snapshot(&path) {
            StartupSnapshot::Invalid { warning } => {
                assert!(
                    warning.contains("implementation_decisions.json"),
                    "warning should name the file: {warning}"
                );
                assert!(
                    warning.contains("not been modified"),
                    "warning must state the file was left untouched: {warning}"
                );
            }
            other => panic!("expected invalid snapshot, got {other:?}"),
        }
    }

    #[test]
    fn structurally_wrong_json_is_invalid() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("implementation_decisions.json");
        fs::write(&path, "{}").expect("write wrong-shape snapshot");
        assert!(matches!(
            load_startup_snapshot(&path),
            StartupSnapshot::Invalid { .. }
        ));
    }

    #[test]
    fn non_utf8_snapshot_is_invalid() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("implementation_decisions.json");
        fs::write(&path, [0xff, 0xfe, 0x00, 0x01]).expect("write non-UTF8 snapshot");
        assert!(matches!(
            load_startup_snapshot(&path),
            StartupSnapshot::Invalid { .. }
        ));
    }

    #[test]
    fn saved_snapshot_round_trips_through_a_restart() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("implementation_decisions.json");

        // First session: the save control's canonical JSON is written through
        // the atomic write pipeline, exactly as the UI integration does.
        let json = sample_snapshot_json();
        write_text_atomic(&path, &json).expect("write snapshot");

        // Second session: startup restores the exact selections.
        match load_startup_snapshot(&path) {
            StartupSnapshot::Restored { state, .. } => {
                assert_eq!(
                    state.applied().effective_leaf(LeafId::ReferenceSources),
                    DecisionValue::Skip
                );
                assert_eq!(
                    state.applied().effective_leaf(LeafId::ReleaseScope),
                    DecisionValue::Skip
                );
                assert_eq!(
                    state.applied().effective_leaf(LeafId::BackendSelection),
                    DecisionValue::Ask
                );
            }
            other => panic!("expected restored snapshot, got {other:?}"),
        }

        // The tool state carries the restore JSON and a confirmation notice.
        let tool = load_startup_snapshot(&path).into_tool(path.clone());
        assert_eq!(tool.restore_snapshot_json.as_deref(), Some(json.as_str()));
        assert!(tool.file_notice.is_some());
        assert_eq!(tool.snapshot_path, path);
    }

    #[test]
    fn absent_and_invalid_snapshots_fall_back_to_ask_everywhere() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("implementation_decisions.json");

        let absent = load_startup_snapshot(&path).into_tool(path.clone());
        assert!(absent.restore_snapshot_json.is_none());
        assert!(absent.file_notice.is_none());
        assert!(LeafId::ALL.iter().all(
            |&leaf| absent.settings_state.applied().effective_leaf(leaf) == DecisionValue::Ask
        ));

        fs::write(&path, "broken").expect("write invalid snapshot");
        let invalid = load_startup_snapshot(&path).into_tool(path.clone());
        assert!(invalid.restore_snapshot_json.is_none());
        assert!(invalid.file_notice.is_some());
        assert!(LeafId::ALL.iter().all(
            |&leaf| invalid.settings_state.applied().effective_leaf(leaf) == DecisionValue::Ask
        ));
        assert_eq!(
            fs::read_to_string(&path).expect("snapshot still present"),
            "broken",
            "an invalid pre-existing file must not be modified at startup"
        );
    }
}
