use super::{
    ActiveBackendResource, ActiveBackendState, BackendKind, ShellUiState, egui, tr, tr_args,
};
use crate::backend::manage::{
    ComponentDetection, ComponentInstallStatus, ManagedComponent, PackageOperation,
    PackageOperationHandle, PackageOperationOutcome, application_data_locations, detect_component,
    package_management_platform_supported,
};
use bevy::prelude::{ResMut, Resource};

#[derive(Resource, Default)]
pub(super) struct PackageManager {
    detected: Vec<ComponentDetection>,
    data_present: bool,
    pending: Option<PackageOperation>,
    running: Option<PackageOperationHandle>,
    last_result: Option<PackageOperationOutcome>,
}

impl PackageManager {
    fn refresh(&mut self) {
        self.detected = ManagedComponent::ALL
            .into_iter()
            .map(detect_component)
            .collect();
        self.data_present = application_data_locations().is_some_and(|locations| {
            locations.preferences_file().exists() || locations.scene_file().exists()
        });
    }

    pub(super) fn controls(
        &mut self,
        ui: &mut egui::Ui,
        backend: &ActiveBackendResource,
        shell: &mut ShellUiState,
    ) {
        ui.collapsing(tr("package-heading"), |ui| {
            if ui.button(tr("package-refresh")).clicked() || self.detected.is_empty() {
                self.refresh();
            }
            ui.add_enabled_ui(
                !shell.package_busy && package_management_platform_supported(),
                |ui| {
                    for detection in &self.detected {
                        let component = detection.component();
                        let managed = detection.managed_directory_exists();
                        let status = match detection.status() {
                            ComponentInstallStatus::ManagedInstallPresent => {
                                tr("package-installed")
                            }
                            ComponentInstallStatus::UnsupportedPlatform => {
                                tr("package-unsupported")
                            }
                            _ if managed => tr("package-incomplete"),
                            ComponentInstallStatus::ExternallyConfigured => tr("package-external"),
                            ComponentInstallStatus::Missing => tr("package-missing"),
                        };
                        ui.horizontal_wrapped(|ui| {
                            ui.label(format!(
                                "{} {} · {status}",
                                component.display_name(),
                                component.pinned_version()
                            ));
                            if managed {
                                let active = match component {
                                    ManagedComponent::Tblite => BackendKind::Tblite,
                                    ManagedComponent::Pyscf => BackendKind::Pyscf,
                                    ManagedComponent::Xtb => BackendKind::Xtb,
                                };
                                let in_use = backend.selected_kind == active
                                    && !matches!(
                                        backend.state,
                                        ActiveBackendState::Unavailable { .. }
                                    );
                                if ui
                                    .add_enabled(!in_use, egui::Button::new(tr("package-remove")))
                                    .on_disabled_hover_text(tr("package-switch-first"))
                                    .clicked()
                                {
                                    self.pending = Some(PackageOperation::Uninstall { component });
                                }
                            } else if ui.button(tr("package-install")).clicked() {
                                self.pending = Some(PackageOperation::Install {
                                    component,
                                    install_python_if_missing: false,
                                });
                            }
                        });
                        for external in detection.external_configurations() {
                            ui.small(format!(
                                "{} · {}",
                                external.source().name(),
                                external.path().display()
                            ));
                            if let Some(problem) = external.problem() {
                                ui.small(problem);
                            }
                        }
                    }
                    ui.horizontal_wrapped(|ui| {
                        ui.label(tr("package-data"));
                        ui.label(if self.data_present {
                            tr("package-installed")
                        } else {
                            tr("package-missing")
                        });
                        if ui
                            .add_enabled(self.data_present, egui::Button::new(tr("package-remove")))
                            .clicked()
                        {
                            self.pending = Some(PackageOperation::CleanupApplicationData);
                        }
                    });
                },
            );
            if self.running.is_some() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(tr("package-busy"));
                });
            }
            if let Some(result) = &self.last_result {
                ui.label(result.message());
                ui.collapsing(tr("package-details"), |ui| {
                    ui.label(result.stdout().trim());
                    ui.label(result.stderr().trim());
                });
            }
        });
    }

    pub(super) fn confirmation(&mut self, ctx: &egui::Context, shell: &mut ShellUiState) {
        if shell.pending_exit_confirmation || shell.exit_confirmed || shell.package_busy {
            self.pending = None;
            return;
        }
        let Some(mut operation) = self.pending else {
            return;
        };
        let response = egui::Modal::new(egui::Id::new("package-confirm")).show(ctx, |ui| {
            ui.set_max_width(440.0);
            let description = match &mut operation {
                PackageOperation::Install {
                    component,
                    install_python_if_missing,
                } => {
                    ui.heading(tr("package-install"));
                    if *component == ManagedComponent::Pyscf {
                        ui.checkbox(install_python_if_missing, tr("package-python"));
                    }
                    tr_args(
                        "package-confirm-install",
                        &crate::i18n_args!("component" => component.display_name().to_string()),
                    )
                }
                PackageOperation::Uninstall { component } => {
                    ui.heading(tr("package-remove"));
                    tr_args(
                        "package-confirm-remove",
                        &crate::i18n_args!("component" => component.display_name().to_string()),
                    )
                }
                PackageOperation::CleanupApplicationData => {
                    ui.heading(tr("package-data"));
                    tr("package-confirm-data")
                }
            };
            ui.label(description);
            if let Some(component) = operation.component() {
                if let Some(root) = crate::backend::manage::managed_root() {
                    ui.small(root.join(component.directory_name()).display().to_string());
                }
            } else if let Some(paths) = application_data_locations() {
                ui.small(paths.scene_file().display().to_string());
                ui.small(paths.preferences_file().display().to_string());
            }
            let mut confirm = false;
            ui.horizontal(|ui| {
                confirm = ui.button(tr("package-continue")).clicked();
                if ui.button(tr("package-cancel")).clicked() {
                    ui.close();
                }
            });
            confirm
        });
        self.pending = Some(operation);
        if response.inner {
            self.pending = None;
            self.last_result = None;
            self.running = Some(PackageOperationHandle::start(operation));
            shell.package_busy = true;
        } else if response.should_close() {
            self.pending = None;
        }
    }
}

pub(super) fn poll_package_operation(
    mut manager: ResMut<PackageManager>,
    mut shell: ResMut<ShellUiState>,
) {
    let Some(outcome) = manager
        .running
        .as_ref()
        .and_then(PackageOperationHandle::poll)
    else {
        return;
    };
    manager.running = None;
    shell.package_busy = false;
    shell.control_notice = Some(
        if outcome.success()
            || outcome.stderr().trim().is_empty()
            || outcome.stderr().trim() == outcome.message()
        {
            outcome.message().to_owned()
        } else {
            format!("{}\n{}", outcome.message(), outcome.stderr().trim())
        },
    );
    if outcome.success() && outcome.operation().component().is_some() {
        shell.packages_changed = true;
        shell.pending_backend_restart_confirmation = true;
    }
    manager.last_result = Some(outcome);
    manager.refresh();
}
