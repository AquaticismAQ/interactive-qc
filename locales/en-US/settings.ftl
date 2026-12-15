# Settings and preferences localization catalog.
# Keys are stable API identifiers: do not rename them when editing wording.

## Backend-independent implementation-decision model text.

settings-skip-blocks-dependent-work-explanation = Checking a box skips the decision request: dependent work remains blocked or unavailable rather than receiving a default, an invented decision, or permission to claim completion.
settings-ask-effect-summary = Ask the project owner at the relevant decision point; do not infer a decision.
settings-root-label = All implementation decision specifications

settings-group-scientific-validation-label = Scientific validation decisions
settings-group-backend-label = Backend decisions
settings-group-simulation-label = Simulation decisions
settings-group-product-label = Product decisions
settings-group-delivery-label = Delivery decisions

settings-leaf-reference-sources-label = Reference sources
settings-leaf-reference-sources-decision = authoritative reference values for validation cases
settings-leaf-reference-sources-skip-consequence = If skipped and no accepted reference sources exist, predictive validation must not be asserted and affected validation and backend-selection tasks remain unchecked.

settings-leaf-reference-tolerances-label = Reference tolerances
settings-leaf-reference-tolerances-decision = approved per-case validation tolerances
settings-leaf-reference-tolerances-skip-consequence = If skipped and no accepted tolerances exist, predictive validation must not be asserted and backends must not be ranked with unapproved thresholds.

settings-leaf-validation-coverage-changes-label = Validation coverage changes
settings-leaf-validation-coverage-changes-decision = changes to the specified minimum validation coverage
settings-leaf-validation-coverage-changes-skip-consequence = If skipped, retain the already specified minimum validation cases; do not silently add or remove required cases.

settings-leaf-feasibility-comparison-label = Feasibility comparison
settings-leaf-feasibility-comparison-decision = the pinned backend feasibility comparison
settings-leaf-feasibility-comparison-skip-consequence = If skipped, do not perform the comparison. Report the comparison and dependent backend work as blocked; this never authorizes work past the backend hard stop.

settings-leaf-backend-selection-label = Backend selection
settings-leaf-backend-selection-decision = selection of an established open-source local backend
settings-leaf-backend-selection-skip-consequence = If skipped before an approved selection exists, backend-dependent calculation, dynamics, and release work remain blocked; do not infer a backend.

settings-leaf-backend-configuration-label = Backend configuration
settings-leaf-backend-configuration-decision = backend-specific parameters and integration choices
settings-leaf-backend-configuration-skip-consequence = If skipped before an approved configuration exists, backend-dependent calculation, dynamics, and release work remain blocked; do not infer settings.

settings-leaf-integrator-details-label = Integrator details
settings-leaf-integrator-details-decision = unspecified numerical-integration details
settings-leaf-integrator-details-skip-consequence = Apply decisions already recorded in the plan. If a necessary detail remains unspecified, disable the affected operation and leave its checklist item unchecked.

settings-leaf-unsupported-state-behavior-label = Unsupported state behavior
settings-leaf-unsupported-state-behavior-decision = behavior for states unsupported by a selected backend
settings-leaf-unsupported-state-behavior-skip-consequence = Apply decisions already recorded in the plan. If a necessary detail remains unspecified, disable the affected operation and leave its checklist item unchecked.

settings-leaf-manual-intervention-details-label = Manual intervention details
settings-leaf-manual-intervention-details-decision = unspecified approximate manual-intervention details
settings-leaf-manual-intervention-details-skip-consequence = Apply decisions already recorded in the plan. If a necessary detail remains unspecified, disable the affected operation and leave its checklist item unchecked.

settings-leaf-accessibility-target-label = Accessibility target
settings-leaf-accessibility-target-decision = the product accessibility target
settings-leaf-accessibility-target-skip-consequence = Preserve documented behaviors and accessible controls. If essential behavior is unspecified, disable that interaction and leave it unchecked rather than inventing a product decision.

settings-leaf-unspecified-interactions-label = Unspecified interactions
settings-leaf-unspecified-interactions-decision = product behavior for interactions not already specified
settings-leaf-unspecified-interactions-skip-consequence = Preserve documented behaviors and accessible controls. If essential behavior is unspecified, disable that interaction and leave it unchecked rather than inventing a product decision.

settings-leaf-platform-verification-label = Platform verification
settings-leaf-platform-verification-decision = requests for platform access or verification decisions
settings-leaf-platform-verification-skip-consequence = Skipping an access or decision request does not count as testing. Report each unverified operating system and leave its verification unchecked.

settings-leaf-release-scope-label = Release scope
settings-leaf-release-scope-decision = the scope that may be claimed as release-ready
settings-leaf-release-scope-skip-consequence = If skipped, do not claim release readiness for unchecked or unverified requirements; report the precise incomplete scope.

settings-checkbox-value-unchecked-ask = unchecked (ask)
settings-checkbox-value-checked-skip = checked (skip)
settings-checkbox-value-mixed = mixed

settings-accessibility-mixed-announcement = { $label }: mixed. Some descendants are checked to skip and some are unchecked to ask. Press Space to check all descendants.
settings-accessibility-leaf-checked-announcement = { $label }: checked. The decision request will be skipped. { $skip-consequence } Press Space to uncheck and ask.
settings-accessibility-parent-checked-announcement = { $label }: checked. All descendants are checked to skip; dependent work remains blocked rather than receiving defaults. Press Space to uncheck all descendants.
settings-accessibility-leaf-unchecked-announcement = { $label }: unchecked. The owner will be asked for this decision. Press Space to check and skip the request.
settings-accessibility-parent-unchecked-announcement = { $label }: unchecked. All descendants are unchecked, so the owner will be asked. Press Space to check all descendants.

settings-toggle-parent-skip-announcement = { $label } is now checked. All descendants are checked to skip; dependent work remains blocked rather than receiving defaults.
settings-toggle-leaf-skip-announcement = { $label } is now checked. The decision request will be skipped and dependent work remains blocked.
settings-toggle-parent-ask-announcement = { $label } is now unchecked. All descendants are unchecked and the owner will be asked.
settings-toggle-leaf-ask-announcement = { $label } is now unchecked. The owner will be asked for this decision.

settings-expansion-expanded-announcement = { $label } expanded.
settings-expansion-collapsed-announcement = { $label } collapsed.

settings-apply-changed-announcement = Implementation decision settings applied; { $count } effective leaf decision(s) changed.
settings-apply-unchanged-announcement = No implementation decision changes to apply.
settings-reset-discarded-announcement = Pending implementation decision changes discarded.

## Hierarchical settings editor presentation text.

settings-ui-row-accessible-label = { $label } — { $value-text }
settings-ui-effective-behavior-ask-owner = ask the owner
settings-ui-effective-behavior-skip-block-dependent-work = skip the request; dependent work remains blocked
settings-ui-decision-subject = decision subject: { $decision }
settings-ui-if-checked-skipped = if checked/skipped: { $skip-consequence }
settings-ui-collapse-button = collapse
settings-ui-expand-button = expand
settings-ui-expansion-hover = Expansion only shows or hides descendants; it never changes checkbox selections.
settings-ui-preview-heading = Effective behavior preview before apply — { $count } pending changed leaf/leaves
settings-ui-preview-inheritance-note = The preview uses effective leaf values after inheritance. A changed count is a count of behavior differences from the applied settings, not authorization to perform the dependent work.
settings-ui-change-changed-if-applied = changed if applied
settings-ui-change-unchanged = unchanged
settings-ui-preview-entry = { $label } — { $selection } — { $behavior } — { $change-text }
settings-ui-apply-button = Apply previewed settings
settings-ui-discard-button = Discard unapplied draft changes
settings-ui-discard-hover-enabled = Restores the draft from the last applied implementation-decision settings.
settings-ui-discard-hover-disabled = There are no unapplied draft changes to discard.
settings-ui-serialize-button = Serialize applied settings snapshot
settings-ui-serialize-hover = Produces canonical JSON for applied settings only. Unapplied draft edits are not included; file writing is integration IO.
settings-ui-serialize-success-announcement = Canonical applied implementation-decision settings serialized; unapplied draft edits were not included.
settings-ui-restore-button = Restore supplied settings snapshot
settings-ui-restore-hover-enabled = Replaces both applied and draft editing state with the supplied canonical snapshot.
settings-ui-restore-hover-disabled = No saved settings snapshot has been supplied by the application/integration layer.
settings-ui-restore-success-announcement = Implementation decision settings snapshot restored; applied and draft values are identical.
settings-ui-restore-error-announcement = Implementation decision settings snapshot could not be restored: { $error }
settings-ui-heading = Implementation decision settings
settings-ui-implementation-controls-note = These are implementation-process controls only. They are not runtime chemistry settings, do not select or configure a quantum backend, and do not authorize approximations or completion claims.
settings-ui-announcement-label = announcement: { $announcement }
settings-ui-snapshot-save-error = snapshot save failed — { $error }
settings-ui-snapshot-restore-error = snapshot restore failed — { $error }

## Standalone operator settings-tool integration text.

settings-tool-window-title = Implementation decision settings
settings-tool-startup-restored-notice = Restored the implementation-decision settings snapshot from `{ $path }`.
settings-tool-startup-read-error-warning = Snapshot file `{ $path }` could not be read ({ $error }); default `{ $ask-value }` settings are in use and the file has not been modified.
settings-tool-startup-invalid-warning = Snapshot file `{ $path }` is not a valid implementation-decision settings snapshot ({ $error }); default `{ $ask-value }` settings are in use and the file has not been modified.
settings-tool-snapshot-file-label = snapshot file: `{ $path }`
settings-tool-integration-note = Apply changes before serializing. In this tool, the serialize control also writes the applied snapshot file atomically; unapplied draft edits are never saved.
settings-tool-write-success-notice = Canonical applied settings snapshot written to `{ $path }`.
settings-tool-write-error-notice = Snapshot was not written; any pre-existing snapshot file was preserved: { $error }
