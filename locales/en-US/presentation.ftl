# Presentation-layer localization catalog.
# Keys are stable API identifiers: do not rename them when editing wording.

# Shared presentation wording.
backend-support-summary-not-evaluated = backend support: not evaluated
backend-support-summary-supported = backend support: validated by { $backend }
backend-support-summary-unsupported = backend support: unsupported by { $backend }
backend-support-detail-not-evaluated = backend support is not evaluated: { $reason }
backend-support-detail-supported = backend support has been explicitly validated for { $backend }
backend-support-detail-unsupported = backend { $backend } does not support this input: { $reason }
bond-analysis-mode-quantum-name = quantum bond-order mode
bond-analysis-mode-distance-fallback-name = distance-threshold fallback
bond-analysis-mode-quantum-explanation = derived from backend-supplied bond orders with hysteresis; still approximate analysis rather than authoritative chemistry
bond-analysis-mode-distance-fallback-explanation = especially approximate geometric fallback using sourced covalent radii; it supplies no quantum bond order
analysis-provenance-quantum-backend = quantum backend { $backend } { $version }, method { $method }
analysis-provenance-distance-thresholds = distance thresholds using covalent radii from { $radii-source }
analysis-confidence-high = high (reported by analysis source)
analysis-confidence-medium = medium (reported by analysis source)
analysis-confidence-low = low (reported by analysis source)
analysis-confidence-unknown = unknown or not meaningful for this source
connectivity-status-never-analyzed = connectivity has never been analyzed; there is no current derived bond cache
connectivity-status-current = connectivity cache is current for generation { $generation } in { $mode }
connectivity-status-stale = connectivity cache is stale: generation { $generation } in { $mode } describes structure revision { $analyzed-revision }, but the authoritative revision is { $current-revision }
connectivity-thresholds-text = quantum formation order { $quantum-formation-order }, quantum removal order { $quantum-removal-order }, distance formation ratio { $distance-formation-ratio }, distance removal ratio { $distance-removal-ratio }
connectivity-cause-never-analyzed = connectivity has never been analyzed
connectivity-cause-structural-revision-mismatch = the cached connectivity describes structure revision { $analyzed-revision } but the authoritative structure revision is { $current-revision }
connectivity-cause-generation-mismatch = the cached calculation generation is { $cached-generation } but the current calculation generation is { $current-generation }
connectivity-cause-mode-mismatch = the cached analysis mode is { $cached-mode } rather than the active analysis mode { $active-mode }, so the cache configuration is not the active analysis configuration
connectivity-cause-threshold-mismatch = the cached hysteresis thresholds ({ $cached-thresholds }) are superseded bond-analysis thresholds that do not match the active hysteresis thresholds ({ $active-thresholds })
connectivity-cause-thresholds-missing = the cached hysteresis thresholds are missing, so exact equality with the active hysteresis thresholds ({ $active-thresholds }) cannot be established
connectivity-currentness-summary-current = Derived connectivity cache is current for calculation generation { $generation } in { $mode } with matching structure revision and hysteresis thresholds. It remains approximate analysis output, not authoritative chemistry.
connectivity-currentness-summary-not-current = Derived connectivity cache must not be presented as current approximate analysis because { $reasons }. Derived connectivity is approximate analysis output, not authoritative chemistry; hidden or omitted derived connectivity is not evidence of absent bonding.
input-charge-in-elementary-charges = { $charge } { $unit }
count-with-noun = { $count } { $noun }
render-skip-object-singular = object
render-skip-object-plural = objects
render-skip-further-skips-suffix = ; and { $remaining } further skip(s) recorded in the log
render-skip-notice = Rendering skipped { $count } { $objects } because endpoint atoms were missing or geometry was not representable. Hidden geometry is not evidence of absent atoms or absent bonding; nothing was silently discarded. Exact reasons: { $detail }{ $suffix }
undo-redo-no-redo-history = There is no undone authoritative edit to redo.
undo-redo-no-undo-history = There is no authoritative edit to undo.
operation-undo = Undo
operation-redo = Redo
undo-redo-unavailable-nonzero-time = { $operation } is unavailable because committed simulation time is nonzero ({ $simulation-time } { $unit }). { $operation } never rewinds the monotonic simulation clock, and applying an older structural state at the current simulation time would mix incompatible time coordinates. The edit history is retained, not discarded.

# Automatically inventoried static presentation strings.
presentation-0-or-positive-integer = 0 or positive integer
presentation-a-failed-step-is-held-retry-it-explicitly-before-continuous = A failed step is held. Retry it explicitly before continuous playback can resume.
presentation-a-failed-step-is-held-retry-it-explicitly-before-requesting = A failed step is held; retry it explicitly before requesting another step.
presentation-a-single-step-request-is-already-in-progress = A single-step request is already in progress.
presentation-a-valid-form-creates-authoritative-input-bookkeeping-only-it-does = A valid form creates authoritative input bookkeeping only. It does not claim backend support, predictive accuracy, or a ground-state multiplicity.
presentation-adding-this-many-electrons-exceeds-the-representable-total-electron-count = adding this many electrons exceeds the representable total electron count
presentation-all-118-elements-are-shown-scientific-quick-add-availability-detailed = All 118 elements are shown. Scientific quick-add availability, detailed isotope availability, and unevaluated backend support are separate facts.
presentation-apply-speed = Apply speed
presentation-apply-timestep = Apply timestep
presentation-atom = atom
presentation-atom-drag-ended-before-entering-the-viewport = atom drag ended before entering the viewport
presentation-atom-drag-was-released-before-viewport-placement-began = atom drag was released before viewport placement began
presentation-atom-fragment-multiplicity-intent = Atom fragment multiplicity intent
presentation-atom-input-electrons-e = Atom input electrons E
presentation-atom-placement-applied-through-the-authoritative-session = atom placement applied through the authoritative session
presentation-atom-placement-cancelled-after-pointer-loss = atom placement cancelled after pointer loss
presentation-atom-placement-cancelled-because-no-unique-primary-window-is-available = atom placement cancelled because no unique primary window is available
presentation-atom-placement-cancelled-because-no-unique-viewport-camera-is-available = atom placement cancelled because no unique viewport camera is available
presentation-atom-placement-cancelled-because-scene-interaction-geometry-is-invalid = atom placement cancelled because scene interaction geometry is invalid
presentation-atom-placement-cancelled-because-the-drag-button-was-lost = atom placement cancelled because the drag button was lost
presentation-atom-placement-cancelled-because-the-pointer-ray-is-invalid = atom placement cancelled because the pointer ray is invalid
presentation-atom-placement-cancelled-by-escape = atom placement cancelled by Escape
presentation-atom-placement-input-retained-for-correction-after-failed-application = atom placement input retained for correction after failed application
presentation-atom-placement-preview-cancelled = Atom placement preview cancelled.
presentation-automatic-lowest-valid = automatic lowest valid
presentation-automatic-multiplicity-means-only-the-lowest-mathematically-valid-value-sing = Automatic multiplicity means only the lowest mathematically valid value (singlet for even electron count, doublet for odd). It is not a ground-state prediction.
presentation-backend-failure = backend failure
presentation-backend-unavailable = backend unavailable
presentation-be = BE ?
presentation-be-2 = BE ✓
presentation-be-x = BE ×
presentation-calculation-lifecycle-and-backlog-details = Calculation lifecycle and backlog details
presentation-cancellation-keeps-the-ordered-step-stale-asynchronous-results-are-rejected = Cancellation keeps the ordered step; stale asynchronous results are rejected by token.
presentation-choose-a-tabulated-isotope = choose a tabulated isotope
presentation-clear = Clear
presentation-clear-object-focus = Clear object focus
presentation-cleave-whole-connection-homolytically-unavailable = Cleave whole connection homolytically — unavailable
presentation-cleave-whole-connection-unavailable = Cleave whole connection — unavailable
presentation-close = Close
presentation-contextmenu-key-or-shift-f10-open-the-viewport-menu-for = ContextMenu key or Shift+F10: open the viewport menu for the current focus at the viewport center; the first enabled menu row receives initial keyboard focus.
presentation-continuous = continuous
presentation-controls-only-text-labels-never-nuclear-identity = controls only text labels, never nuclear identity
presentation-controls-only-vector-rendering-never-velocities = controls only vector rendering, never velocities
presentation-controls-only-whether-the-approximate-derived-bond-cache-is-drawn = controls only whether the approximate derived bond cache is drawn
presentation-controls-visualization-color-use-textual-symbols-and-status-cues-remain = controls visualization color use; textual symbols and status cues remain required
presentation-convergence-failure = convergence failure
presentation-correct-the-validation-errors-shown-above-before-using-this-atom = Correct the validation errors shown above before using this atom input as a placement preview.
presentation-correct-validation-errors-before-finishing-this-atom-addition = Correct validation errors before finishing this atom addition.
presentation-ctrl-tab-ctrl-shift-tab-cycle-keyboard-object-focus-forward = Ctrl+Tab / Ctrl+Shift+Tab: cycle keyboard object focus forward/backward through atoms, current derived bonds, and multi-atom molecules in deterministic ID order.
presentation-ctrl-z-undo-ctrl-y-or-ctrl-shift-z-redo = Ctrl+Z: undo; Ctrl+Y or Ctrl+Shift+Z: redo, subject to the same simulation-time/history gates as the buttons.
presentation-delete-delete-a-focused-single-atom-using-the-same-validated = Delete: delete a focused atom or molecule-scale connected component using validated commands; dependent derived connectivity is removed with the atoms.
presentation-depth = depth  ─────●─────
presentation-derived-bond = derived bond
presentation-derived-displayed-bonds-do-not-establish-predictive-chemistry-they-are = Derived/displayed bonds do not establish predictive chemistry; they are approximate analysis output, not authoritative bonding truth.
presentation-detailed-add = detailed add
presentation-detailed-add-remains-available-for-explicit-tabulated-isotope-selection = Detailed add remains available for explicit tabulated isotope selection.
presentation-detailed-configuration = detailed configuration
presentation-display-preferences-presentation-only = display preferences (presentation only):
presentation-display-radius-policy-values-must-be-finite-and-positive = display-radius policy values must be finite and positive
presentation-domain-position-cannot-be-represented-as-a-finite-world-position = domain position cannot be represented as a finite world position
presentation-drag-this-preview-into-the-viewport-or-click-it-to = Drag this preview into the viewport, or click it to arm placement for keyboard/other input integration. The world-space placement ghost and depth marker are completed by viewport integration.
presentation-drop-outside-ui-to-place-escape-cancels = drop outside UI to place; Escape cancels
presentation-edit-history = edit history
presentation-empty-space = empty space
presentation-empty-viewport-space = Empty viewport space
presentation-enter-a-whole-number-of-electrons-0-or-greater = enter a whole number of electrons (0 or greater)
presentation-escape-cancel-placement-transient-dialogs-first-then-close-menus-help = Escape: cancel placement/transient dialogs first, then close menus/help, and finally clear object focus.
presentation-exactly-one-ordered-integration-step-will-be-requested-older-queued = Exactly one ordered integration step will be requested; older queued work is never bypassed.
presentation-expected-exactly-one-primary-window-for-atom-placement = expected exactly one primary window for atom placement
presentation-expected-exactly-one-primary-window-for-picking = expected exactly one primary window for picking
presentation-expected-exactly-one-viewport-camera-for-atom-placement = expected exactly one viewport camera for atom placement
presentation-expected-exactly-one-viewport-camera-for-picking = expected exactly one viewport camera for picking
presentation-f-frame-the-current-atom-molecule-or-derived-bond-focus = F: frame the current atom, molecule, or derived-bond focus.
presentation-focus = focus
presentation-for-example-carbon-or-c = for example carbon or C
presentation-force-shape-mismatch = force shape mismatch
presentation-form-bond-from-this-atom-unavailable = Form bond from this atom — unavailable
presentation-fragment-multiplicity-is-input-intent-for-the-isolated-atom-only = Fragment multiplicity is input intent for the isolated atom only; a backend may not be able to impose that fragment spin on the combined system.
presentation-held-failure = held failure
presentation-idle = idle
presentation-if-a-ui-widget-has-keyboard-focus-egui-consumes-the = If a UI widget has keyboard focus, egui consumes the first Escape to leave that widget; after focus is released, the viewport Escape ordering applies.
presentation-integer-a = integer A
presentation-integer-n = integer N
presentation-integration-instability = integration instability
presentation-la-lu-and-ac-lr-placeholder-cells-are-non-interactive = La-Lu and Ac-Lr placeholder cells are non-interactive labels for detached series; no element is omitted or duplicated.
presentation-legend-qa-scientific-quick-add-data-availability-be-backend-support = Legend: QA = scientific quick-add data availability; BE = backend support. Colors are decorative and are never the only availability cue.
presentation-manual = manual
presentation-manual-bond-formation-requires-this-target-atom-plus-one-other = manual bond formation requires this target atom plus one other distinctly focused atom; multi-selection is not represented
presentation-manual-bond-formation-requires-two-distinct-atom-endpoints-the-focused = manual bond formation requires two distinct atom endpoints; the focused atom and target atom are the same
presentation-manual-formation-is-an-atom-pair-action-and-manual-cleavage = Manual formation is an atom-pair action and manual cleavage is a derived-bond action. Focus a specific atom or derived bond to inspect those disabled operations and their reasons.
presentation-manual-fragment-multiplicity = Manual fragment multiplicity
presentation-manual-interventions-unavailable = manual interventions — unavailable
presentation-manual-total-system-multiplicity = Manual total-system multiplicity
presentation-mass-number-a = Mass number A
presentation-molecule-component = molecule/component
presentation-natural-default-isotope = Natural default isotope
presentation-neutral-input = Neutral input
presentation-neutron-count-n = Neutron count N
presentation-no-calculation-attempt-is-active-for-the-oldest-step = No calculation attempt is active for the oldest step.
presentation-no-calculation-can-start-right-now = no calculation can start right now
presentation-no-direct-bond-intervention-for-a-whole-component = No direct bond intervention for a whole component
presentation-no-electronic-structure-backend-is-configured-so-electron-allocation-and = no electronic-structure backend is configured, so electron allocation and acceptance of the resulting total state cannot be validated
presentation-no-object-actions-for-empty-space = No object actions for empty space
presentation-no-tabulated-isotope-mass-rows-are-available-for-this-element = No tabulated isotope mass rows are available for this element, so detailed add cannot select an isotope.
presentation-no-validated-quantum-chemistry-backend-is-configured-dynamics-for-a = no validated quantum-chemistry backend is configured; dynamics for a non-empty scene cannot start
presentation-no-validated-quantum-chemistry-backend-is-configured-so-force-calculation = No validated quantum-chemistry backend is configured, so force calculation cannot honestly start.
presentation-no-viewport-placement-target-is-currently-active-drag-the-preview = No viewport placement target is currently active. Drag the preview into the viewport so integration can supply position and initial velocity.
presentation-non-finite-force = non-finite force
presentation-not-yet-measured = not yet measured
presentation-notes = notes
presentation-object-rows-correspond-to-the-right-click-target-disabled-manual = Object rows correspond to the right-click target. Disabled manual interventions are approximate user interventions, not predicted reactions.
presentation-oldest-ordered-uncommitted-work = oldest ordered uncommitted work:
presentation-oldest-step-needs-calculation = oldest step needs calculation
presentation-only-the-total-system-multiplicity-controls-the-combined-calculation = Only the total-system multiplicity controls the combined calculation.
presentation-ordered-uncommitted-work-none = ordered uncommitted work: none
presentation-orphaned-viewport-placement-cancelled-because-no-atom-payload-exists = orphaned viewport placement cancelled because no atom payload exists
presentation-other-calculation-failure = other calculation failure
presentation-pause = Pause
presentation-paused = paused
presentation-pending = pending
presentation-periodic-table = Periodic table
presentation-placement-effect-was-accepted-but-produced-no-atom-application = placement effect was accepted but produced no atom application
presentation-placement-preview-final-world-ghost-depth-marker-is-viewport-owned = placement preview — final world ghost/depth marker is viewport-owned
presentation-positive-integer = positive integer
presentation-qa = QA ✓
presentation-qa-2 = QA —
presentation-quick-add = quick add
presentation-quick-defaults = quick defaults
presentation-ray-direction-is-zero-non-finite-or-too-small-to = ray direction is zero, non-finite, or too small to normalize
presentation-ready-to-integrate = ready to integrate
presentation-redo-reapplies-the-stored-forward-edit-as-a-new-validated = Redo reapplies the stored forward edit as a new validated edit. It never rewinds simulation time.
presentation-redo-unavailable-no-undone-edit = Redo unavailable — no undone edit
presentation-releases-the-hold-so-a-fresh-calculation-can-be-attempted = Releases the hold so a fresh calculation can be attempted. The step remains ordered work and playback is not resumed implicitly.
presentation-remaining-keyboard-gaps-there-is-no-keyboard-picking-of-an = Remaining keyboard gaps: there is no keyboard picking of an arbitrary screen position, so selecting or menu-targeting an existing object still requires a pointer or object cycling, and the keyboard-opened menu acts on existing focus at the viewport center rather than synthesizing a pointer hit.
presentation-requested-speed-edit-not-yet-applied-dimensionless-simulated-time-per = requested-speed edit not yet applied; dimensionless simulated time per wall time
presentation-requested-speed-must-be-a-dimensionless-number = requested speed must be a dimensionless number
presentation-requested-speed-x = requested speed (×)
presentation-reset-measurement = reset measurement
presentation-resulting-total-system-multiplicity = Resulting total-system multiplicity
presentation-resume = Resume
presentation-resume-continuous-fixed-step-scheduling-existing-work-is-preserved = Resume continuous fixed-step scheduling; existing work is preserved.
presentation-retry-held-step-without-skipping-it = Retry held step without skipping it
presentation-running = running
presentation-search-by-name-or-symbol = Search by name or symbol
presentation-search-matches-by-english-element-name-or-canonical-symbol-enter = Search matches by English element name or canonical symbol. Enter or click an element to configure it.
presentation-segment-endpoints-are-coincident-or-too-close-to-orient = segment endpoints are coincident or too close to orient
presentation-show-derived-bonds = show derived bonds
presentation-show-isotope-labels = show isotope labels
presentation-show-velocity-vectors = show velocity vectors
presentation-single-step = single-step
presentation-single-step-2 = Single step
presentation-single-step-in-progress = single-step in progress
presentation-single-step-is-available-only-while-paused-continuous-playback-is = Single-step is available only while paused; continuous playback is running.
presentation-sourced-covalent-radius-must-be-finite-and-positive = sourced covalent radius must be finite and positive
presentation-tabulated-isotope-shortcuts = Tabulated isotope shortcuts
presentation-the-endpoints-are-identical-and-cannot-define-a-connection = the endpoints are identical and cannot define a connection
presentation-the-focused-atom-id-is-not-a-valid-nonzero-domain = the focused atom ID is not a valid nonzero domain atom ID
presentation-the-intervention-geometry-calculation-failed-no-fallback-geometry-was-invent = the intervention geometry calculation failed; no fallback geometry was invented
presentation-the-nuclear-position-geometry-can-be-planned-from-sourced-radii = the nuclear-position geometry can be planned from sourced radii, but backend validation and fresh reanalysis are still required before any operational or chemical claim
presentation-the-right-click-target-and-current-focus-differ-object-rows = The right-click target and current focus differ; object rows describe the right-click target.
presentation-the-right-click-target-differs-from-the-current-focus-activating = The right-click target differs from the current focus. Activating this synchronizes focus to the target before any object operation.
presentation-the-right-click-target-is-empty-space-activating-this-clears = The right-click target is empty space; activating this clears selection without invoking an object action.
presentation-the-right-click-target-is-empty-viewport-space-so-atom = The right-click target is empty viewport space, so atom, molecule and bond operations are intentionally absent.
presentation-the-target-atom-id-is-not-a-valid-nonzero-domain = the target atom ID is not a valid nonzero domain atom ID
presentation-the-target-no-longer-exists-in-the-authoritative-scene-or = The target no longer exists in the authoritative scene or current derived cache, so it cannot be focused.
presentation-there-is-no-redoable-undone-edit-in-this-session = There is no redoable undone edit in this session.
presentation-there-is-no-undoable-edit-in-this-session-undo-history = There is no undoable edit in this session. Undo history is session-local, starts empty after load, and cannot span a load.
presentation-timestep-edit-not-yet-applied-units-are-femtoseconds = timestep edit not yet applied; units are femtoseconds
presentation-timestep-fs = timestep (fs)
presentation-timestep-must-be-a-number-of-femtoseconds = timestep must be a number of femtoseconds
presentation-undo-applies-the-inverse-edit-as-a-new-validated-edit = Undo applies the inverse edit as a new validated edit. It never rewinds simulation time or restores stale backend jobs.
presentation-undo-unavailable-no-session-edit-history = Undo unavailable — no session edit history
presentation-use-element-colors = use element colors
presentation-validate-for-current-placement = Validate for current placement
presentation-validation-status-all-visible-inputs-are-internally-consistent-with-the = Validation status: all visible inputs are internally consistent with the tabulated isotope data.
presentation-viewport-keyboard-shortcuts-are-inactive-whenever-egui-wants-keyboard-input = Viewport keyboard shortcuts are inactive whenever egui wants keyboard input, including while typing in text fields or navigating a focused menu/control.
presentation-when-the-main-window-is-focused-these-shortcuts-do-not = When the main window is focused, these shortcuts do not require the mouse cursor to be inside the viewport; a keyboard-opened menu is not closed merely because the cursor is outside the window.

# Automatically inventoried static presentation strings.
presentation-a-molecule-here-is-a-derived-connected-component-of-the = A molecule here is a derived connected component of the bond cache, not an authoritative chemical entity.
presentation-all-bonding-information-here-is-analysis-output-endpoint-positions-and = All bonding information here is analysis output; endpoint positions and velocities remain the authoritative inputs.
presentation-analysis-generation = analysis generation
presentation-analysis-mode = analysis mode
presentation-analysis-provenance = analysis provenance
presentation-approximate-analysis-geometry-only-never-authoritative-bonds-or-a-bond = approximate analysis geometry only, never authoritative bonds or a bond-order diagram
presentation-authoritative-endpoint-input = Authoritative endpoint input
presentation-authoritative-whole-scene-input-relevant-to-this-component = Authoritative whole-scene input relevant to this component
presentation-backend-analysis-output-with-hysteresis-not-an-authoritative-integer-bond = backend/analysis output with hysteresis, not an authoritative integer bond type
presentation-backend-validated-atomic-populations-are-unavailable-configured-input-charge = backend-validated atomic populations are unavailable; configured input charge bookkeeping is never drawn as a calculated partial charge
presentation-bond-specific-electron-pair-allocation = bond-specific electron-pair allocation
presentation-calculated-atomic-charge-distribution = calculated atomic charge distribution
presentation-calculated-molecular-energy = calculated molecular energy
presentation-canonical-endpoints = canonical endpoints
presentation-charge-or-population-map = charge or population map
presentation-complete-isotope-mass-total = complete isotope mass total
presentation-component-membership = component membership
presentation-configured-input-bookkeeping = Configured input bookkeeping
presentation-connectivity-cylinders = connectivity cylinders
presentation-current-geometric-length = current geometric length
presentation-derived-bond-analysis-cache = Derived bond analysis cache
presentation-derived-bond-cache-id = derived bond cache ID
presentation-derived-cache-display-when-current = derived cache display when current
presentation-derived-component-and-reference-data-aggregation = Derived component and reference-data aggregation
presentation-derived-from-the-connectivity-cache-isolated-atoms-are-one-member = derived from the connectivity cache; isolated atoms are one-member components
presentation-derived-internal-bond-count = derived internal bond count
presentation-diagrams-and-display-availability = Diagrams and display availability
presentation-distance-fallback-is-especially-approximate-and-supplies-no-quantum-bond = Distance fallback is especially approximate and supplies no quantum bond order.
presentation-element-colors-and-optional-atom-symbol-labels = element colors and optional atom-symbol labels
presentation-element-identity-display-cue = element identity display cue
presentation-empty-inspector-state-no-atom-molecule-component-or-derived-bond = Empty inspector state: no atom, molecule/component, or derived bond is focused.
presentation-energy-level-or-reaction-diagram = energy-level or reaction diagram
presentation-exact-chemical-bond-type = exact chemical bond type
presentation-exact-configured-input-bookkeeping-not-a-calculated-molecular-charge-distrib = exact configured input bookkeeping; not a calculated molecular charge distribution
presentation-hill-formula = Hill formula
presentation-input-bookkeeping = Input bookkeeping
presentation-invalid-isotope-mass-data = invalid isotope mass data
presentation-isotope-mass-inventory = isotope mass inventory
presentation-isotope-mass-total = isotope mass total
presentation-known-isotope-mass-subtotal = known isotope mass subtotal
presentation-manual-cleavage-allocations-are-intervention-intent-metadata-only-this-cache = manual cleavage allocations are intervention intent metadata only; this cached bond does not store them as conserved per-atom electrons
presentation-missing-authoritative-atom = missing authoritative atom
presentation-missing-isotope-mass = missing isotope mass
presentation-model-bond-energy-decomposition = model bond energy/decomposition
presentation-molecule-component-2 = molecule/component
presentation-molecule-specific-electronic-state = molecule-specific electronic state
presentation-no-rows-in-this-authority-category = No rows in this authority category.
presentation-no-validated-energy-surface-reaction-path-or-diagram-data-exists = no validated energy surface, reaction path, or diagram data exists in this build
presentation-no-validated-orbital-coefficients-energies-or-occupation-analysis-are-availa = no validated orbital coefficients, energies, or occupation analysis are available; none are invented
presentation-not-authoritative-input-state = not authoritative input state
presentation-not-represented-as-authoritative-state-the-calculation-state-is-whole = not represented as authoritative state; the calculation state is whole-scene total state
presentation-note-units-provenance = note/units/provenance
presentation-orbital-diagram = orbital diagram
presentation-partial-subtotal-only-at-least-one-species-mass-is-missing = partial subtotal only; at least one species mass is missing or invalid
presentation-presentation-only-identification-of-the-configured-nuclear-element-the-cue = presentation-only identification of the configured nuclear element; the cue does not encode calculated charge, mass, energy, or backend support
presentation-property = property
presentation-quantum-bond-order = quantum bond order
presentation-reaction-prediction = reaction prediction
presentation-scene-total-electron-count = scene total electron count
presentation-scene-total-multiplicity = scene total multiplicity
presentation-source-reported-confidence = source-reported confidence
presentation-stable-while-this-derived-connection-remains-present-not-proof-of = stable while this derived connection remains present; not proof of a chemical bond
presentation-status = status
presentation-sum-of-configured-atom-input-electrons = sum of configured atom input electrons
presentation-sum-of-input-fragment-charges = sum of input fragment charges
presentation-the-anchor-atom-no-longer-exists-in-the-authoritative-scene = the anchor atom no longer exists in the authoritative scene
presentation-the-combined-calculation-has-a-total-state-there-is-no = the combined calculation has a total state; there is no separate authoritative molecule spin state
presentation-the-focus-member-snapshot-differs-from-the-current-derived-component = the focus member snapshot differs from the current derived component; this inspector shows the current cache membership
presentation-the-focused-atom-no-longer-exists-in-the-authoritative-scene = the focused atom no longer exists in the authoritative scene
presentation-the-focused-bond-id-is-not-a-valid-nonzero-domain = the focused bond ID is not a valid nonzero domain ID
presentation-the-focused-derived-bond-is-absent-from-the-current-connectivity = the focused derived bond is absent from the current connectivity cache
presentation-the-focused-molecule-anchor-id-is-not-a-valid-nonzero = the focused molecule anchor ID is not a valid nonzero domain ID
presentation-this-bond-record-does-not-predict-formation-or-cleavage-outcomes = this bond record does not predict formation or cleavage outcomes
presentation-this-is-a-derived-approximate-bond-cache-record-not-authoritative = This is a derived approximate bond-cache record, not authoritative chemistry.
presentation-unavailable-because-the-mass-inventory-is-incomplete = unavailable because the mass inventory is incomplete
presentation-unavailable-derived-connectivity-is-approximate-and-mode-dependent = unavailable — derived connectivity is approximate and mode-dependent
presentation-unavailable-exact-backend-dependent-values = Unavailable exact/backend-dependent values
presentation-unavailable-in-the-distance-threshold-fallback = unavailable in the distance-threshold fallback
presentation-unavailable-missing-sourced-element-symbols = unavailable — missing sourced element symbols
presentation-unavailable-no-validated-backend-result = unavailable — no validated backend result
presentation-unavailable-population-analysis-requires-a-real-backend = unavailable — population analysis requires a real backend
presentation-value = value
inspector-connectivity-unavailable-focus-reason = current connectivity for the active analysis mode/settings is unavailable, so stale or mismatched { $focused-kind } details are withheld rather than presented as current analysis

# Inspector model wording.
inspector-status-authoritative = authoritative
inspector-status-input-bookkeeping = input bookkeeping
inspector-status-derived-cache = derived/cache
inspector-status-unavailable = unavailable
inspector-species-in-table = { $symbol }-{ $mass-number } (Z={ $z }, N={ $neutron-count })
inspector-species-outside-table = Z={ $z }, N={ $neutron-count }, A={ $mass-number } (outside the represented periodic table)
inspector-atom-title-with-element = Atom { $atom-id } — { $element-name } ({ $element-symbol })
inspector-atom-title-element-unavailable = Atom { $atom-id } — element data unavailable
inspector-label-derived-connectivity = derived connectivity
inspector-note-connectivity-invalidatable = connectivity is an invalidatable analysis cache, not authoritative chemistry
inspector-note-connectivity-not-current-withheld = stale, generation-mismatched, mode-mismatched, or threshold-mismatched cache details are withheld rather than presented as current analysis
inspector-section-scene-overview = Scene overview
inspector-row-atom-count = atom count
inspector-noun-atom-singular = atom
inspector-noun-atom-plural = atoms
inspector-row-total-electron-count = total electron count
inspector-row-total-multiplicity = total multiplicity
inspector-row-structure-revision = structure revision
inspector-title-nothing-selected = Nothing selected
inspector-empty-selection-subtitle = Select a molecule with a left click, an atom with Shift-click, or a derived bond with Ctrl-click. This empty state is explicit and not an error.
inspector-section-unavailable-focus = Unavailable focus
inspector-row-focused-object = focused object
inspector-value-unavailable-current-scene-cache = unavailable in the current scene/cache
inspector-section-unavailable-derived-focus = Unavailable derived focus
inspector-value-details-withheld = details withheld
inspector-note-derived-focus-not-current = the scene/cache may contain analysis records, but they are not current for the active mode, calculation generation, structure revision, and hysteresis thresholds
inspector-row-reference-element = reference element
inspector-note-reference-element = sourced periodic-table identity; presence does not imply backend support
inspector-row-backend-support = backend support
inspector-covalent-radius-evaluated = evaluated from multiple source measurements
inspector-covalent-radius-sparse = sparse-data estimate; zero uncertainty is not exactness
inspector-row-covalent-radius = covalent radius
inspector-value-covalent-radius-unavailable = unavailable in the sourced Cordero radius table
inspector-value-atomic-number-outside-table = atomic number is outside the represented periodic table
inspector-mass-determination-evaluated = AME2020 evaluated value
inspector-mass-determination-includes-nonexperimental = AME2020 value including non-experimental input
inspector-mass-uncertainty-unavailable = (uncertainty unavailable)
inspector-row-isotope-mass = isotope mass
inspector-value-not-in-natural-composition = not in representative natural composition
inspector-row-representative-natural-abundance = representative natural abundance
inspector-value-isotope-mass-unavailable = no tabulated AME2020 neutral-atom mass for this species
inspector-section-authoritative-atom-input = Authoritative atom input
inspector-row-stable-atom-id = stable atom ID
inspector-row-nuclear-species = nuclear species
inspector-row-protons-z = protons Z
inspector-row-neutrons-n = neutrons N
inspector-row-mass-number-a = mass number A
inspector-note-mass-number-a = integer nucleon count A = Z + N, not an isotope mass in u
inspector-row-position = position
inspector-row-velocity = velocity
inspector-row-configured-atom-input-electrons = configured atom input electrons E
inspector-row-input-fragment-charge = input fragment charge Z − E
inspector-note-input-fragment-charge = exact configured input bookkeeping, not a calculated partial atomic population
inspector-row-fragment-multiplicity-intent = fragment multiplicity intent
inspector-note-fragment-multiplicity-intent = input intent for the isolated fragment; a backend may not impose it on the combined system
inspector-row-incident-derived-bond-count = incident derived bond count
inspector-noun-bond-singular = bond
inspector-noun-bond-plural = bonds
inspector-row-incident-derived-bond-ids = incident derived bond IDs
inspector-value-no-incident-bonds-current-cache = none in the current derived cache
inspector-row-connectivity-freshness = connectivity freshness
inspector-row-connectivity-authority = connectivity authority
inspector-value-connectivity-authority-derived = derived approximate cache only; hidden bonds are not necessarily absent
inspector-value-withheld = withheld
inspector-note-connectivity-cache-not-current = the connectivity cache is not current for the active analysis mode/settings
inspector-note-cache-identities-withheld = stale or mismatched cache identities are not presented as current analysis
inspector-row-connectivity-cache-metadata = connectivity cache metadata
inspector-value-no-current-derived-connectivity = no current derived connectivity for the active mode/settings
inspector-note-no-current-connectivity-authority = hidden bonds are not necessarily absent, and absent cache rows are not evidence of absent bonding
inspector-section-backend-dependent-unavailable = Backend-dependent unavailable values
inspector-row-calculated-atomic-population = calculated atomic population/partial charge
inspector-value-unavailable = unavailable
inspector-note-no-population-analysis = no validated quantum backend has supplied a population analysis; input Z − E is never substituted
inspector-row-quantum-force-on-atom = quantum force on this atom
inspector-value-unavailable-no-backend-calculation = unavailable — no validated backend calculation
inspector-row-per-atom-quantum-energy = per-atom quantum energy decomposition
inspector-value-energy-decomposition-unavailable = unavailable and generally method-dependent even when a backend exists
inspector-warning-connectivity-details-withheld = derived connectivity details are withheld because the cache is not current for the active analysis mode/settings
inspector-atom-subtitle = Nuclear identity, motion and configured input bookkeeping are separated from derived connectivity and unavailable backend quantities.
inspector-section-input-bookkeeping-reference-data = Input bookkeeping and reference data
inspector-section-derived-connectivity-cache = Derived connectivity cache

# Control-bar parameterized status lines.
control-bar-status-pending-detail = step { $step } is being calculated (attempt nonce { $nonce }, authoritative generation { $generation })
control-bar-status-ready-detail = step { $step } has { $force-count } validated force vectors and awaits external integration (attempt nonce { $nonce })
control-bar-status-held-detail = step { $step } is held after { $failure-kind }: { $failure-message } (attempt nonce { $nonce })
control-bar-oldest-work-step = step { $step } — { $origin } — { $timestep } fs
control-bar-playback-line = playback: { $state }
control-bar-simulation-time-line = simulation time: { $time } fs
control-bar-achieved-speed-line = achieved speed: { $achieved }
control-bar-timestep-input-invalid = timestep input invalid — { $error }
control-bar-requested-speed-input-invalid = requested-speed input invalid — { $error }
control-bar-backlog-line = backlog: { $count } of maximum { $maximum } uncommitted steps
control-bar-accumulator-remainder-line = fractional accumulator remainder: { $remainder } fs
control-bar-force-availability-line = force calculation availability: { $explanation }
control-bar-calculation-status-line = calculation status — { $category }: { $detail }
control-bar-cancel-pending-attempt = Cancel pending attempt nonce { $nonce }
control-bar-additional-ordered-steps = … plus { $count } additional ordered steps

# Inspector parameterized values.
inspector-connectivity-not-current-value = not current for the active analysis mode/settings ({ $status })
inspector-covalent-radius-note = { $evidence }; used only by the approximate distance fallback
inspector-isotope-mass-note = { $determination }; mass of a neutral atom, not a bare nucleus
inspector-molecule-anchored-title = Molecule anchored at { $anchor }
inspector-molecular-formula-unavailable-warning = molecular formula unavailable: { $error }
inspector-species-count-value = { $species } for { $count }
inspector-unavailable-with-error = unavailable — { $error }
inspector-molecule-component-title = Molecule/component { $formula }
inspector-endpoint-label-with-element = { $atom-id } { $symbol } ({ $name })
inspector-endpoint-label-element-unavailable = { $atom-id } (element data unavailable)
inspector-endpoint-label-missing-atom = { $atom-id } (missing authoritative atom)
inspector-bond-title = Bond { $bond-id }
inspector-endpoint-position-label = endpoint { $endpoint } position
inspector-endpoint-velocity-label = endpoint { $endpoint } velocity
inspector-endpoint-label = endpoint { $endpoint }
inspector-canonical-endpoints-value = { $first } and { $second }
inspector-derived-bond-title = Derived bond { $bond-id }
inspector-atom-focus-title = Atom { $atom-id }
inspector-molecule-component-anchored-title = Molecule/component anchored at { $anchor }
inspector-bond-focus-title = Bond { $bond-id }
inspector-derived-bond-focus-title = Derived bond { $bond-id }
inspector-value-unimplemented-unavailable = unimplemented/unavailable
presentation-warning-with-message = Warning — { $warning }

# Context-menu target, reason, and history wording.
menu-atom-label-missing = { $atom-id } (missing atom)
menu-atom-label-with-element = { $atom-id } — { $symbol } ({ $name })
menu-atom-label-element-unavailable = { $atom-id } — element data unavailable
menu-reason-referenced-atom-missing = referenced atom { $atom } does not exist
menu-reason-referenced-bond-missing = referenced derived bond { $bond } is absent from the current cache
menu-reason-recipient-not-endpoint = heterolysis recipient { $recipient } is not an endpoint of { $bond }
menu-reason-missing-covalent-radius = no sourced positive covalent radius is available for atom { $atom-id } (Z={ $atomic-number })
menu-reason-nonfinite-covalent-radius = the sourced covalent radius for atom { $atom-id } (Z={ $atomic-number }) is non-finite
menu-reason-nonpositive-covalent-radius = the sourced covalent radius for atom { $atom-id } (Z={ $atomic-number }) is not positive
menu-atom-target-invalid = Atom target { $atom }
menu-atom-target-with-label = Atom target — { $label }
menu-derived-bond-target = Derived bond target { $bond }
menu-molecule-target-title = Molecule/component target anchored at { $anchor } — { $member-count } member(s)
menu-focus-this-object = Focus this { $object-kind }
menu-undo-latest-supported-edit = Undo latest supported edit ({ $count } available)
menu-redo-latest-undone-edit = Redo latest undone edit ({ $count } available)

# Context-menu intervention wording.
menu-manual-intervention-not-a-prediction = Manual bond formation or cleavage is an approximate user-imposed intervention, not a predicted reaction and not an instruction the electronic wavefunction must obey.
menu-whole-connection-cleavage-explanation = Cleavage applies to the whole connection, including every bond pair if the connection represents a multiple bond. Homolysis means one electron of each pair is initially assigned to each fragment; heterolysis means every pair is initially assigned to the selected recipient. These assignments are initial intent only: charge may redistribute and the connection may immediately reform or fail to form.
menu-form-bond-with-focused-atom-unavailable = Form bond with focused atom — unavailable ({ $focused-atom })
menu-form-bond-with-invalid-focused-atom = Form bond with focused { $focused } — unavailable
menu-form-bond-explanation = { $manual-intervention } Formation would only place nuclei at the sum of sourced covalent radii along the current axis; it would not predict whether a bond forms. Disabled reason: { $reason }.
menu-invalid-target-bond-explanation = { $manual-intervention } The target bond ID is not a valid nonzero domain bond ID.
menu-cleavage-disabled-explanation = { $manual-intervention } Disabled reason: { $reason }.
menu-cleave-homolytically-unavailable-label = Cleave whole connection homolytically — unavailable ({ $first } + { $second })
menu-cleavage-explanation = { $manual-intervention } { $whole-connection } Disabled reason: { $reason }.
menu-cleave-heterolytically-unavailable-label = Cleave whole connection heterolytically — bonding pairs to { $recipient } — unavailable
menu-heterolytic-cleavage-explanation = { $manual-intervention } { $whole-connection } Selected recipient: { $recipient }. Disabled reason: { $reason }.
menu-connectivity-configuration-mismatch-warning = connectivity cache matches the current structure revision but not the active analysis configuration: cached generation { $cached-generation } in { $cached-mode } versus active generation { $active-generation } in { $active-mode }; the cache must not be presented as current analysis

# Periodic-table parameterized panel wording.
periodic-table-quick-add-unavailable-for-element = Quick add is unavailable for { $symbol }: { $reason }
periodic-table-placing-input-atom-preview = Placing { $symbol } input atom preview; drop in the viewport or press Escape to cancel. Backend support is not evaluated.
periodic-table-element-hover-heading = { $name } ({ $symbol }, Z={ $atomic-number })
periodic-table-quick-add-natural-default = Quick add: available using natural default isotope A={ $mass-number }.
periodic-table-quick-add-unavailable-reason = Quick add unavailable: { $reason }
periodic-table-placeholder-hover = Placeholder for elements Z={ $first } through Z={ $last }; those elements are shown in the detached row below rather than duplicated here.
periodic-table-validation-quick-add = quick add: { $error }
periodic-table-validation-mass-number = mass number: { $error }
periodic-table-validation-neutron-count = neutron count: { $error }
periodic-table-validation-electron-count = electron count: { $error }
periodic-table-validation-fragment-multiplicity = atom fragment multiplicity (input intent only): { $error }
periodic-table-validation-total-multiplicity = total system multiplicity: { $error }
periodic-table-error-line = Error — { $line }


# Data-layer validation error wording. Scientific reference-data explanations
# such as the CIAAW quick-add reason remain untranslated data payloads.
data-unknown-atomic-number = unknown atomic number { $atomic-number }
data-quick-add-unavailable = quick add is unavailable for { $symbol } (Z={ $atomic-number }): { $reason }
data-quick-add-missing-default-isotope-data = internal data error: default isotope Z={ $atomic-number }, A={ $mass-number } is missing
data-isotope-mass-below-atomic-number = mass number A={ $mass-number } is below atomic number Z={ $atomic-number }
data-neutron-count-overflow = neutron count N={ $neutron-count } overflows A=Z+N for Z={ $atomic-number }
data-isotope-not-in-table = no tabulated AME2020 isotope mass for Z={ $atomic-number }, A={ $mass-number }

# Detailed atom-addition and periodic-table status wording.
periodic-table-set-neutral-electrons = set E = Z = { $atomic-number }
periodic-table-set-natural-default-mass = set A = { $mass-number }
periodic-table-set-natural-default-mass-unavailable = set natural default A — unavailable
periodic-table-natural-default-shortcut-unavailable = Natural default isotope shortcut unavailable: { $reason }; select a tabulated isotope explicitly.
periodic-table-natural-default-shortcut-caveat = The natural default is the most abundant representative natural isotope; natural abundance is representative rather than universal. Presence in AME2020 does not imply stability or backend support.
periodic-table-selected-isotope-notation = Selected isotope notation: { $symbol }-{ $mass-number } (Z={ $atomic-number }, N={ $neutron-count }, neutral atomic mass { $mass } u). Presence in AME2020 does not imply stability or backend support.
periodic-table-input-ion-bookkeeping-charge = Input-ion bookkeeping charge Z − E = { $charge } e. This exact input bookkeeping is not a calculated partial atomic charge.
periodic-table-bohr-preview-heading = Schematic educational Bohr-shell atom preview
periodic-table-bohr-preview-caveat = Educational schematic only: the flat circular guides and simple sequential shell filling are not physically accurate quantum orbital shapes or calculated electronic structure. They do not represent lone pairs, hybridization, correct angular orbital shapes, or backend validation.
periodic-table-bohr-preview-shell-model = Shell occupancy uses the simplified educational capacity 2n² per shell, filled sequentially from n=1. This is not a tabulated or calculated quantum electron configuration, especially for heavy atoms.
periodic-table-bohr-preview-source-detailed = Values reflect the current detailed-form isotope inputs and atom input electron count. They are input bookkeeping only, not backend-validated electronic structure.
periodic-table-bohr-preview-source-quick = Values reflect the quick-add representative natural-default isotope and neutral input E = Z. They are input bookkeeping only, not backend-validated electronic structure.
periodic-table-bohr-preview-source-hover = Hover values use the representative natural-default isotope and neutral input E = Z because no detailed isotope or electron input is selected here.
periodic-table-bohr-preview-particle-labels = Protons Z={ $proton-count }; electrons E={ $electron-count }; input charge Z−E={ $charge } e.
periodic-table-bohr-preview-mass-label = Mass number A={ $mass-number } is the integer nucleon count; tabulated neutral atomic mass is { $neutral-atomic-mass } u. These are distinct quantities: A is not a mass in u.
periodic-table-bohr-preview-electron-legend = Small light-blue markers on the circular guides are schematic electrons; their positions are evenly spaced for legibility and are not quantum orbital positions.
periodic-table-bohr-preview-nucleus-individual = Nucleus: { $proton-count } protons and { $neutron-count } neutrons are drawn as individual clustered markers because A={ $mass-number } is below 40. Red/p markers are protons; blue/n markers are neutrons. Marker positions are schematic, not nuclear structure.
periodic-table-bohr-preview-nucleus-simplified = Nucleus: one simplified marker represents { $proton-count } protons and { $neutron-count } neutrons ({ $nucleon-count } nucleons) because A={ $mass-number } is 40 or above.
periodic-table-bohr-preview-drawing-truncated = Drawing truncated for legibility: { $drawn-electron-count } of { $electron-count } schematic electron markers and { $drawn-shell-count } of { $shell-count } shell guides are shown. Exact input labels above are unchanged.
periodic-table-bohr-preview-unavailable-no-natural-default = Schematic Bohr-shell preview unavailable: { $reason }; detailed add remains available for explicit tabulated isotope selection wherever tabulated isotope data exist.
periodic-table-bohr-preview-unavailable-detailed-isotope = Schematic Bohr-shell preview unavailable because the current mass-number and neutron-count inputs do not consistently identify one tabulated isotope. Select or correct a tabulated isotope; no substitute isotope is invented.
periodic-table-bohr-preview-unavailable-electron-count = Schematic Bohr-shell preview unavailable because the atom input electron count is not a non-negative whole number representable as u32.
periodic-table-bohr-preview-unavailable-detailed-inputs = Schematic Bohr-shell preview unavailable because the current inputs do not provide both a consistent tabulated isotope and a representable electron count. Correct the detailed input fields; no substitute values are invented.
periodic-table-bohr-preview-proton-count-marker = p={ $proton-count }
periodic-table-bohr-preview-neutron-count-marker = n={ $neutron-count }
periodic-table-isotope-shortcut-with-natural-fraction = A={ $mass-number }, N={ $neutron-count }, natural fraction { $fraction }
periodic-table-isotope-shortcut-without-natural-fraction = A={ $mass-number }, N={ $neutron-count }, not in representative natural composition
periodic-table-configure-element-heading = Configure { $name } ({ $symbol })
periodic-table-quick-add-uses-natural-default = Quick add uses natural default { $symbol }-{ $mass-number }: Z electrons, automatic lowest valid total multiplicity, no ground-state claim.
periodic-table-quick-add-unavailable-error = Quick add unavailable — { $error }
periodic-table-input-atom-ghost-label = { $symbol } input atom
periodic-table-search-result-count = Search result: { $count } of 118 elements match; non-matches are dimmed but remain labeled and inspectable.
periodic-table-status-message = Status: { $message }

# Atom-addition validation errors.
add-atom-error-value-required = a value is required
add-atom-error-nonnegative-whole-number = enter a non-negative whole number
add-atom-error-positive-whole-number = enter a positive whole number (1, 2, 3, ...)
add-atom-error-multiplicity-at-least-one = multiplicity must be at least 1
add-atom-error-multiplicity-too-large = multiplicity { $multiplicity } is too large for { $electron-count } electrons: the maximum is { $maximum }
add-atom-error-multiplicity-parity = multiplicity { $multiplicity } is incompatible with { $electron-count } electrons: even electron counts require an odd multiplicity and odd electron counts require an even multiplicity
add-atom-validation-quick-add-detail = quick add: { $error }; detailed add remains available for explicit isotope selection wherever tabulated isotope data exist

# Render-skip diagnostic reasons.
scene-render-atom-not-representable = atom { $atom } cannot be represented as finite render geometry: { $error }
scene-render-atom-outline-radius-invalid = atom { $atom } selection outline radius is invalid: { $error }
scene-render-bond-endpoint-geometry-unavailable = bond { $bond } endpoint geometry is unavailable or unrepresentable
scene-render-hidden-bond-hover-geometry-invalid = hidden-bond hover geometry for bond { $bond } is invalid: { $error }
scene-render-bond-cylinder-geometry-invalid = bond { $bond } cylinder geometry is invalid: { $error }
scene-render-bond-outline-geometry-invalid = bond { $bond } selection outline geometry is invalid: { $error }
scene-render-placement-ghost-radius-invalid = placement ghost radius is invalid: { $error }

# Placement-overlap feedback.
presentation-geometry-error-ray-origin-not-finite = ray origin is not finite
presentation-geometry-error-point-or-endpoint-not-finite = point or endpoint is not finite
presentation-geometry-error-radius-not-finite = radius is not finite
presentation-geometry-error-radius-not-positive = radius must be positive
presentation-geometry-error-calculation-not-finite = geometry calculation became non-finite
placement-overlap-error-nonfinite-candidate-center = candidate placement center is not finite
placement-overlap-error-candidate-radius-unavailable = candidate atom display radius cannot be evaluated: { $error }
placement-overlap-error-existing-geometry-unavailable = display-sphere overlap cannot be checked for { $atom-id }: { $error }
placement-overlap-display-sphere-rule = Atom placement uses the same illustrative display spheres as viewport rendering and picking. A requested center must be strictly farther from every existing center than the sum of the two display radii; exact tangency is rejected. These radii are presentation geometry, not scientific collision or atomic radii.
placement-overlap-touching-sphere = the requested placement touches or overlaps { $atom }: center separation is { $separation } viewport units, while the display-sphere rule requires more than { $radius-sum } (candidate radius { $candidate-radius }, existing radius { $existing-radius })
placement-overlap-failure-message = Atom was not added: { $error }. { $rule } No atom was added or moved.

# Picking-geometry and ray-conversion errors.
pick-geometry-missing-endpoint = { $bond } references missing endpoint { $endpoint }
pick-geometry-invalid-bond-radius = { $field } must be finite and positive, got { $value }
ray-conversion-non-finite-position = pointer position is not finite: { $position }
ray-conversion-invalid-scale-factor = window scale factor must be finite and positive, got { $scale-factor }

# Placement-application errors.
placement-application-invalid-position = placed point cannot be represented in angstroms: { $error }
placement-application-overlap-check-failed = display-sphere placement validation failed: { $error }
placement-application-form-validation-failed = atom form validation failed: { $error }
placement-application-invalid-isotope-mass = tabulated isotope mass cannot be used for initial-velocity sampling: { $error }
placement-application-velocity-sampling-failed = initial-velocity sampling failed: { $error }
placement-application-invalid-velocity = sampled initial velocity cannot be represented in Å/fs: { $error }
placement-application-command-rejected = authoritative scene rejected the atom addition: { $error }

# Bond-endpoint resolution and simulation-bridge errors.
bond-endpoint-missing-atom = endpoint atom { $endpoint } is absent from the authoritative scene
bond-endpoint-position-unrepresentable = endpoint atom { $endpoint } position cannot be represented as finite world geometry
zero-atom-step-non-empty-scene = zero-atom force bookkeeping cannot be used for a scene containing { $atom-count } atoms
zero-atom-step-begin-failed = could not begin zero-atom bookkeeping calculation: { $error }
zero-atom-step-force-validation-failed = empty force batch validation failed: { $error }
zero-atom-step-finish-failed = could not finish zero-atom bookkeeping calculation: { $error }
zero-atom-step-commit-failed = could not commit zero-atom bookkeeping step: { $error }
missing-backend-hold-begin-failed = could not begin a calculation in order to report backend unavailability: { $error }
missing-backend-hold-finish-failed = could not record backend unavailability: { $error }

# Viewport keyboard-help lines with numeric input-mapping data.
viewport-help-arrow-orbit = Arrow keys (held): orbit at { $speed } physical-pixel-equivalents/second; Right/Down use the same directions as a right/down mouse drag, and Left/Up reverse them.
viewport-help-shift-arrow-pan = Shift+Arrow keys (held): pan at { $speed } physical-pixel-equivalents/second in the same directions as a middle-mouse drag.
viewport-help-zoom-keys = PageUp, =, or numpad + (held): zoom in; PageDown, -, or numpad - (held): zoom out, at { $speed } mouse-wheel steps/second.
viewport-help-keyboard-aim-place = Atom keyboard aim-and-place: the atom configuration panel has a button that activates explicit aim mode with a visible viewport crosshair. While active, arrow keys move the crosshair at { $speed } physical pixels/second (Shift+arrows: { $slow-speed } for precision), Enter places the atom at the crosshair using the same placement-plane, drop-validation, and overlap rules as a pointer drop, Escape cancels, and any camera navigation or zoom also cancels placement.
periodic-table-placeholder-series-label = series
periodic-table-drag-atom-input-label = DRAG ATOM INPUT
scene-render-placement-payload-removed = atom placement payload removed after viewport cancellation: { $reasons }
scene-render-atom-placement-cancelled = atom placement cancelled: { $reason }
