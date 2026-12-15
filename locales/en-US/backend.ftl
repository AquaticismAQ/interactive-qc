# Backend-facing error and provenance localization catalog.
# Keys are stable API identifiers: do not rename them when editing wording.
# Scientific values, units, backend/method names and versions, paths, process
# output, error payloads, formulas, identifiers and diagnostic payloads are
# supplied as untranslated arguments rather than being translated here.

# Backend failure presentation helpers.
backend-feedback-empty-failure-primary = Backend calculation failed; no concise adapter summary was provided
backend-feedback-held-failure-recovery-guidance = Playback is paused and the ordered step is held. Edit the scene to change the failing input, or release the held step to retry it unchanged; deterministic backend failures will normally fail again. No step was skipped and no fallback result was used.

# Top-level backend error classifications. The detail argument is preserved
# adapter/process diagnostic payload verbatim.
backend-error-unavailable = backend unavailable: { $detail }
backend-error-unsupported-input = unsupported backend input: { $detail }
backend-error-process = backend process error: { $detail }
backend-error-timeout = backend calculation timed out: { $detail }
backend-error-cancelled = backend calculation was cancelled
backend-error-nonconverged = backend calculation did not converge: { $detail }
backend-error-invalid-output = invalid backend output: { $detail }
backend-error-backend-failed = backend failure: { $detail }
backend-error-adapter = backend adapter error: { $detail }

# Immutable backend-input snapshot construction.
snapshot-error-empty-scene = cannot construct a quantum calculation snapshot for an empty scene
snapshot-error-missing-reference-data = missing { $data-kind } for atom { $atom-id } (Z={ $z }, N={ $neutron-count }); no substitute was invented
snapshot-error-invalid-mass = invalid isotope mass { $mass-u } { $mass-unit } for atom { $atom-id }; expected a finite positive mass
snapshot-error-unsupported-total-charge = total charge { $total-charge-e } { $charge-unit } is outside the supported backend input range

# Explicitly non-converged backend output shared by single-point and Verlet workers.
backend-output-reported-nonconverged = backend output reported converged=false for { $atom-count } atoms
backend-output-reported-nonconverged-with-diagnostics = backend output reported converged=false for { $atom-count } atoms; backend diagnostics: { $diagnostics }

# Backend-to-connectivity conversion errors and conversion diagnostics.
connectivity-error-missing-bond-order-evidence = backend did not report usable bond-order evidence; quantum connectivity is unavailable: { $detail }
connectivity-error-sparse-evidence-incompatible-with-thresholds = sparse bond-order evidence cannot honor quantum hysteresis: omitted pairs are only known to be <= { $omission-upper-bound }, but the removal threshold is { $removal-threshold }; omitted values could therefore affect removal. Use a removal threshold strictly greater than the omission bound or leave quantum connectivity unavailable
connectivity-error-missing-provenance = backend output lacks non-empty { $field } provenance
connectivity-error-invalid-output = invalid backend output for connectivity: { $detail }
connectivity-error-asymmetric-bond-order-matrix = backend bond-order matrix is asymmetric at indices ({ $first }, { $second }): { $first-value } != { $second-value }
connectivity-error-invalid-atom-mapping = invalid atom endpoint mapping for connectivity: { $detail }
connectivity-error-invalid-provenance = invalid quantum connectivity provenance: { $detail }
connectivity-error-invalid-bond-order-at-indices = invalid bond order at indices ({ $first }, { $second }): { $detail }
connectivity-error-pair-count-overflow = atom count overflows the off-diagonal bond-order pair count
connectivity-diagnostic-missing-bond-order-explanation-absent = the backend output contains no diagnostic explaining the absence
connectivity-diagnostic-negative-bond-order = backend reported negative bond order { $value } for atom indices ({ $first }, { $second }); the pair was treated as non-bonding rather than clamped
connectivity-diagnostic-sparse-partial-pairs = sparse backend bond-order evidence printed { $printed-pairs }/{ $total-pairs } off-diagonal pairs; omitted pairs are known only to be <= { $omission-upper-bound } as signed values, were not treated as zero, and cannot alter hysteresis because the removal threshold { $removal-threshold } is strictly above that bound
connectivity-diagnostic-sparse-all-pairs = sparse backend bond-order evidence printed all { $total-pairs }/{ $total-pairs } off-diagonal pairs; no omitted-pair uncertainty remains

# Velocity-Verlet worker phase status and failure presentation.
verlet-phase-initial-single-point = initial single point
verlet-phase-position-integration = position integration
verlet-phase-end-single-point = end single point
verlet-phase-velocity-integration = velocity integration
verlet-phase-completion = completion
verlet-error-backend = backend failure during { $phase }: { $source }
verlet-error-gradient-conversion = gradient conversion during { $phase } failed: { $source }
verlet-error-integration = velocity-Verlet integration during { $phase } failed: { $source }
verlet-error-force-validation = force validation during { $phase } failed: { $source }
verlet-error-cancelled = velocity-Verlet step was cancelled before or during { $phase }
verlet-error-invalid-output = invalid backend output during { $phase }: { $source }
verlet-error-nonconverged = backend calculation during { $phase } did not converge: { $message }
verlet-error-internal = internal velocity-Verlet coordinator error: { $message }
verlet-error-start-step-already-active = velocity-Verlet step { $active-token } is already active in { $active-phase }
verlet-error-start-spawn-failed = could not spawn velocity-Verlet worker thread: { $source }
verlet-diagnostic-initial-single-point = initial single point diagnostic: { $diagnostic }
verlet-diagnostic-end-single-point = end single point diagnostic: { $diagnostic }
verlet-diagnostic-missing-end-bond-order-evidence = end-position single point did not return bond-order evidence; connectivity cannot be refreshed and any existing connectivity remains stale
verlet-diagnostic-langevin-splitting = Langevin thermostat was applied as an exact O(dt/2)-VV(dt)-O(dt/2) splitting with target temperature { $target-temperature } { $temperature-unit } and friction { $friction } { $friction-unit } using the validated token-bound pre-sampled noise batch; this is an integration-method note, not evidence of thermodynamic equilibrium

# Token-bound Langevin plan validation failures. Tokens, thermostat-input
# records, noise phases and numeric payloads are exact diagnostic data.
langevin-plan-validation-error-token-mismatch = Langevin plan token { $plan-token } does not match snapshot token { $snapshot-token }; the plan belongs to a different calculation attempt and its noise must never be consumed
langevin-plan-validation-error-noise-count-mismatch = Langevin noise batch has { $actual } records but exactly { $expected } are required (zero atoms require zero noise and consume nothing)
langevin-plan-validation-error-duplicate-noise-atom-id = duplicate atom ID { $atom-id } in Langevin noise batch
langevin-plan-validation-error-unexpected-noise-atom-id = Langevin noise batch contains atom { $atom-id }, which is not in the snapshot atom list
langevin-plan-validation-error-missing-noise-atom-id = Langevin noise batch is missing a record for snapshot atom { $atom-id }
langevin-plan-validation-error-non-finite-noise-component = { $phase } Langevin noise component { $component-index } for atom { $atom-id } must be finite, got { $value }
langevin-plan-validation-error-expectation-count-mismatch = thermostat input expectation has { $actual } records but exactly { $expected } are required
langevin-plan-validation-error-duplicate-expectation-atom-id = duplicate atom ID { $atom-id } in thermostat input expectation
langevin-plan-validation-error-unexpected-expectation-atom-id = thermostat input expectation contains atom { $atom-id }, which is not in the snapshot atom list
langevin-plan-validation-error-missing-expectation-atom-id = thermostat input expectation is missing a record for snapshot atom { $atom-id }
langevin-plan-validation-error-expectation-mismatch = thermostat input expectation for atom { $atom-id } does not exactly match the snapshot thermostat input: expected { $expected }, actual { $actual }

# Standalone reanalysis worker phase status and failure presentation.
reanalysis-phase-backend-call = backend single point
reanalysis-phase-output-validation = output validation
reanalysis-phase-completion = completion
reanalysis-error-backend = backend failure during { $phase }: { $source }
reanalysis-error-invalid-output = invalid backend output during { $phase }: { $source }
reanalysis-error-output-nonconverged = backend output during { $phase } explicitly reported converged=false; no usable reanalysis output was produced
reanalysis-error-cancelled = single-point reanalysis was cancelled before or during { $phase }
reanalysis-error-watchdog-timeout = single-point reanalysis worker produced no terminal outcome within the { $timeout } watchdog during { $phase }; cancellation was requested but the running worker cannot be force-cancelled
reanalysis-error-worker-lost = single-point reanalysis worker was lost during { $phase }: { $message }
reanalysis-error-internal = internal reanalysis worker error during { $phase }: { $message }
reanalysis-error-start-job-already-active = single-point reanalysis job { $active-job-id } is already active in { $active-phase }
reanalysis-error-start-worker-still-running = worker for single-point reanalysis job { $active-job-id } is still running after its terminal outcome; refusing to overlap backend work
reanalysis-error-start-spawn-failed = could not spawn single-point reanalysis worker thread: { $source }
reanalysis-error-start-attempt-counter-exhausted = single-point reanalysis attempt counter is exhausted

# Standalone single-point analysis worker failure presentation.
single-point-error-backend = backend single-point failure: { $source }
single-point-error-cancelled = single-point analysis job was cooperatively cancelled before completion
single-point-error-worker-panic = single-point analysis worker panicked before completing: { $message }
single-point-error-worker-lost = single-point analysis worker terminated or disconnected without a terminal outcome: { $message }
single-point-error-watchdog-timeout = single-point analysis worker produced no terminal outcome within the { $timeout } watchdog; cancellation was requested but the running worker cannot be force-cancelled
single-point-error-start-job-already-active = single-point analysis job { $active-token } is already active; wait for its terminal message or request cooperative cancellation
single-point-error-start-worker-still-running = worker for single-point analysis job { $active-token } is still running after its terminal outcome; refusing to overlap backend work
single-point-error-start-token-exhausted = single-point analysis job token counter is exhausted
single-point-error-start-spawn-failed = could not spawn single-point analysis worker thread: { $source }

# Validation-harness operator CLI. The structured JSON report remains a
# machine-readable schema and is intentionally not localized through these keys.
validation-harness-usage =
    usage: { $tool-name } { $usage-syntax }

    Runs real quantum-backend single-point calculations for the static reference
    cases and writes a structured { $json-format } screening report to stdout or { $output-syntax }.

    Required:
    { $option-indent }{ $backend-syntax }   backend family to use; exact lowercase; no fallback

    Optional:
    { $option-indent }{ $case-syntax }    one reference case formula (exact ASCII, for example
    { $formula-continuation-indent }{ $case-formula-list }) or { $all-token } (default)
    { $option-indent }{ $output-syntax }         write the report to { $path-metavar } instead of stdout
    { $option-indent }{ $help-syntax }            print this help and exit

    Real-backend execution is gated: no discovery, probe, or calculation is ever
    performed unless the environment variable { $gate-env-var }
    is exactly `{ $gate-required-value }`. Without the gate a structured gate-disabled report is emitted
    and the exit status is still { $report-ok-status }.

    Interpretation: probe success, single-point success, finite-difference execution,
    and any screening pass are NOT scientific validation. Energy regression is never
    performed (no vetted references are supplied). Finite-difference displaced points
    are executed only after the exact environment gate is enabled and then only when
    the undisplaced point supplies usable analytic-gradient evidence; numerical
    screening additionally requires complete usable evidence and compliant protocol
    metadata. { $xtb-name } uses the owner-approved explicit { $xtb-acc-option } finite-difference
    protocol metadata; even a protocol-compliant { $xtb-name } screening pass remains
    provisional internal-consistency evidence, not scientific validation.
validation-harness-error-prefix = error: { $message }
validation-harness-error-nonunicode-argument = command-line argument { $position } is not valid Unicode
validation-harness-error-unknown-option = unknown option `{ $option }`; expected { $backend-flag }, { $case-flag } or { $output-flag }
validation-harness-error-unexpected-positional = unexpected positional argument `{ $argument }`; use { $backend-flag }, { $case-flag } and { $output-flag }
validation-harness-error-option-requires-value = { $option } requires a value
validation-harness-error-option-repeated = { $option } was supplied more than once
validation-harness-error-invalid-backend = invalid backend `{ $value }`; expected exactly `{ $pyscf-identifier }` or `{ $xtb-identifier }`
validation-harness-error-invalid-case = invalid case `{ $value }`; expected `{ $all-token }` or one of: { $formulas }
validation-harness-error-output-path-empty = { $output-flag } path must not be empty
validation-harness-error-backend-required = { $backend-flag } is required
validation-harness-error-serialize-report = error: could not serialize the validation report to { $json-format }: { $error }
validation-harness-error-write-report-path = error: could not write the validation report to `{ $path }`: { $error }
validation-harness-error-write-report-stdout = error: could not write the validation report to stdout
