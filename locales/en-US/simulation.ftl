# Simulation control, integrator, thermostat, and numerical-input error wording.
# Keys are stable API identifiers: do not rename them when editing wording.
# Scientific values, units, atom IDs, token/debug payloads, algorithm names,
# numeric inputs, and lower-level error payloads are supplied as untranslated
# arguments rather than being translated here.

# Simulation-control validation and lifecycle errors.
simulation-error-timestep-must-be-finite = timestep must be finite
simulation-error-timestep-must-be-greater-than-zero = timestep must be greater than zero { $time-unit }
simulation-error-backlog-capacity-must-have-step = backlog capacity must be at least one step
simulation-error-no-integration-step-waiting-for-calculation = no integration step is waiting for calculation
simulation-error-playback-paused = playback is paused
simulation-error-calculation-already-pending-or-ready = a calculation is already pending or ready
simulation-error-failed-calculation-held-retry-before-starting = the failed calculation is held; retry it explicitly before starting again
simulation-error-no-matching-calculation-pending = no matching calculation is pending
simulation-error-calculation-token-mismatch = calculation token mismatch: expected { $expected-token-debug }, supplied { $supplied-token-debug }
simulation-error-no-calculation-result-ready-to-integrate = no calculation result is ready to integrate
simulation-error-playback-paused-ready-step-retained = playback is paused; the ready step is retained but cannot be committed
simulation-error-simulation-time-would-overflow = simulation time would overflow
simulation-error-failed-calculation-held-release-before-resuming = a failed calculation is held; release it for retry before resuming
simulation-error-pause-continuous-playback-before-single-step = pause continuous playback before requesting a single step
simulation-error-single-step-request-already-active = a single-step request is already active
simulation-error-failed-calculation-held-release-before-stepping = a failed calculation is held; release it for retry before stepping
simulation-error-no-failed-calculation-held = no failed calculation is held

# Shared atom-input validation used by integration and exact thermostat updates.
simulation-error-atom-mass-must-be-finite = mass for atom { $atom-id } must be finite, got { $value } { $mass-unit }
simulation-error-atom-mass-must-be-positive = mass for atom { $atom-id } must be positive, got { $value } { $mass-unit }
simulation-error-duplicate-input-atom-id = duplicate input atom ID { $atom-id }

# Velocity-Verlet integration and Hartree/Bohr gradient conversion errors.
simulation-error-integration-timestep-must-be-finite = timestep must be finite, got { $value } { $time-unit }
simulation-error-integration-timestep-must-be-positive = timestep must be positive, got { $value } { $time-unit }
simulation-error-force-count-mismatch = { $evaluation } force batch has { $actual } vectors but { $expected } were expected
simulation-error-duplicate-force-atom-id = duplicate atom ID { $atom-id } in { $evaluation } force batch
simulation-error-non-finite-force-component = { $evaluation } force component { $component-index } for atom { $atom-id } must be finite, got { $value } { $force-unit }
simulation-error-unexpected-force-atom-id = { $evaluation } force batch contains atom { $atom-id }, which is not in the input atom list
simulation-error-missing-force-atom-id = { $evaluation } force batch is missing a force for atom { $atom-id }
simulation-error-end-position-count-mismatch = end-position batch has { $actual } positions but { $expected } were expected
simulation-error-duplicate-end-position-atom-id = duplicate atom ID { $atom-id } in end-position batch
simulation-error-unexpected-end-position-atom-id = end-position batch contains atom { $atom-id }, which is not in the input atom list
simulation-error-missing-end-position-atom-id = end-position batch is missing a position for atom { $atom-id }
simulation-error-non-finite-acceleration-component = acceleration component { $component-index } for atom { $atom-id } from the { $evaluation } force batch did not produce a finite value
simulation-error-non-finite-position-calculation = calculation of end-position component { $component-index } for atom { $atom-id } did not produce a finite value
simulation-error-position-construction-rejected = domain position constructor rejected calculated coordinates for atom { $atom-id }
simulation-error-non-finite-velocity-calculation = calculation of end-velocity component { $component-index } for atom { $atom-id } did not produce a finite value
simulation-error-velocity-construction-rejected = domain velocity constructor rejected calculated components for atom { $atom-id }
simulation-error-duplicate-expected-atom-id = expected atom ID list contains duplicate atom ID { $atom-id }
simulation-error-gradient-count-mismatch = gradient batch has { $actual } vectors but { $expected } were expected
simulation-error-duplicate-gradient-atom-id = duplicate atom ID { $atom-id } in gradient batch
simulation-error-non-finite-gradient-component = gradient component { $component-index } for atom { $atom-id } must be finite, got { $value } { $gradient-unit }
simulation-error-unexpected-gradient-atom-id = gradient batch contains atom { $atom-id }, which is not in the expected atom ID list
simulation-error-missing-gradient-atom-id = gradient batch is missing a gradient for atom { $atom-id }
simulation-error-non-finite-converted-force-component = conversion of gradient component { $component-index } for atom { $atom-id } to { $force-unit } did not produce a finite force component

# Instantaneous kinetic-temperature diagnostic errors.
simulation-error-kinetic-temperature-empty-system = instantaneous kinetic temperature requires at least one atom
simulation-error-kinetic-temperature-insufficient-degrees-of-freedom = subtracting center-of-mass motion requires at least two atoms so { $degrees-expression } is positive, got { $atom-count } atom(s)
simulation-error-kinetic-temperature-degrees-of-freedom-overflow = degrees-of-freedom count overflowed for { $atom-count } atoms
simulation-error-kinetic-temperature-mass-must-be-finite = neutral isotope mass for atom index { $atom-index } must be finite, got { $value } { $mass-unit }
simulation-error-kinetic-temperature-mass-must-be-positive = neutral isotope mass for atom index { $atom-index } must be positive, got { $value } { $mass-unit }
simulation-error-kinetic-temperature-velocity-component-must-be-finite = velocity component { $component-index } for atom index { $atom-index } must be finite, got { $value } { $velocity-unit }
simulation-error-center-of-mass-total-mass-accumulation-overflowed = center-of-mass total-mass accumulation overflowed
simulation-error-center-of-mass-momentum-overflowed = center-of-mass momentum component { $component-index } overflowed at atom index { $atom-index }
simulation-error-center-of-mass-momentum-underflowed = nonzero center-of-mass momentum component { $component-index } underflowed to zero at atom index { $atom-index }
simulation-error-center-of-mass-momentum-sum-not-representable = center-of-mass momentum component { $component-index } is not representable
simulation-error-center-of-mass-velocity-not-finite = center-of-mass velocity component { $component-index } is not finite
simulation-error-center-of-mass-velocity-underflowed = nonzero center-of-mass velocity component { $component-index } underflowed to zero
simulation-error-center-of-mass-residual-overflowed = center-of-mass residual velocity component { $component-index } overflowed for atom index { $atom-index }
simulation-error-velocity-square-overflowed = square of velocity component { $component-index } overflowed for atom index { $atom-index }
simulation-error-velocity-square-underflowed = square of nonzero velocity component { $component-index } underflowed to zero for atom index { $atom-index }
simulation-error-squared-speed-accumulation-overflowed = squared-speed accumulation overflowed for atom index { $atom-index }
simulation-error-mass-weighted-squared-velocity-overflowed = mass-weighted squared velocity overflowed for atom index { $atom-index }
simulation-error-mass-weighted-squared-velocity-underflowed = nonzero mass-weighted squared velocity underflowed to zero for atom index { $atom-index }
simulation-error-mass-weighted-squared-velocity-sum-overflowed = mass-weighted squared-velocity system accumulation overflowed at atom index { $atom-index }
simulation-error-mass-weighted-squared-velocity-sum-not-representable = mass-weighted squared-velocity system sum is not representable
simulation-error-kinetic-temperature-overflowed = instantaneous kinetic temperature overflowed the finite { $float-type } range
simulation-error-kinetic-temperature-underflowed = positive instantaneous kinetic temperature underflowed to zero

# Langevin operator-splitting wrapper errors. The source argument is the
# complete lower-level error payload and must remain verbatim diagnostic data.
simulation-error-langevin-ornstein-uhlenbeck-update-failed = { $algorithm } velocity update failed: { $source }
simulation-error-langevin-velocity-verlet-integration-failed = { $algorithm } integration failed: { $source }

# Maxwell-Boltzmann sampling and random-generator state errors.
simulation-error-maxwell-component-width-unrepresentable = { $algorithm } velocity component width is not representable as a positive finite value
simulation-error-maxwell-sampled-velocity-component-non-finite = sampled { $algorithm } velocity component is not finite
simulation-error-rng-state-all-zero = { $algorithm } state must not be all zero

# Backend force-boundary validation errors.
simulation-error-force-validation-count-mismatch = force batch has { $actual } vectors but { $expected } were expected
simulation-error-force-validation-component-non-finite = force component { $component-index } for atom index { $atom-index } must be finite, got { $value }

# Exact Ornstein-Uhlenbeck thermostat and keyed Langevin-noise errors.
simulation-error-ou-interval-must-be-finite = { $algorithm } interval must be finite, got { $value } { $time-unit }
simulation-error-ou-interval-must-be-positive = { $algorithm } interval must be positive, got { $value } { $time-unit }
simulation-error-ou-input-velocity-component-must-be-finite = input velocity component { $component-index } for atom { $atom-id } must be finite, got { $value } { $velocity-unit }
simulation-error-langevin-noise-count-mismatch = { $algorithm } noise batch has { $actual } records but { $expected } were expected
simulation-error-duplicate-langevin-noise-atom-id = duplicate atom ID { $atom-id } in { $algorithm } noise batch
simulation-error-langevin-noise-component-must-be-finite = { $phase } { $algorithm } noise component { $component-index } for atom { $atom-id } must be finite, got { $value }
simulation-error-unexpected-langevin-noise-atom-id = { $algorithm } noise batch contains atom { $atom-id }, which is not in the input atom list
simulation-error-missing-langevin-noise-atom-id = { $algorithm } noise batch is missing a record for atom { $atom-id }
simulation-error-ou-equilibrium-velocity-width-unrepresentable = equilibrium { $algorithm } velocity width for atom { $atom-id } is not representable
simulation-error-ou-decay-coefficient-non-finite = { $algorithm } decay coefficient for atom { $atom-id } is not finite
simulation-error-ou-noise-scale-non-finite = { $algorithm } noise scale for atom { $atom-id } is not finite
simulation-error-ou-updated-velocity-component-non-finite = calculation of { $phase } thermostatted velocity component { $component-index } for atom { $atom-id } did not produce a finite value
simulation-error-ou-velocity-construction-rejected = domain velocity constructor rejected thermostatted components for atom { $atom-id }

# Scalar physical-quantity validation errors.
simulation-error-quantity-non-finite = value must be finite
simulation-error-quantity-negative = value must be non-negative
simulation-error-quantity-non-positive = value must be positive
