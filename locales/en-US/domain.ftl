# Domain validation and command-error wording.
# Keys are stable API identifiers: do not rename them when editing wording.
# Scientific values, units, atom/bond IDs, field names, invariant details,
# debug payloads, and machine identifiers are supplied as untranslated data
# arguments rather than translated prose.

domain-error-non-finite = { $field } must be finite
domain-error-non-positive = { $field } must be positive
domain-error-negative = { $field } must be non-negative
domain-error-invalid-atomic-number = atomic number Z must be at least 1, got { $z }
domain-error-non-positive-multiplicity = multiplicity must be a positive integer
domain-error-multiplicity-exceeds-electron-count = multiplicity { $multiplicity } exceeds electron count { $electron-count } plus one
domain-error-multiplicity-parity-mismatch = multiplicity { $multiplicity } is incompatible with the parity of electron count { $electron-count }
domain-error-electronic-state-electron-mismatch = atom input electron sum { $atom-electron-sum } does not match total electronic state electron count { $state-electron-count }
domain-error-invalid-stable-id = { $kind } IDs must be nonzero
domain-error-atom-not-found = atom { $id } does not exist
domain-error-bond-not-found = bond { $id } does not exist
domain-error-empty-atom-id-set = at least one atom ID is required
domain-error-duplicate-atom-id = duplicate atom ID { $id }
domain-error-duplicate-bond-id = duplicate bond ID { $id }
domain-error-duplicate-bond-endpoints = duplicate derived bond endpoint pair { $first }-{ $second }
domain-error-indistinct-bond-endpoints = bond endpoints must be distinct atoms
domain-error-bond-endpoint-not-found = derived bond { $bond-id } references missing atom { $atom-id }
domain-error-id-overflow = stable { $kind } ID allocator overflowed
domain-error-invalid-quantum-thresholds = quantum removal threshold must be lower than the formation threshold
domain-error-invalid-distance-thresholds = distance removal threshold must be greater than the formation threshold
domain-error-empty-provenance-field = { $field } must not be empty
domain-error-invalid-derived-bond = invalid derived bond record: { $reason }
domain-error-invalid-connectivity = invalid derived connectivity cache: { $reason }
domain-error-missing-element-symbols = missing element symbols for atomic numbers { $atomic-numbers }
domain-error-invalid-lookup-value = scientific lookup value for { $field } must be finite and positive
domain-error-missing-covalent-radius = missing covalent radius for atom { $atom-id } (atomic number { $atomic-number })
domain-error-non-finite-covalent-radius = covalent radius for atom { $atom-id } (atomic number { $atomic-number }) must be finite
domain-error-non-positive-covalent-radius = covalent radius for atom { $atom-id } (atomic number { $atomic-number }) must be positive
domain-error-non-finite-calculation = calculation for { $field } did not produce a finite value
domain-error-no-undo-history = there is no command available to undo
domain-error-no-redo-history = there is no command available to redo
domain-error-structure-revision-overflow = structure revision counter overflowed
domain-error-integrated-atom-state-count-mismatch = integrated atom state count mismatch: scene has { $expected } atoms but result supplied { $supplied }
domain-error-manual-intervention-unavailable = manual bond interventions are unavailable because no validated backend-aware electron-allocation pathway is integrated
domain-error-invalid-scene = invalid chemical scene: { $reason }
