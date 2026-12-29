# Session conversion, cache, and simulation-execution error wording.
# Keys are stable API identifiers: do not rename them when editing wording.
# Paths, schema versions, generator algorithms/state details, atom IDs,
# validation payloads, lower-level error text, machine identifiers, and numeric
# values are supplied as untranslated data arguments rather than translated prose.

session-adapter-error-wrong-format = not a document of type { $expected }: format field is { $found }
session-adapter-error-unsupported-schema-version = unsupported scene schema version { $found }; this adapter supports version { $supported }
session-adapter-error-invalid-scene-dto = scene DTO validation failed:
    { $details }
session-adapter-error-integer-narrowing = { $path }: integer value { $value } cannot be represented as { $target }
session-adapter-error-invalid-quantity = { $path }: invalid numeric value { $value }: { $requirement }
session-adapter-error-invalid-rng-algorithm = unsupported random-generator algorithm { $found }; expected { $expected }
session-adapter-error-invalid-rng-state-length = { $algorithm } state must contain exactly { $expected } words, got { $found }
session-adapter-error-invalid-rng-state = invalid { $algorithm } state: { $source }
session-adapter-error-invalid-cache = { $path }: invalid display connectivity cache: { $reason }
session-adapter-error-invalid-method-metadata = { $path }: invalid method metadata: { $reason }
session-adapter-error-domain-validation = { $path }: domain validation failed: { $source }

session-undo-redo-error-unavailable-at-nonzero-simulation-time = structural { $direction } is unavailable because committed simulation time is { $simulation-time } fs; undo/redo cannot rewind simulation time. Apply the desired correction as a new forward-time edit.

session-integration-error-invalid-integrated-state = invalid integrated atom state: { $source }
session-integration-error-non-empty-scene = zero-atom step bookkeeping cannot be used for a scene containing { $atom-count } atoms
session-integration-error-step-commit = simulation step commit failed: { $source }

session-file-error-adapter = session conversion failed: { $source }
session-file-error-persistence = scene file persistence failed: { $source }

session-display-cache-error-non-finite-bond-order = cached display bond order must be finite
session-display-cache-error-duplicate-bond-endpoints = duplicate cached display bond endpoint pair { $first }-{ $second }
session-display-cache-error-missing-atom = cached display bond references missing atom { $id }
session-display-cache-error-stale-generation = display cache generation { $cache-generation } does not match current calculation generation { $current-generation }
