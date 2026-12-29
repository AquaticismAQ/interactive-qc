# Persistence-layer structural error localization catalog.
# Keys are stable API identifiers: do not rename them when editing wording.
# Paths, operation names, schema identifiers, validation/serde/OS payloads,
# and lower-level error text are supplied as untranslated data arguments.

persistence-format-error-malformed-json = malformed JSON: { $detail }
persistence-format-error-wrong-format = not a document of type { $expected }: { $details }
persistence-format-error-unsupported-version = unsupported schema version { $found }; this build reads { $supported }. Do not edit the file to force it open: version incompatibility is reported rather than silently reinterpreted
persistence-format-error-not-utf8 = not valid UTF-8 text ({ $detail }); documents written by this application are UTF-8 JSON, so this is probably a binary file or belongs to another application
persistence-format-error-validation = validation failed:
    { $details }

persistence-error-io = I/O error while attempting to { $operation } `{ $path }`: { $source }
persistence-error-content = invalid content in `{ $path }`: { $source }
