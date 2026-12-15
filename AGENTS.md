# Agent instructions

- Preserve scientific accuracy: do not invent data, parameters, results, or claims of validation. Record sources, units, and provenance for scientific data.
- This project is experimental and its calculations are not scientifically validated. Keep limitations visible when changing user-facing behavior or documentation.
- Use `cargo fmt --check`, `cargo check --all-targets`, and relevant tests to verify changes when the native tblite prerequisite is available. Report any checks that could not run.
- Native tblite is required at build time. PySCF and xTB are external runtime dependencies; do not assume they are installed or silently substitute one backend for another.
- Avoid committing machine-local backend paths, environments, generated build products, or secrets. Preserve third-party data provenance and licensing notices.
