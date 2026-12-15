# Interactive QC

Interactive QC is an experimental Rust desktop application for exploring molecular scenes and quantum-chemistry calculations. It uses Bevy and egui for the interface and includes adapters for PySCF and xTB.

This is research software under development. Its calculations and simulation behavior have not been scientifically validated; do not rely on results for predictive or safety-critical use.

## Build and run

Install a Rust toolchain supporting the 2024 edition and provision the native tblite 0.8.x library, including headers and linker files. The `tblite` dependency requires native library discovery even for `cargo check`; configure pkg-config or `TBLITE_DIR` for your installation. Runtime calculations also require a compatible configured backend (PySCF 2.15.1 or xTB 6.8.0). Platform-specific setup and distribution have not been fully verified.

```sh
cargo check --all-targets
cargo test --all-targets
cargo run --bin chemproj
```

The application requires a graphical desktop. Backend availability is checked at runtime; a successful build does not establish scientific correctness.

## Project layout

- `src/` contains the application, simulation, backend adapters, and data models.
- `locales/` contains Fluent localization messages.
- `python/` contains the PySCF worker.
- `artifacts/validation/` contains historical screening output, not scientific validation.

The periodic data generation and provenance are documented in `src/data/generate_periodic_data.py` and `src/data/provenance.rs`.

## License

This project is licensed under the GNU General Public License, version 2 only (GPL-2.0-only). See [LICENSE](LICENSE). Third-party components and data may have their own license terms; review their provenance before redistribution.
