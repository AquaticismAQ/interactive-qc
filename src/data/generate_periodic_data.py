#!/usr/bin/env python3
"""Generate `generated.rs` from pinned python-periodictable v2.1.0 sources.

This script is not used at runtime or by cargo tests. It is retained inside
`src/data` so the provenance and adaptation of the checked-in Rust tables can
be audited and reproduced. It uses only the Python standard library.

The upstream files are expected to have the SHA-256 hashes below. The local
`upstream/` copies are used when present; otherwise the pinned tag is fetched
from GitHub. The upstream files themselves are not required by the Rust crate.
"""

from __future__ import annotations

import ast
import colorsys
import hashlib
import json
import math
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UPSTREAM_DIR = ROOT / "upstream"
OUTPUT = ROOT / "generated.rs"

BASE_URL = "https://raw.githubusercontent.com/python-periodictable/periodictable/v2.1.0/periodictable/"
SOURCES = {
    "core.py": "30c53e0b5757181144cbf6472c72c9d3de19188991bf4c64681458c6fc9d3da0",
    "mass.py": "ba06f9340ab1f77c27a21749d749cc28dbdf15c0b030e14076f6a073417f1bed",
    "covalent_radius.py": "b75aad7bdfd7bc1e980fda925c8c79f0294d334621fbc7e3e91536e7490c4c87",
}


def load_source(name: str) -> str:
    """Load one pinned upstream source, preferring a hash-valid local copy."""
    local = UPSTREAM_DIR / name
    data: bytes | None = None
    if local.exists():
        candidate = local.read_bytes()
        if hashlib.sha256(candidate).hexdigest() == SOURCES[name]:
            data = candidate
    if data is None:
        with urllib.request.urlopen(BASE_URL + name, timeout=30) as response:
            data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SOURCES[name]:
        raise RuntimeError(f"{name} SHA-256 mismatch: got {digest}, expected {SOURCES[name]}")
    # These files are latin-1 compatible; the table content used here is ASCII.
    return data.decode("latin-1")


def extract_triple_quoted(text: str, name: str) -> str:
    """Extract a triple-quoted table body without executing Python."""
    marker = f'{name} = """\\'
    start = text.index(marker)
    start = text.index("\n", start) + 1
    end = text.index('\n"""', start)
    body = text[start:end]
    # The final backslash in the Python source escapes the final newline.
    if body.endswith("\\"):
        body = body[:-1]
    return body


def parse_uncertainty(text: str) -> tuple[float | None, float | None]:
    """Reimplementation of python-periodictable util.parse_uncertainty.

    Format is val, val(unc), [nominal], or [low,high]. Interval uncertainty is
    rectangular-equivalent one sigma, (high-low)/sqrt(12), as upstream does.
    """
    if text == "":
        return None, None

    if text.startswith("["):
        body = text[1:-1]
        parts = body.split(",")
        if len(parts) > 1:
            low, high = float(parts[0]), float(parts[1])
            return (high + low) / 2.0, (high - low) / math.sqrt(12.0)
        return float(parts[0]), 0.0

    parts = text.split("(")
    if len(parts) > 1:
        value, uncertainty = parts[0], parts[1].split(")")[0]
        if "." not in uncertainty and "." in value:
            zeros = len(value.split(".")[1]) - len(uncertainty)
            if zeros < 0:
                raise ValueError(f"cannot scale compact uncertainty {text!r}")
            uncertainty = "0." + ("0" * zeros) + uncertainty
        return float(value), float(uncertainty)

    return float(text), 0.0


def parse_element_base(core_text: str) -> dict[int, tuple[str, str]]:
    match = re.search(r"^element_base(?:\s*:[^=]+)?\s*= \{(.*?)^\}", core_text, re.S | re.M)
    if not match:
        raise RuntimeError("element_base not found in core.py")
    raw = ast.literal_eval("{" + match.group(1) + "}")
    result: dict[int, tuple[str, str]] = {}
    for z in range(1, 119):
        name, symbol, _ions, _uncommon_ions = raw[z]
        result[z] = (name.lower(), symbol)
    return result


def parse_element_weights(mass_text: str) -> dict[int, dict[str, object]]:
    body = extract_triple_quoted(mass_text, "element_mass")
    weights: dict[int, dict[str, object]] = {}
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        z = int(parts[0])
        symbol = parts[1]
        value_token = parts[3]
        if value_token == "-":
            continue
        value, uncertainty = parse_uncertainty(value_token)
        if value is None:
            raise RuntimeError(f"missing standard atomic weight value on line {line!r}")

        index = 4
        interval: tuple[float, float] | None = None
        if index < len(parts) and parts[index].startswith("["):
            token = parts[index]
            if not token.endswith("]"):
                raise RuntimeError(f"interval token is not machine-readable on line {line!r}")
            low_text, high_text = token[1:-1].split(",")
            interval = (float(low_text), float(high_text))
            index += 1
        annotations = " ".join(parts[index:])
        weights[z] = {
            "symbol": symbol,
            "value": value,
            "uncertainty": uncertainty,
            "interval": interval,
            "annotations": annotations,
        }
    return weights


def parse_abundances(mass_text: str) -> dict[int, dict[int, tuple[float, float | None]]]:
    body = extract_triple_quoted(mass_text, "isotope_abundance")
    result: dict[int, dict[int, tuple[float, float | None]]] = {}
    current_z: int | None = None
    values: dict[int, tuple[float, float | None]] = {}

    def flush() -> None:
        nonlocal current_z, values
        if current_z is None:
            return
        total = sum(pair[0] for pair in values.values())
        if not math.isfinite(total) or total <= 0.0:
            raise RuntimeError(f"invalid abundance total for Z={current_z}")
        # This normalization intentionally matches python-periodictable v2.1.0.
        result[current_z] = {
            mass_number: (fraction / total, None if uncertainty is None else uncertainty / total)
            for mass_number, (fraction, uncertainty) in values.items()
        }

    for raw_line in body.splitlines():
        if not raw_line.strip():
            continue
        if raw_line[0] not in " \t":
            flush()
            current_z = int(raw_line.strip().split()[0])
            values = {}
        else:
            parts = raw_line.strip().split()
            mass_number = int(parts[0])
            fraction, uncertainty = parse_uncertainty(parts[1])
            if fraction is None:
                raise RuntimeError(f"missing abundance for Z={current_z}, A={mass_number}")
            values[mass_number] = (fraction, uncertainty)
    flush()
    return result


def parse_isotope_masses(
    mass_text: str, elements: dict[int, tuple[str, str]]
) -> dict[tuple[int, int], dict[str, object]]:
    body = extract_triple_quoted(mass_text, "isotope_mass")
    result: dict[tuple[int, int], dict[str, object]] = {}
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        isotope_id, mass_token, _legacy_abundance, _legacy_average = line.split(",")
        z_text, symbol, mass_number_text = isotope_id.split("-")
        z = int(z_text)
        mass_number = int(mass_number_text)
        expected_symbol = elements[z][1]
        if symbol != expected_symbol:
            raise RuntimeError(f"symbol mismatch for Z={z}: {symbol} != {expected_symbol}")
        if mass_number < z:
            raise RuntimeError(f"negative neutron count in {isotope_id}")
        mass, uncertainty = parse_uncertainty(mass_token)
        if mass is None:
            raise RuntimeError(f"missing isotope mass in {line!r}")
        key = (z, mass_number)
        if key in result:
            raise RuntimeError(f"duplicate isotope row {isotope_id}")
        result[key] = {
            "mass": mass,
            "uncertainty": uncertainty,
            "includes_nonexperimental": "#" in mass_token,
        }
    return result


def parse_covalent_radii(covalent_text: str) -> dict[int, dict[str, object]]:
    body = extract_triple_quoted(covalent_text, "Cordero")
    result: dict[int, dict[str, object]] = {}
    for raw_line in body.splitlines():
        fields = raw_line.split()
        if not fields:
            continue
        if len(fields) == 3:
            fields += ["0", "0"]
        if fields[0] == "-":
            continue
        z = int(fields[0])
        radius = float(fields[2])
        uncertainty = float(fields[3]) * 0.01
        measurement_count = int(fields[4])
        if z in result:
            raise RuntimeError(f"duplicate covalent-radius row for Z={z}")
        selection_note = None
        if z == 6:
            selection_note = "carbon sp3 row selected; sp2 and sp alternatives are not used"
        elif z in (25, 26, 27):
            selection_note = "low-spin row selected; high-spin alternative is not used"
        result[z] = {
            "radius": radius,
            "uncertainty": uncertainty,
            "measurement_count": measurement_count,
            "selection_note": selection_note,
        }
    return result


def period_for_z(z: int) -> int:
    if z <= 2:
        return 1
    if z <= 10:
        return 2
    if z <= 18:
        return 3
    if z <= 36:
        return 4
    if z <= 54:
        return 5
    if z <= 86:
        return 6
    return 7


def position_for_z(z: int) -> dict[str, object]:
    """Return the documented split-f-block 18-column layout position."""
    period = period_for_z(z)

    # La-Lu and Ac-Lr are all detached in rows 8/9, columns 3-17. The main
    # table uses non-element placeholders at period 6/7 column 3.
    if 57 <= z <= 71:
        column = z - 54  # La -> 3, Lu -> 17
        return {
            "period": period,
            "group": 3 if z == 57 else None,
            "display_row": 8,
            "display_column": column,
            "block": "F",
        }
    if 89 <= z <= 103:
        column = z - 86  # Ac -> 3, Lr -> 17
        return {
            "period": period,
            "group": 3 if z == 89 else None,
            "display_row": 9,
            "display_column": column,
            "block": "F",
        }

    if z == 1:
        column = 1
    elif z == 2:
        column = 18
    elif 3 <= z <= 4:
        column = z - 2
    elif 5 <= z <= 10:
        column = z + 8
    elif 11 <= z <= 12:
        column = z - 10
    elif 13 <= z <= 18:
        column = z
    elif 19 <= z <= 36:
        column = z - 18
    elif 37 <= z <= 54:
        column = z - 36
    elif 55 <= z <= 56:
        column = z - 54
    elif 72 <= z <= 86:
        column = z - 68
    elif 87 <= z <= 88:
        column = z - 86
    elif 104 <= z <= 118:
        column = z - 100
    else:
        raise RuntimeError(f"no main-table column rule for Z={z}")

    if column <= 2:
        block = "S"
    elif column <= 12:
        block = "D"
    else:
        block = "P"
    return {
        "period": period,
        "group": column,
        "display_row": period,
        "display_column": column,
        "block": block,
    }


# Small set of recognizable visualization overrides. All other colors are
# generated locally from block/column hues. These are presentation constants,
# not scientific measurements or copied reference data.
COLOR_OVERRIDES = {
    1: (245, 245, 245),  # hydrogen: near-white
    2: (205, 235, 240),  # helium: pale cyan
    6: (55, 55, 55),  # carbon: charcoal
    7: (48, 82, 200),  # nitrogen: blue
    8: (225, 50, 40),  # oxygen: red
    9: (105, 180, 85),  # fluorine: yellow-green
    15: (235, 135, 35),  # phosphorus: orange
    16: (220, 195, 55),  # sulfur: yellow
    17: (45, 175, 90),  # chlorine: green
}


def hsl_to_rgb(hue_degrees: float, saturation: float, lightness: float) -> tuple[int, int, int]:
    red, green, blue = colorsys.hls_to_rgb((hue_degrees % 360.0) / 360.0, lightness, saturation)
    return tuple(round(channel * 255) for channel in (red, green, blue))  # type: ignore[return-value]


def color_for_z(z: int, position: dict[str, object]) -> tuple[int, int, int]:
    if z in COLOR_OVERRIDES:
        return COLOR_OVERRIDES[z]

    column = int(position["display_column"])
    row = int(position["display_row"])
    if row == 8:
        return hsl_to_rgb(315 + (column - 3) * 1.8, 0.58, 0.66)
    if row == 9:
        return hsl_to_rgb(24 + (column - 3) * 1.8, 0.64, 0.61)
    if column == 1:
        return hsl_to_rgb(282, 0.57, 0.61)
    if column == 2:
        return hsl_to_rgb(102, 0.57, 0.56)
    if 3 <= column <= 12:
        return hsl_to_rgb(205 + (column % 4) * 7, 0.30, 0.56 + (z % 3) * 0.025)
    if column == 13:
        return hsl_to_rgb(24, 0.35, 0.61)
    if column == 14:
        return hsl_to_rgb(175, 0.38, 0.54)
    if column == 15:
        return hsl_to_rgb(35, 0.65, 0.58)
    if column == 16:
        return hsl_to_rgb(58, 0.66, 0.58)
    if column == 17:
        return hsl_to_rgb(135, 0.58, 0.52)
    return hsl_to_rgb(190, 0.48, 0.68)


def rust_string(text: str) -> str:
    return json.dumps(text, ensure_ascii=True)


def rust_float(value: float) -> str:
    if not math.isfinite(value):
        raise RuntimeError(f"non-finite float {value!r}")
    return repr(float(value))


def rust_option_float(value: float | None) -> str:
    return "None" if value is None else f"Some({rust_float(value)})"


def rust_option_str(value: str | None) -> str:
    return "None" if value is None else f"Some({rust_string(value)})"


def generate() -> str:
    core_text = load_source("core.py")
    mass_text = load_source("mass.py")
    covalent_text = load_source("covalent_radius.py")

    elements = parse_element_base(core_text)
    weights = parse_element_weights(mass_text)
    abundances = parse_abundances(mass_text)
    isotope_masses = parse_isotope_masses(mass_text, elements)
    radii = parse_covalent_radii(covalent_text)

    # Cross-checks that make generation fail rather than fabricating data.
    for z, isotope_abundances in abundances.items():
        if z not in weights:
            raise RuntimeError(f"Z={z} has natural abundance but no standard atomic weight")
        if z not in radii:
            raise RuntimeError(f"Z={z} has natural abundance but no Cordero radius")
        for mass_number in isotope_abundances:
            if (z, mass_number) not in isotope_masses:
                raise RuntimeError(f"natural isotope {z}-{mass_number} lacks an AME2020 mass")

    ordered_isotopes = sorted(isotope_masses.items(), key=lambda item: (item[0][0], item[0][1]))
    ranges: list[list[int]] = [[0, 0] for _ in range(119)]
    current_z: int | None = None
    current_start = 0
    for index, ((z, _mass_number), _data) in enumerate(ordered_isotopes):
        if current_z is None:
            current_z = z
            current_start = index
        elif z != current_z:
            ranges[current_z] = [current_start, index - current_start]
            current_z = z
            current_start = index
    if current_z is not None:
        ranges[current_z] = [current_start, len(ordered_isotopes) - current_start]

    # Verify contiguity and exact one-to-one ordering assumptions.
    for z in range(1, 119):
        start, count = ranges[z]
        if count == 0:
            raise RuntimeError(f"no isotope rows generated for Z={z}")
        z_isotopes = ordered_isotopes[start : start + count]
        if any(row[0][0] != z for row in z_isotopes):
            raise RuntimeError(f"isotope rows for Z={z} are not contiguous")

    lines: list[str] = []
    lines.extend(
        [
            "//! Generated periodic-table and isotope tables.",
            "//!",
            "//! Generated by `src/data/generate_periodic_data.py` from pinned",
            "//! python-periodictable v2.1.0 sources. Do not edit by hand; update the",
            "//! generator or its pinned upstream inputs instead.",
            "",
            "use super::model::{",
            "    AtomicMass, BackendSupport, CovalentRadius, CovalentRadiusEvidence, DisplayBlock, Element, Isotope,",
            "    MassDetermination, NaturalAbundance, PeriodicTablePosition, QuickAddAvailability,",
            "    RgbColor, ScientificDataSupport, StandardAtomicWeight, NO_BACKEND_EVALUATED_REASON,",
            "    NO_NATURAL_ABUNDANCE_REASON,",
            "};",
            "",
            "/// Number of elements in [`ELEMENTS`].",
            "pub const ELEMENT_COUNT: usize = 118;",
            "/// Number of isotope rows in [`ISOTOPES`].",
            f"pub const ISOTOPE_COUNT: usize = {len(ordered_isotopes)};",
            "/// Number of elements with representative natural composition.",
            "pub const NATURAL_COMPOSITION_ELEMENT_COUNT: usize = 84;",
            "/// Number of isotope rows with representative natural abundance.",
            "pub const NATURAL_REPRESENTED_ISOTOPE_COUNT: usize = 289;",
            "",
            "/// All 118 elements in atomic-number order.",
            "pub static ELEMENTS: [Element; ELEMENT_COUNT] = [",
        ]
    )

    natural_element_count = 0
    for z in range(1, 119):
        name, symbol = elements[z]
        weight = weights.get(z)
        radius = radii.get(z)
        position = position_for_z(z)
        color = color_for_z(z, position)
        if z in abundances:
            natural_element_count += 1
            default_mass_number = max(
                sorted(abundances[z]), key=lambda mass_number: abundances[z][mass_number][0]
            )
            quick_add = (
                "QuickAddAvailability::Available { "
                f"default_mass_number: {default_mass_number} }}"
            )
            scientific = "ScientificDataSupport::NaturalCompositionAvailable"
        else:
            quick_add = (
                "QuickAddAvailability::Unavailable { "
                "reason: NO_NATURAL_ABUNDANCE_REASON }"
            )
            scientific = "ScientificDataSupport::NoRepresentativeNaturalComposition"

        if weight is None:
            weight_rust = "None"
        else:
            interval = weight["interval"]
            if interval is None:
                interval_rust = "None"
            else:
                low, high = interval  # type: ignore[misc]
                interval_rust = f"Some([{rust_float(low)}, {rust_float(high)}])"
            weight_rust = (
                "Some(StandardAtomicWeight { "
                f"abridged_value_dimensionless: {rust_float(weight['value'])}, "
                f"uncertainty_dimensionless: {rust_option_float(weight['uncertainty'])}, "
                f"conventional_interval_dimensionless: {interval_rust}, "
                f"annotations: {rust_string(str(weight['annotations']))}, "
                "})"
            )

        if radius is None:
            radius_rust = "None"
        else:
            sparse_radius_data = int(radius["measurement_count"]) <= 1 or float(radius["uncertainty"]) == 0.0
            radius_evidence = (
                "CovalentRadiusEvidence::FewOrNoDirectMeasurements"
                if sparse_radius_data
                else "CovalentRadiusEvidence::EvaluatedFromMeasurements"
            )
            radius_rust = (
                "Some(CovalentRadius { "
                f"radius_angstrom: {rust_float(radius['radius'])}, "
                f"uncertainty_angstrom: {rust_float(radius['uncertainty'])}, "
                f"measurement_count: {int(radius['measurement_count'])}, "
                f"evidence: {radius_evidence}, "
                f"selection_note: {rust_option_str(radius['selection_note'])}, "
                "})"
            )

        group = position["group"]
        group_rust = "None" if group is None else f"Some({int(group)})"
        lines.extend(
            [
                "    Element {",
                f"        atomic_number: {z},",
                f"        symbol: {rust_string(symbol)},",
                f"        name: {rust_string(name)},",
                f"        standard_atomic_weight: {weight_rust},",
                f"        color: RgbColor::new({color[0]}, {color[1]}, {color[2]}),",
                f"        scientific_data_support: {scientific},",
                "        backend_support: BackendSupport::NotEvaluated {",
                "            reason: NO_BACKEND_EVALUATED_REASON,",
                "        },",
                f"        covalent_radius: {radius_rust},",
                "        position: PeriodicTablePosition {",
                f"            period: {int(position['period'])},",
                f"            group: {group_rust},",
                f"            display_row: {int(position['display_row'])},",
                f"            display_column: {int(position['display_column'])},",
                f"            display_block: DisplayBlock::{position['block']},",
                "        },",
                f"        quick_add: {quick_add},",
                "    },",
            ]
        )

    lines.extend(
        [
            "];",
            "",
            "/// Isotope rows sorted by atomic number and then mass number.",
            "///",
            "/// This includes AME2020 entries for many non-natural isotopes. A",
            "/// `natural_abundance` value is present only for CIAAW representative",
            "/// naturally occurring composition.",
            "pub static ISOTOPES: [Isotope; ISOTOPE_COUNT] = [",
        ]
    )

    natural_isotope_count = 0
    for (z, mass_number), data in ordered_isotopes:
        neutron_count = mass_number - z
        if z in abundances and mass_number in abundances[z]:
            natural_isotope_count += 1
            fraction, uncertainty = abundances[z][mass_number]
            abundance_rust = (
                "Some(NaturalAbundance { "
                f"atom_fraction: {rust_float(fraction)}, "
                f"uncertainty_atom_fraction: {rust_option_float(uncertainty)}, "
                "})"
            )
        else:
            abundance_rust = "None"
        determination = (
            "MassDetermination::IncludesNonExperimental"
            if data["includes_nonexperimental"]
            else "MassDetermination::Evaluated"
        )
        lines.extend(
            [
                "    Isotope {",
                f"        atomic_number: {z},",
                f"        mass_number: {mass_number},",
                f"        neutron_count: {neutron_count},",
                "        atomic_mass: AtomicMass {",
                f"            mass_u: {rust_float(data['mass'])},",
                f"            uncertainty_u: {rust_option_float(data['uncertainty'])},",
                f"            determination: {determination},",
                "        },",
                f"        natural_abundance: {abundance_rust},",
                "    },",
            ]
        )

    lines.extend(
        [
            "];",
            "",
            "/// `(start, len)` ranges into [`ISOTOPES`], indexed by atomic number.",
            "/// Index zero is empty because element zero is not part of this dataset.",
            "pub(crate) const ISOTOPE_RANGES: [(usize, usize); 119] = [",
        ]
    )
    for z in range(119):
        start, count = ranges[z]
        lines.append(f"    ({start}, {count}),")
    lines.extend(["];", ""])

    if natural_element_count != 84:
        raise RuntimeError(f"expected 84 elements with representative abundance, got {natural_element_count}")
    if natural_isotope_count != 289:
        raise RuntimeError(f"expected 289 naturally represented isotopes, got {natural_isotope_count}")

    return "\n".join(lines)


def main() -> int:
    generated = generate()
    OUTPUT.write_text(generated, encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT} ({len(generated.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
