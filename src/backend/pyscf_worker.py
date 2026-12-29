"""Machine-readable PySCF worker for interactive-qc.

Protocol/interface version 2
----------------------------
The worker reads one UTF-8 encoded JSON object from standard input. The object
must contain ``"schema_version": 2`` and one of these commands:

* ``"probe"``: import PySCF and inspect enough of the installation to verify
  that the pinned method identifier, hydrogen def2-SVP basis data, and Kohn-Sham
  object construction are available. This is availability evidence only, not
  numerical validation.
* ``"single_point"``: run one B3LYP/def2-SVP single-point calculation.

A probe request has exactly this shape::

    {
      "schema_version": 2,
      "command": "probe",
      "method": {"xc": "b3lyp", "basis": "def2-SVP", "dft_grid": {"level": 3, "grid_response": true, "prune": "nwchem_prune"}}
    }

A single-point request has exactly this shape::

    {
      "schema_version": 2,
      "command": "single_point",
      "atoms": [
        {
          "index": 0,
          "atomic_number": 1,
          "symbol": "H",
          "position_angstrom": [0.0, 0.0, 0.0]
        }
      ],
      "total_charge_e": 0,
      "multiplicity": 2,
      "spin": 1,
      "electron_count": 1,
      "method": {"xc": "b3lyp", "basis": "def2-SVP", "dft_grid": {"level": 3, "grid_response": true, "prune": "nwchem_prune"}},
      "scf": {"conv_tol": 1e-9, "max_cycle": 100},
      "resources": {"max_memory_mb": 1000, "omp_threads": 1}
    }

``spin`` is PySCF's ``mol.spin`` value, ``N_alpha - N_beta``. In the simple
mapping used by the Rust interface it is also the number of unpaired electrons
and multiplicity minus one. Positions are angstroms. Returned energies are
hartree and returned nuclear gradients are hartree/bohr; this worker deliberately
does not convert gradients to forces. ``dft_grid.grid_response`` is required to
be true because PySCF otherwise omits the response of the atom-centered numerical
integration grid in its default DFT nuclear gradients. ``dft_grid.prune`` is an
explicit nullable pruning setting: the string ``"nwchem_prune"`` selects PySCF's
documented default pruning callable, while JSON null represents PySCF's Python
``None`` setting and disables grid pruning. Other pruning callables are not
implemented in protocol version 2.

Every response is exactly one UTF-8 JSON document on stdout. The response echoes
the complete decoded request, reports Python/PySCF provenance, uses explicit unit
identifiers, and uses nullable fields rather than omitting required top-level
keys. A converged single point has kind ``"single_point_result"``. Nonconvergence
and all other failures have kind ``"error"`` with a stable error category; no
unconverged energy or gradient is returned as usable output.

All failures handled by this script are represented in that JSON response and use
exit status zero. A nonzero exit status therefore means the Python interpreter or
a native library failed before the worker could produce/write the structured
response (for example, a hard crash or an unrecoverable stdout failure). PySCF,
logger, warning, and native-library output produced while work is running is
captured at both the Python and operating-system file-descriptor levels and is
reported only as bounded tail diagnostic text, never as unstructured stdout.

PySCF reads optional global configuration files at import time. To prevent an
ambient home-directory or working-directory configuration from silently changing
results, the worker imports PySCF with ``PYSCF_CONFIG_FILE`` pointing at an
empty temporary configuration file. This is deliberate configuration isolation,
not a claim that PySCF results are deterministic or validated.

PySCF core is distributed under the Apache-2.0 license. This provenance statement
is not a scientific-validation claim and does not assert support beyond the exact
method/protocol implemented here.
"""

from __future__ import annotations

import codecs
import copy
import json
import math
import os
import platform
import sys
import tempfile
import threading
import time
import traceback
from collections import deque
from contextlib import contextmanager
from typing import Any

INTERFACE_VERSION = 2
COMMAND_PROBE = "probe"
COMMAND_SINGLE_POINT = "single_point"

KIND_PROBE_RESULT = "probe_result"
KIND_SINGLE_POINT_RESULT = "single_point_result"
KIND_ERROR = "error"

XC = "b3lyp"
BASIS = "def2-SVP"
WORKER_PROTOCOL = "pyscf-worker-json/2"
PRUNE_NWCHEM = "nwchem_prune"
SUPPORTED_GRID_PRUNE_IDENTIFIERS = frozenset({PRUNE_NWCHEM})
LICENSE_NOTE = (
    "PySCF core is distributed under Apache-2.0; this worker reports execution "
    "provenance only and does not claim scientific validation"
)

DEFAULT_CONV_TOL = 1e-9
DEFAULT_MAX_CYCLE = 100
DEFAULT_MAX_MEMORY_MB = 1000
DEFAULT_OMP_THREADS = 1

MAX_CAPTURE_CHARS = 4000
MAX_TRACEBACK_CHARS = 4000
MAX_ERROR_CHARS = 2000
CAPTURE_READ_CHUNK_BYTES = 8192
CAPTURE_READER_JOIN_SECONDS = 2.0

# Element identity table used only to reject ambiguous/inconsistent input before
# constructing a PySCF molecule. It is not a claim that def2-SVP or this method
# supports every element listed here.
ELEMENT_SYMBOLS = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)

ERROR_CATEGORIES = {
    "invalid_request",
    "unsupported_input",
    "import_error",
    "backend_failure",
    "non_converged",
    "internal_error",
}


class WorkerFailure(Exception):
    """A categorized failure that can be represented in the JSON response."""

    def __init__(
        self,
        category: str,
        message: str,
        *,
        stage: str | None = None,
        traceback_text: str | None = None,
    ) -> None:
        super().__init__(message)
        if category not in ERROR_CATEGORIES:
            raise ValueError(f"unknown worker error category {category!r}")
        self.category = category
        self.message = message
        self.stage = stage
        self.traceback_text = traceback_text


class _StreamCapture:
    """Drain one capture pipe into a bounded decoded-character tail.

    The pipe read descriptor is owned by this object. Once the reader thread
    starts it closes that descriptor itself; if startup fails, cleanup closes it
    directly. Only the tail and the total decoded character count are retained,
    so memory use is independent of the amount written by PySCF or native code.
    """

    def __init__(self, read_fd: int, stream_name: str) -> None:
        self._read_fd = read_fd
        self._read_fd_closed = False
        self._started = False
        self._tail_parts: deque[str] = deque()
        self._tail_chars = 0
        self._total_chars = 0
        self._read_error: str | None = None
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._drain,
            name=f"interactive-qc-pyscf-{stream_name}-capture",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()
        self._started = True

    def _close_read_fd(self) -> None:
        if self._read_fd_closed:
            return
        self._read_fd_closed = True
        try:
            os.close(self._read_fd)
        except OSError:
            pass

    def _record(self, text: str) -> None:
        if not text:
            return
        text_len = len(text)
        with self._lock:
            self._total_chars += text_len
            self._tail_parts.append(text)
            self._tail_chars += text_len
            excess = self._tail_chars - MAX_CAPTURE_CHARS
            while excess > 0:
                first = self._tail_parts[0]
                first_len = len(first)
                if first_len <= excess:
                    self._tail_parts.popleft()
                    self._tail_chars -= first_len
                    excess -= first_len
                else:
                    self._tail_parts[0] = first[excess:]
                    self._tail_chars -= excess
                    excess = 0

    def _drain(self) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            while True:
                chunk = os.read(self._read_fd, CAPTURE_READ_CHUNK_BYTES)
                if not chunk:
                    break
                self._record(decoder.decode(chunk, final=False))
            self._record(decoder.decode(b"", final=True))
        except Exception as exc:
            with self._lock:
                self._read_error = bounded_text(
                    f"{type(exc).__name__}: {exc}", MAX_ERROR_CHARS
                )
        finally:
            self._close_read_fd()

    def discard(self) -> None:
        if self._started:
            self._thread.join(CAPTURE_READER_JOIN_SECONDS)
        else:
            self._close_read_fd()

    def finish(self) -> str:
        if not self._started:
            self._close_read_fd()
            return ""

        self._thread.join(CAPTURE_READER_JOIN_SECONDS)
        incomplete = self._thread.is_alive()
        with self._lock:
            tail = "".join(self._tail_parts)
            total_chars = self._total_chars
            read_error = self._read_error

        omitted = max(0, total_chars - len(tail))
        if omitted:
            # Keep the established suffix-style truncation metadata while
            # retaining the diagnostic tail rather than the prefix.
            text = f"{tail}... [truncated {omitted} characters]"
        else:
            text = tail

        notes = []
        if incomplete:
            notes.append("reader did not finish before capture cleanup")
        if read_error is not None:
            notes.append(f"read error: {read_error}")
        if notes:
            note_text = bounded_text("; ".join(notes), MAX_ERROR_CHARS)
            text = f"{text}\n[capture diagnostic incomplete: {note_text}]"
        return text


def _make_capture_pipe(stream_name: str) -> tuple[_StreamCapture, int]:
    read_fd, write_fd = os.pipe()
    try:
        return _StreamCapture(read_fd, stream_name), write_fd
    except BaseException:
        try:
            os.close(read_fd)
        except OSError:
            pass
        try:
            os.close(write_fd)
        except OSError:
            pass
        raise


class CapturedStreams:
    """Capture stdout/stderr, including output written directly to fds 1/2.

    PySCF's Python loggers normally honor ``sys.stdout``, while native helper
    libraries can write to process file descriptors instead. Redirecting both
    descriptors to independently drained pipes prevents either form of
    incidental output from contaminating the one machine-readable stdout
    document. The draining threads avoid the deadlock an undrained pipe could
    create and retain only bounded tails, so a runaway writer cannot exhaust
    memory or disk through capture output.
    """

    def __init__(self) -> None:
        self.stdout = ""
        self.stderr = ""
        self._stdout_fd: int | None = None
        self._stderr_fd: int | None = None
        self._saved_stdout_fd: int | None = None
        self._saved_stderr_fd: int | None = None
        self._stdout_write_fd: int | None = None
        self._stderr_write_fd: int | None = None
        self._stdout_capture: _StreamCapture | None = None
        self._stderr_capture: _StreamCapture | None = None

    def __enter__(self) -> "CapturedStreams":
        sys.stdout.flush()
        sys.stderr.flush()
        self._stdout_fd = sys.stdout.fileno()
        self._stderr_fd = sys.stderr.fileno()
        try:
            self._saved_stdout_fd = os.dup(self._stdout_fd)
            self._saved_stderr_fd = os.dup(self._stderr_fd)
            self._stdout_capture, self._stdout_write_fd = _make_capture_pipe(
                "stdout"
            )
            self._stderr_capture, self._stderr_write_fd = _make_capture_pipe(
                "stderr"
            )
            self._stdout_capture.start()
            self._stderr_capture.start()
            os.dup2(self._stdout_write_fd, self._stdout_fd)
            os.dup2(self._stderr_write_fd, self._stderr_fd)
        except BaseException:
            self._close_pipe_write_fds()
            try:
                self._restore_file_descriptors()
            finally:
                self._close_resources(read_output=False)
            raise
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, exc_traceback: Any) -> bool:
        try:
            try:
                sys.stdout.flush()
            finally:
                sys.stderr.flush()
        finally:
            try:
                self._restore_file_descriptors()
            finally:
                self._close_resources(read_output=True)
        # Never suppress an exception raised inside the captured block.
        return False

    def _restore_file_descriptors(self) -> None:
        first_error: BaseException | None = None
        if self._saved_stdout_fd is not None and self._stdout_fd is not None:
            try:
                os.dup2(self._saved_stdout_fd, self._stdout_fd)
            except BaseException as exc:
                first_error = exc
        if self._saved_stderr_fd is not None and self._stderr_fd is not None:
            try:
                os.dup2(self._saved_stderr_fd, self._stderr_fd)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def _close_pipe_write_fds(self) -> None:
        write_fds = (self._stdout_write_fd, self._stderr_write_fd)
        self._stdout_write_fd = None
        self._stderr_write_fd = None
        for write_fd in write_fds:
            if write_fd is not None:
                try:
                    os.close(write_fd)
                except OSError:
                    pass

    def _close_resources(self, *, read_output: bool) -> None:
        self._close_pipe_write_fds()
        stdout_capture = self._stdout_capture
        stderr_capture = self._stderr_capture
        self._stdout_capture = None
        self._stderr_capture = None
        try:
            if read_output:
                if stdout_capture is not None:
                    self.stdout = stdout_capture.finish()
                if stderr_capture is not None:
                    self.stderr = stderr_capture.finish()
            else:
                if stdout_capture is not None:
                    stdout_capture.discard()
                if stderr_capture is not None:
                    stderr_capture.discard()
        finally:
            for saved_fd in (self._saved_stdout_fd, self._saved_stderr_fd):
                if saved_fd is not None:
                    try:
                        os.close(saved_fd)
                    except OSError:
                        pass
            self._saved_stdout_fd = None
            self._saved_stderr_fd = None


@contextmanager
def isolated_pyscf_config() -> Any:
    """Import/run PySCF with an explicitly empty configuration file."""

    old_value_present = "PYSCF_CONFIG_FILE" in os.environ
    old_value = os.environ.get("PYSCF_CONFIG_FILE")
    with tempfile.TemporaryDirectory(prefix="interactive-qc-pyscf-conf-") as directory:
        config_path = os.path.join(directory, "empty_pyscf_conf.py")
        with open(config_path, "w", encoding="utf-8") as config_file:
            config_file.write(
                "# Intentionally empty: interactive-qc isolates PySCF from ambient user configuration.\n"
            )
        os.environ["PYSCF_CONFIG_FILE"] = config_path
        try:
            yield
        finally:
            if old_value_present:
                os.environ["PYSCF_CONFIG_FILE"] = old_value  # type: ignore[assignment]
            else:
                os.environ.pop("PYSCF_CONFIG_FILE", None)


def bounded_text(value: Any, limit: int = MAX_CAPTURE_CHARS) -> str:
    """Return a string bounded in length, with explicit truncation metadata."""

    text = str(value)
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}... [truncated {omitted} characters]"


def exception_traceback(exc: BaseException) -> str:
    return bounded_text(
        "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__, limit=8)
        ),
        MAX_TRACEBACK_CHARS,
    )


def classified_exception(exc: BaseException, *, stage: str) -> WorkerFailure:
    """Map a PySCF exception to the most honest stable error category."""

    detail = f"{type(exc).__name__}: {exc}"
    traceback_text = exception_traceback(exc)
    if stage == "import_pyscf":
        return WorkerFailure(
            "import_error",
            f"could not import PySCF or one of its required Python modules: {detail}",
            stage=stage,
            traceback_text=traceback_text,
        )
    if stage in {"molecule_build", "scf_construct"} and isinstance(
        exc, (ValueError, TypeError, KeyError, RuntimeError)
    ):
        return WorkerFailure(
            "unsupported_input",
            "PySCF rejected the molecule, charge/spin state, or def2-SVP basis "
            f"during {stage}: {detail}",
            stage=stage,
            traceback_text=traceback_text,
        )
    return WorkerFailure(
        "backend_failure",
        f"PySCF failed during {stage}: {detail}",
        stage=stage,
        traceback_text=traceback_text,
    )


def require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise WorkerFailure(
            "invalid_request", f"{name} must be a JSON object", stage="validate_request"
        )
    return value


def require_exact_keys(mapping: dict[str, Any], allowed: set[str], name: str) -> None:
    actual = set(mapping)
    missing = sorted(allowed - actual)
    extra = sorted(actual - allowed)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing keys {missing}")
        if extra:
            parts.append(f"unexpected keys {extra}")
        raise WorkerFailure(
            "invalid_request",
            f"{name} has the wrong object shape ({'; '.join(parts)})",
            stage="validate_request",
        )


def require_integer(
    value: Any,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise WorkerFailure(
            "invalid_request", f"{name} must be an integer", stage="validate_request"
        )
    if minimum is not None and value < minimum:
        raise WorkerFailure(
            "invalid_request",
            f"{name} must be at least {minimum}",
            stage="validate_request",
        )
    if maximum is not None and value > maximum:
        raise WorkerFailure(
            "invalid_request",
            f"{name} must be at most {maximum}",
            stage="validate_request",
        )
    return value


def require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkerFailure(
            "invalid_request", f"{name} must be a finite number", stage="validate_request"
        )
    result = float(value)
    if not math.isfinite(result):
        raise WorkerFailure(
            "invalid_request", f"{name} must be finite", stage="validate_request"
        )
    return result


def validate_method(method_value: Any) -> tuple[int, str | None]:
    method = require_mapping(method_value, "method")
    require_exact_keys(method, {"xc", "basis", "dft_grid"}, "method")
    if method["xc"] != XC:
        raise WorkerFailure(
            "unsupported_input",
            "method.xc must be exactly 'b3lyp'; no other method is implemented in protocol version 2",
            stage="validate_request",
        )
    if method["basis"] != BASIS:
        raise WorkerFailure(
            "unsupported_input",
            "method.basis must be exactly 'def2-SVP'; no other basis is implemented in protocol version 2",
            stage="validate_request",
        )
    grid = require_mapping(method["dft_grid"], "method.dft_grid")
    require_exact_keys(grid, {"level", "grid_response", "prune"}, "method.dft_grid")
    if grid["grid_response"] is not True:
        raise WorkerFailure(
            "unsupported_input",
            "method.dft_grid.grid_response must be exactly true; omitting the numerical-grid response in nuclear gradients is not implemented in protocol version 2",
            stage="validate_request",
        )
    prune = grid["prune"]
    if prune is not None:
        if not isinstance(prune, str):
            raise WorkerFailure(
                "invalid_request",
                "method.dft_grid.prune must be a string pruning identifier or explicit null for PySCF None",
                stage="validate_request",
            )
        if prune not in SUPPORTED_GRID_PRUNE_IDENTIFIERS:
            raise WorkerFailure(
                "unsupported_input",
                "method.dft_grid.prune must be exactly 'nwchem_prune' or null in protocol version 2; other PySCF pruning callables are not implemented",
                stage="validate_request",
            )
    grid_level = require_integer(
        grid["level"], "method.dft_grid.level", minimum=0, maximum=9
    )
    return grid_level, prune


def validate_scf_settings(scf_value: Any) -> tuple[float, int]:
    scf = require_mapping(scf_value, "scf")
    require_exact_keys(scf, {"conv_tol", "max_cycle"}, "scf")
    conv_tol = require_finite_float(scf["conv_tol"], "scf.conv_tol")
    max_cycle = require_integer(scf["max_cycle"], "scf.max_cycle", minimum=1)
    if conv_tol <= 0.0:
        raise WorkerFailure(
            "invalid_request", "scf.conv_tol must be positive", stage="validate_request"
        )
    return conv_tol, max_cycle


def validate_resources(resources_value: Any) -> tuple[float, int]:
    resources = require_mapping(resources_value, "resources")
    require_exact_keys(resources, {"max_memory_mb", "omp_threads"}, "resources")
    max_memory_mb = require_finite_float(
        resources["max_memory_mb"], "resources.max_memory_mb"
    )
    omp_threads = require_integer(
        resources["omp_threads"], "resources.omp_threads", minimum=1, maximum=1024
    )
    if max_memory_mb <= 0.0:
        raise WorkerFailure(
            "invalid_request",
            "resources.max_memory_mb must be positive",
            stage="validate_request",
        )
    return max_memory_mb, omp_threads


def validate_atoms(atoms_value: Any) -> list[dict[str, Any]]:
    if not isinstance(atoms_value, list):
        raise WorkerFailure(
            "invalid_request", "atoms must be an array", stage="validate_request"
        )
    if not atoms_value:
        raise WorkerFailure(
            "unsupported_input",
            "PySCF single-point input must contain at least one atom",
            stage="validate_request",
        )

    atoms: list[dict[str, Any]] = []
    for expected_index, atom_value in enumerate(atoms_value):
        name = f"atoms[{expected_index}]"
        atom = require_mapping(atom_value, name)
        require_exact_keys(
            atom,
            {"index", "atomic_number", "symbol", "position_angstrom"},
            name,
        )
        index = require_integer(atom["index"], f"{name}.index", minimum=0)
        if index != expected_index:
            raise WorkerFailure(
                "invalid_request",
                f"{name}.index is {index}, expected exactly {expected_index}; atom ordering must be explicit and stable",
                stage="validate_request",
            )
        atomic_number = require_integer(
            atom["atomic_number"], f"{name}.atomic_number", minimum=1, maximum=118
        )
        symbol = atom["symbol"]
        if not isinstance(symbol, str):
            raise WorkerFailure(
                "invalid_request",
                f"{name}.symbol must be a string",
                stage="validate_request",
            )
        canonical = ELEMENT_SYMBOLS[atomic_number - 1]
        if symbol != canonical:
            raise WorkerFailure(
                "unsupported_input",
                f"{name} has element symbol {symbol!r} but atomic number {atomic_number} is {canonical!r}; nuclear identity is ambiguous",
                stage="validate_request",
            )
        position_value = atom["position_angstrom"]
        if not isinstance(position_value, list) or len(position_value) != 3:
            raise WorkerFailure(
                "invalid_request",
                f"{name}.position_angstrom must be a three-element array",
                stage="validate_request",
            )
        position = [
            require_finite_float(
                component, f"{name}.position_angstrom[{axis}]"
            )
            for axis, component in enumerate(position_value)
        ]
        atoms.append(
            {
                "index": index,
                "atomic_number": atomic_number,
                "symbol": symbol,
                "position": (position[0], position[1], position[2]),
            }
        )

    # Exactly coincident nuclei make the point-nucleus Coulomb repulsion
    # singular. Near-degeneracy is not rejected here; exact coincidence is an
    # unsupported nuclear state rather than a numerical accuracy problem.
    for left in range(len(atoms)):
        for right in range(left + 1, len(atoms)):
            if atoms[left]["position"] == atoms[right]["position"]:
                raise WorkerFailure(
                    "unsupported_input",
                    "atoms "
                    f"{left} and {right} have exactly coincident nuclei; the point-nucleus repulsion is singular",
                    stage="validate_nuclear_state",
                )
    return atoms


def validate_probe_request(request: dict[str, Any]) -> dict[str, Any]:
    require_exact_keys(request, {"schema_version", "command", "method"}, "request")
    grid_level, grid_prune = validate_method(request["method"])
    return {"grid_level": grid_level, "grid_prune": grid_prune}


def validate_single_point_request(request: dict[str, Any]) -> dict[str, Any]:
    require_exact_keys(
        request,
        {
            "schema_version",
            "command",
            "atoms",
            "total_charge_e",
            "multiplicity",
            "spin",
            "electron_count",
            "method",
            "scf",
            "resources",
        },
        "request",
    )
    atoms = validate_atoms(request["atoms"])
    grid_level, grid_prune = validate_method(request["method"])
    conv_tol, max_cycle = validate_scf_settings(request["scf"])
    max_memory_mb, omp_threads = validate_resources(request["resources"])

    total_charge = require_integer(
        request["total_charge_e"],
        "total_charge_e",
        minimum=-(2**31),
        maximum=2**31 - 1,
    )
    multiplicity = require_integer(
        request["multiplicity"], "multiplicity", minimum=0, maximum=2**32 - 1
    )
    spin = require_integer(request["spin"], "spin", minimum=0, maximum=2**32 - 1)
    electron_count = require_integer(
        request["electron_count"], "electron_count", minimum=0, maximum=2**64 - 1
    )

    nuclear_charge = sum(atom["atomic_number"] for atom in atoms)
    derived_electron_count = nuclear_charge - total_charge
    if derived_electron_count != electron_count:
        raise WorkerFailure(
            "invalid_request",
            "electron_count is internally inconsistent: sum(Z)-total_charge_e="
            f"{derived_electron_count}, but electron_count={electron_count}",
            stage="validate_electronic_state",
        )
    if electron_count <= 0:
        raise WorkerFailure(
            "unsupported_input",
            "the requested total charge leaves no electrons; PySCF cannot run a zero-electron electronic structure calculation",
            stage="validate_electronic_state",
        )
    if multiplicity < 1:
        raise WorkerFailure(
            "unsupported_input",
            "spin multiplicity must be at least 1",
            stage="validate_electronic_state",
        )
    if spin != multiplicity - 1:
        raise WorkerFailure(
            "invalid_request",
            "spin must equal multiplicity-1 in the protocol's explicit simple spin mapping",
            stage="validate_electronic_state",
        )
    if spin > electron_count or (electron_count - spin) % 2 != 0:
        raise WorkerFailure(
            "unsupported_input",
            "total charge and spin are incompatible: integer N_alpha/N_beta require "
            f"N_alpha+N_beta={electron_count} and N_alpha-N_beta={spin}",
            stage="validate_electronic_state",
        )

    return {
        "atoms": atoms,
        "total_charge": total_charge,
        "multiplicity": multiplicity,
        "spin": spin,
        "electron_count": electron_count,
        "grid_level": grid_level,
        "grid_prune": grid_prune,
        "conv_tol": conv_tol,
        "max_cycle": max_cycle,
        "max_memory_mb": max_memory_mb,
        "omp_threads": omp_threads,
    }


def finite_or_none(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def nonnegative_int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if result >= 0 else None


def require_finite_array(array: Any, shape: tuple[int, ...], label: str) -> Any:
    import numpy

    try:
        values = numpy.asarray(array, dtype=float)
    except Exception as exc:
        raise WorkerFailure(
            "backend_failure",
            f"PySCF returned {label} that cannot be converted to a float array: {type(exc).__name__}: {exc}",
            stage=label,
            traceback_text=exception_traceback(exc),
        ) from exc
    if values.shape != shape:
        raise WorkerFailure(
            "backend_failure",
            f"PySCF returned {label} with shape {values.shape}, expected {shape}",
            stage=label,
        )
    if not numpy.all(numpy.isfinite(values)):
        raise WorkerFailure(
            "backend_failure",
            f"PySCF returned non-finite values in {label}",
            stage=label,
        )
    return values


def method_result(
    grid_level: int, grid_prune: str | None, scf_type: str | None
) -> dict[str, Any]:
    return {
        "xc": XC,
        "basis": BASIS,
        "scf_type": scf_type,
        "dft_grid": {
            "level": grid_level,
            "grid_response": True,
            "prune": grid_prune,
        },
    }


def configure_dft_grid(
    mf: Any, dft: Any, grid_level: int, grid_prune: str | None
) -> None:
    """Apply and verify the protocol's explicit numerical-grid settings."""

    mf.grids.level = grid_level
    if grid_prune is None:
        expected_prune = None
    elif grid_prune == PRUNE_NWCHEM:
        # In PySCF 2.15.1 this is the documented default callable. Assigning it
        # explicitly preserves existing numerical behavior while removing any
        # ambiguity about whether pruning was merely implicit provenance.
        expected_prune = getattr(dft, PRUNE_NWCHEM)
    else:
        # validate_method rejects every other value before execution. This branch
        # is a defensive internal invariant, not compatibility coercion.
        raise WorkerFailure(
            "internal_error",
            f"validated grid pruning identifier {grid_prune!r} has no implemented resolver",
            stage="scf_construct",
        )

    if grid_prune is not None and not callable(expected_prune):
        raise WorkerFailure(
            "backend_failure",
            f"PySCF dft.{grid_prune} is not callable, so the explicit grid-pruning setting cannot be applied",
            stage="scf_construct",
        )
    mf.grids.prune = expected_prune
    if mf.grids.prune is not expected_prune:
        raise WorkerFailure(
            "backend_failure",
            "PySCF did not retain the explicitly configured grids.prune setting; refusing to report unprovenanced numerical behavior",
            stage="scf_construct",
        )


def symmetric_mayer_bond_order(mol: Any, density_matrix: Any, numpy: Any) -> Any:
    """Evaluate each unordered Mayer atom pair once and mirror that same float.

    Mayer bond orders are mathematically symmetric. PySCF's dense aggregation
    evaluates the two transpose blocks in different floating-point reduction
    orders, which can leave one-ulp differences in supposedly equal entries.
    This routine does not average or choose between those two conflicting dense
    outputs: it never constructs them. It evaluates the defining sum once per
    unordered atom pair and writes exactly that scalar to both transpose slots.
    """

    overlap = mol.intor_symmetric("int1e_ovlp")
    density = numpy.asarray(density_matrix)
    ao_count = int(mol.nao_nr())
    if density.ndim == 2 and density.shape == (ao_count, ao_count):
        # Closed-shell RKS supplies the total density. PySCF's Mayer formula is
        # expressed in spin densities, which are exactly half of that total.
        spin_densities = (density * 0.5, density * 0.5)
    elif density.ndim == 3 and density.shape == (2, ao_count, ao_count):
        spin_densities = (density[0], density[1])
    else:
        raise WorkerFailure(
            "backend_failure",
            f"PySCF returned a density matrix with shape {density.shape}, expected RKS ({ao_count}, {ao_count}) or UKS (2, {ao_count}, {ao_count})",
            stage="bond_order",
        )

    density_overlap = [numpy.dot(spin_density, overlap) for spin_density in spin_densities]
    slices = mol.aoslice_by_atom()
    atom_count = int(mol.natm)
    bond_order = numpy.zeros((atom_count, atom_count), dtype=float)
    for first_atom in range(atom_count):
        first_ao0 = int(slices[first_atom, 2])
        first_ao1 = int(slices[first_atom, 3])
        for second_atom in range(first_atom + 1, atom_count):
            second_ao0 = int(slices[second_atom, 2])
            second_ao1 = int(slices[second_atom, 3])
            value = 0.0
            for spin_density_overlap in density_overlap:
                forward_block = spin_density_overlap[first_ao0:first_ao1, second_ao0:second_ao1]
                reverse_block = spin_density_overlap[second_ao0:second_ao1, first_ao0:first_ao1]
                value += 2.0 * float(numpy.sum(forward_block * reverse_block.T))
            bond_order[first_atom, second_atom] = value
            bond_order[second_atom, first_atom] = value
    return bond_order


def configure_thread_environment(omp_threads: int) -> None:
    # PySCF's native libraries use OpenMP. On the initial Windows wheel, nested
    # per-thread JK buffers can multiply memory use sharply in gradient runs.
    # The worker therefore makes the thread count explicit in both protocol and
    # process environment. The Rust adapter sets the same variables before
    # spawn; setting them here as well keeps direct worker invocations honest.
    value = str(omp_threads)
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = value


def import_pyscf_modules() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import numpy
        import pyscf
        from pyscf import dft, gto
        from pyscf.scf import analyze
    except Exception as exc:  # ImportError is not the only possible failure.
        raise classified_exception(exc, stage="import_pyscf") from exc
    return numpy, pyscf, gto, dft, analyze


def run_probe(parameters: dict[str, Any], provenance: dict[str, Any]) -> str:
    """Import PySCF and inspect minimal method/basis availability."""

    configure_thread_environment(DEFAULT_OMP_THREADS)
    with isolated_pyscf_config():
        _numpy, pyscf, gto, dft, _analyze = import_pyscf_modules()
        provenance["pyscf_version"] = str(pyscf.__version__)
        try:
            hydrogen = gto.M(
                atom=[["H", (0.0, 0.0, 0.0)]],
                unit="Angstrom",
                basis=BASIS,
                charge=0,
                spin=1,
                verbose=0,
            )
            if int(hydrogen.natm) != 1:
                raise RuntimeError(f"hydrogen probe built {hydrogen.natm} atoms")
            probe_mf = dft.UKS(hydrogen)
            probe_mf.xc = XC
            configure_dft_grid(
                probe_mf,
                dft,
                parameters["grid_level"],
                parameters["grid_prune"],
            )
            probe_mf.chkfile = None
        except WorkerFailure:
            raise
        except Exception as exc:
            raise classified_exception(exc, stage="molecule_build") from exc
    return str(pyscf.__version__)


def run_pyscf_single_point(
    parameters: dict[str, Any], provenance: dict[str, Any]
) -> dict[str, Any]:
    """Run the fixed B3LYP/def2-SVP calculation inside captured streams."""

    configure_thread_environment(parameters["omp_threads"])
    with isolated_pyscf_config():
        numpy, pyscf, gto, dft, _analyze = import_pyscf_modules()
        provenance["pyscf_version"] = str(pyscf.__version__)

        atom_input = [
            [atom["symbol"], atom["position"]] for atom in parameters["atoms"]
        ]
        try:
            mol = gto.M(
                atom=atom_input,
                unit="Angstrom",
                basis=BASIS,
                charge=parameters["total_charge"],
                spin=parameters["spin"],
                verbose=0,
                max_memory=parameters["max_memory_mb"],
            )
        except Exception as exc:
            raise classified_exception(exc, stage="molecule_build") from exc

        if int(mol.natm) != len(parameters["atoms"]):
            raise WorkerFailure(
                "backend_failure",
                f"PySCF built {mol.natm} atoms for {len(parameters['atoms'])} input atoms",
                stage="molecule_build",
            )
        if int(mol.nelectron) != parameters["electron_count"]:
            raise WorkerFailure(
                "backend_failure",
                "PySCF electron count differs from the validated protocol electron count: "
                f"{mol.nelectron} != {parameters['electron_count']}",
                stage="molecule_build",
            )

        scf_type = "RKS" if parameters["spin"] == 0 else "UKS"
        try:
            mf = dft.RKS(mol) if parameters["spin"] == 0 else dft.UKS(mol)
            mf.xc = XC
            mf.conv_tol = parameters["conv_tol"]
            mf.max_cycle = parameters["max_cycle"]
            mf.max_memory = parameters["max_memory_mb"]
            mf.verbose = 0
            # Checkpoint files are not part of this stateless JSON protocol.
            mf.chkfile = None
            configure_dft_grid(
                mf,
                dft,
                parameters["grid_level"],
                parameters["grid_prune"],
            )
        except WorkerFailure:
            raise
        except Exception as exc:
            raise classified_exception(exc, stage="scf_construct") from exc

        try:
            energy_raw = mf.kernel()
        except Exception as exc:
            raise classified_exception(exc, stage="scf") from exc

        converged = bool(getattr(mf, "converged", False))
        cycles = nonnegative_int_or_none(getattr(mf, "cycles", None))
        if cycles is None:
            raise WorkerFailure(
                "backend_failure",
                "PySCF did not report a valid nonnegative SCF cycle count",
                stage="scf",
            )
        convergence = {
            "converged": converged,
            "scf_cycles": cycles,
            "conv_tol": parameters["conv_tol"],
            "max_cycle": parameters["max_cycle"],
        }
        calculation: dict[str, Any] = {
            "convergence": convergence,
            "energy_hartree": None,
            "gradient_hartree_per_bohr": None,
            "bond_order_matrix": None,
            "bond_order_method": None,
            "bond_order_error": None,
            "spin_square": None,
            "spin_square_error": None,
            "scf_type": scf_type,
        }
        if not converged:
            return calculation

        energy = finite_or_none(energy_raw)
        if energy is None:
            raise WorkerFailure(
                "backend_failure",
                "PySCF reported convergence but returned a non-finite energy",
                stage="scf",
            )
        calculation["energy_hartree"] = energy

        try:
            gradient_method = mf.nuc_grad_method()
            # PySCF disables numerical-grid response terms by default. Those
            # terms are part of the derivative of the actually evaluated
            # atom-centered-grid DFT energy, so this protocol requires them.
            gradient_method.grid_response = True
            gradient_raw = gradient_method.kernel()
            gradient = require_finite_array(
                gradient_raw, (int(mol.natm), 3), "gradient_hartree_per_bohr"
            )
            calculation["gradient_hartree_per_bohr"] = gradient.tolist()
        except WorkerFailure:
            raise
        except Exception as exc:
            raise classified_exception(exc, stage="gradient") from exc

        # Mayer bond orders are useful downstream connectivity evidence but are
        # not part of the energy/gradient contraction. An analysis failure is
        # therefore explicit optional-data absence, not a fabricated matrix and
        # not a reason to discard an otherwise validated core result.
        try:
            density_matrix = mf.make_rdm1()
            bond_order_raw = symmetric_mayer_bond_order(mol, density_matrix, numpy)
            bond_order = require_finite_array(
                bond_order_raw, (int(mol.natm), int(mol.natm)), "bond_order_matrix"
            )
            calculation["bond_order_matrix"] = bond_order.tolist()
            calculation["bond_order_method"] = "mayer"
        except Exception as exc:
            calculation["bond_order_error"] = bounded_text(
                f"Mayer bond-order analysis unavailable: {type(exc).__name__}: {exc}",
                MAX_ERROR_CHARS,
            )

        # RKS returns the exact closed-shell singlet values in current PySCF;
        # UKS returns the unrestricted determinant's measured <S^2>. Either way,
        # only values actually returned by PySCF are serialized.
        try:
            s2_value, multiplicity_value = mf.spin_square()
            s2_float = finite_or_none(s2_value)
            multiplicity_float = finite_or_none(multiplicity_value)
            if s2_float is None or multiplicity_float is None:
                raise ValueError("spin_square returned a non-finite value")
            calculation["spin_square"] = {
                "s2": s2_float,
                "multiplicity": multiplicity_float,
            }
        except Exception as exc:
            calculation["spin_square_error"] = bounded_text(
                f"spin_square diagnostic unavailable: {type(exc).__name__}: {exc}",
                MAX_ERROR_CHARS,
            )

        return calculation


def empty_analysis() -> dict[str, Any]:
    return {
        "bond_order_method": None,
        "bond_order_error": None,
        "spin_square": None,
        "spin_square_error": None,
    }


def empty_diagnostics() -> dict[str, Any]:
    return {
        "stdout": "",
        "stderr": "",
        "elapsed_seconds": 0.0,
    }


def provenance_object(pyscf_version: str | None = None) -> dict[str, Any]:
    return {
        "pyscf_version": pyscf_version,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "worker_path": os.path.abspath(__file__),
        "worker_protocol": WORKER_PROTOCOL,
        "license_note": LICENSE_NOTE,
    }


def units_object() -> dict[str, str]:
    return {
        "positions": "angstrom",
        "energy": "hartree",
        "gradient": "hartree/bohr",
    }


def base_response(
    command: str | None,
    kind: str,
    success: bool,
    input_echo: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "schema_version": INTERFACE_VERSION,
        "kind": kind,
        "command": command,
        "success": success,
        "input_echo": copy.deepcopy(input_echo),
        "units": units_object(),
        "provenance": provenance_object(),
        "method": None,
        "convergence": None,
        "energy_hartree": None,
        "gradient_hartree_per_bohr": None,
        "bond_order_matrix": None,
        "analysis": empty_analysis(),
        "diagnostics": empty_diagnostics(),
        "error": None,
    }


def apply_capture(response: dict[str, Any], capture: CapturedStreams | None) -> None:
    if capture is not None:
        # CapturedStreams already returns independently bounded tails with their
        # truncation metadata. Applying bounded_text again would treat that
        # metadata as captured content and could truncate it a second time.
        response["diagnostics"]["stdout"] = capture.stdout
        response["diagnostics"]["stderr"] = capture.stderr


def make_error_response(
    command: str | None,
    input_echo: dict[str, Any] | None,
    failure: WorkerFailure,
    *,
    capture: CapturedStreams | None = None,
    pyscf_version: str | None = None,
    method: dict[str, Any] | None = None,
    convergence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    response = base_response(command, KIND_ERROR, False, input_echo)
    response["provenance"]["pyscf_version"] = pyscf_version
    response["method"] = method
    response["convergence"] = convergence
    apply_capture(response, capture)
    response["error"] = {
        "category": failure.category,
        "message": bounded_text(failure.message, MAX_ERROR_CHARS),
        "stage": failure.stage,
        "traceback": failure.traceback_text,
    }
    return response


def handle_probe(request: dict[str, Any]) -> dict[str, Any]:
    input_echo = copy.deepcopy(request)
    try:
        parameters = validate_probe_request(request)
    except WorkerFailure as failure:
        return make_error_response(COMMAND_PROBE, input_echo, failure)

    capture = CapturedStreams()
    provenance: dict[str, Any] = {"pyscf_version": None}
    try:
        with capture:
            pyscf_version = run_probe(parameters, provenance)
    except WorkerFailure as failure:
        return make_error_response(
            COMMAND_PROBE,
            input_echo,
            failure,
            capture=capture,
            pyscf_version=provenance["pyscf_version"],
        )
    except Exception as exc:
        failure = WorkerFailure(
            "internal_error",
            f"unexpected probe failure: {type(exc).__name__}: {exc}",
            stage="probe",
            traceback_text=exception_traceback(exc),
        )
        return make_error_response(
            COMMAND_PROBE,
            input_echo,
            failure,
            capture=capture,
            pyscf_version=provenance["pyscf_version"],
        )

    response = base_response(COMMAND_PROBE, KIND_PROBE_RESULT, True, input_echo)
    response["provenance"]["pyscf_version"] = pyscf_version
    response["method"] = method_result(
        parameters["grid_level"], parameters["grid_prune"], None
    )
    apply_capture(response, capture)
    return response


def handle_single_point(request: dict[str, Any]) -> dict[str, Any]:
    input_echo = copy.deepcopy(request)
    try:
        parameters = validate_single_point_request(request)
    except WorkerFailure as failure:
        return make_error_response(COMMAND_SINGLE_POINT, input_echo, failure)

    scf_type = "RKS" if parameters["spin"] == 0 else "UKS"
    method = method_result(
        parameters["grid_level"], parameters["grid_prune"], scf_type
    )
    capture = CapturedStreams()
    provenance: dict[str, Any] = {"pyscf_version": None}
    try:
        with capture:
            calculation = run_pyscf_single_point(parameters, provenance)
    except WorkerFailure as failure:
        return make_error_response(
            COMMAND_SINGLE_POINT,
            input_echo,
            failure,
            capture=capture,
            pyscf_version=provenance["pyscf_version"],
            method=method,
        )
    except Exception as exc:
        failure = WorkerFailure(
            "internal_error",
            f"unexpected worker failure: {type(exc).__name__}: {exc}",
            stage="worker",
            traceback_text=exception_traceback(exc),
        )
        return make_error_response(
            COMMAND_SINGLE_POINT,
            input_echo,
            failure,
            capture=capture,
            pyscf_version=provenance["pyscf_version"],
            method=method,
        )

    convergence = calculation["convergence"]
    if not convergence["converged"]:
        failure = WorkerFailure(
            "non_converged",
            "SCF did not converge within "
            f"{parameters['max_cycle']} cycles at conv_tol={parameters['conv_tol']:.3e}",
            stage="scf",
        )
        return make_error_response(
            COMMAND_SINGLE_POINT,
            input_echo,
            failure,
            capture=capture,
            pyscf_version=provenance["pyscf_version"],
            method=method,
            convergence=convergence,
        )

    response = base_response(
        COMMAND_SINGLE_POINT, KIND_SINGLE_POINT_RESULT, True, input_echo
    )
    response["provenance"]["pyscf_version"] = provenance["pyscf_version"]
    response["method"] = method
    response["convergence"] = convergence
    response["energy_hartree"] = calculation["energy_hartree"]
    response["gradient_hartree_per_bohr"] = calculation[
        "gradient_hartree_per_bohr"
    ]
    response["bond_order_matrix"] = calculation["bond_order_matrix"]
    response["analysis"] = {
        "bond_order_method": calculation["bond_order_method"],
        "bond_order_error": calculation["bond_order_error"],
        "spin_square": calculation["spin_square"],
        "spin_square_error": calculation["spin_square_error"],
    }
    apply_capture(response, capture)
    return response


def reject_json_constant(value: str) -> Any:
    raise WorkerFailure(
        "invalid_request",
        f"JSON constant {value} is not valid finite numeric input in this protocol",
        stage="parse_request",
    )


def object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise WorkerFailure(
                "invalid_request",
                f"duplicate JSON object key {key!r} is ambiguous and rejected",
                stage="parse_request",
            )
        result[key] = value
    return result


def parse_request() -> dict[str, Any]:
    try:
        raw = sys.stdin.buffer.read()
    except Exception as exc:
        raise WorkerFailure(
            "internal_error",
            f"could not read standard input: {type(exc).__name__}: {exc}",
            stage="read_request",
            traceback_text=exception_traceback(exc),
        ) from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise WorkerFailure(
            "invalid_request",
            f"standard input is not valid UTF-8: {exc}",
            stage="parse_request",
        ) from exc
    if not text.strip():
        raise WorkerFailure(
            "invalid_request",
            "standard input is empty; exactly one JSON request object is required",
            stage="parse_request",
        )
    try:
        value = json.loads(
            text,
            parse_constant=reject_json_constant,
            object_pairs_hook=object_without_duplicate_keys,
        )
    except WorkerFailure:
        raise
    except json.JSONDecodeError as exc:
        raise WorkerFailure(
            "invalid_request",
            f"standard input is not exactly one valid JSON document: {exc}",
            stage="parse_request",
        ) from exc
    return require_mapping(value, "request")


def response_for_request(request: dict[str, Any]) -> dict[str, Any]:
    schema_version = request.get("schema_version")
    if schema_version != INTERFACE_VERSION:
        raise WorkerFailure(
            "invalid_request",
            "schema_version must be exactly 2 for this worker interface",
            stage="validate_request",
        )
    command = request.get("command")
    if command == COMMAND_PROBE:
        return handle_probe(request)
    if command == COMMAND_SINGLE_POINT:
        return handle_single_point(request)
    raise WorkerFailure(
        "invalid_request",
        "command must be exactly 'probe' or 'single_point'",
        stage="validate_request",
    )


def emit_response(response: dict[str, Any], started: float) -> None:
    response["diagnostics"]["elapsed_seconds"] = max(
        0.0, time.perf_counter() - started
    )
    try:
        encoded = json.dumps(
            response,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        # Do not write even a partial representation of the bad response. Build
        # a minimal constant-shaped internal-error document instead. If this
        # fallback itself cannot be encoded/written, the interpreter exits
        # nonzero as documented rather than emitting ambiguous stdout.
        fallback = base_response(response.get("command"), KIND_ERROR, False, None)
        fallback["diagnostics"]["elapsed_seconds"] = max(
            0.0, time.perf_counter() - started
        )
        fallback["error"] = {
            "category": "internal_error",
            "message": bounded_text(
                f"could not encode worker response as JSON: {exc}", MAX_ERROR_CHARS
            ),
            "stage": "encode_response",
            "traceback": None,
        }
        encoded = json.dumps(
            fallback,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    sys.stdout.write(encoded + "\n")
    sys.stdout.flush()


def main() -> int:
    started = time.perf_counter()
    command: str | None = None
    input_echo: dict[str, Any] | None = None
    try:
        request = parse_request()
        input_echo = copy.deepcopy(request)
        raw_command = request.get("command")
        command = raw_command if isinstance(raw_command, str) else None
        response = response_for_request(request)
    except WorkerFailure as failure:
        response = make_error_response(command, input_echo, failure)
    except Exception as exc:
        response = make_error_response(
            command,
            input_echo,
            WorkerFailure(
                "internal_error",
                f"unexpected top-level worker failure: {type(exc).__name__}: {exc}",
                stage="top_level",
                traceback_text=exception_traceback(exc),
            ),
        )
    emit_response(response, started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
