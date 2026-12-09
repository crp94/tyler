"""Loading and validating input GMT trajectories.

Ports the useful semantics of the frozen
``src/utils.py::process_temperature_input`` / ``validate_temperatures``
with TYLER conventions: validation failures raise
:class:`tyler.errors.DataError` instead of printing warnings (the legacy
soft 5-25 degC check becomes a hard 10-25 degC absolute-GSAT gate), and
trajectories carry their calendar axis explicitly via ``start_year``.

GMT kinds
---------
A :class:`Trajectory` is either ``kind="absolute"`` (absolute GMST in
degC: the matcher's native space and the default) or ``kind="delta"``
(warming in K relative to the **1850-1900** mean, the IAM / MAGICC / FaIR /
IPCC AR6 convention; :data:`DELTA_BASELINE`). ΔT inputs are always relative
to 1850-1900 -- no other baseline is offered. They are mapped into the
matcher's space by :mod:`tyler.anchoring`; the 1850-1900 years need not lie
inside the trajectory (by definition a ΔT input's 1850-1900 mean is 0).
The ``baseline`` field is recorded for provenance only.

An absolute trajectory may carry ``baseline`` + ``reference_level`` (its
*known* absolute mean over that baseline): set by
:func:`tyler.anchoring.anchor_trajectory` when it anchors a ΔT input, so
the ``historical_anomaly`` level space can use it instead of requiring the
baseline years inside the trajectory.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..errors import DataError

__all__ = [
    "GSAT_MIN",
    "GSAT_MAX",
    "DELTA_MIN",
    "DELTA_MAX",
    "DELTA_BASELINE",
    "TRAJECTORY_KINDS",
    "Trajectory",
    "load_trajectory",
    "add_noise",
]

logger = logging.getLogger(__name__)

#: Plausible absolute global-mean surface temperature range (degC). Inputs
#: outside this are almost certainly anomalies (relative to preindustrial)
#: or unit errors; the emulator's reference library is absolute degC.
GSAT_MIN = 10.0
GSAT_MAX = 25.0

#: Plausible range of a GMT warming (K) relative to 1850-1900: values
#: outside it are almost certainly absolute temperatures or unit errors.
DELTA_MIN = -2.0
DELTA_MAX = 10.0

#: The only ΔT baseline: 1850-1900 (IAM / IPCC AR6 pre-industrial).
DELTA_BASELINE: tuple[int, int] = (1850, 1900)

#: Accepted ``Trajectory.kind`` values.
TRAJECTORY_KINDS: tuple[str, ...] = ("absolute", "delta")


def _as_pair(value) -> tuple[int, int]:
    try:
        pair = tuple(int(v) for v in value)
    except (TypeError, ValueError):
        raise DataError(f"baseline must be a (start, end) pair, got {value!r}") from None
    if len(pair) != 2 or pair[0] > pair[1]:
        raise DataError(f"baseline must be an ascending (start, end) pair, got {value!r}")
    return pair  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class Trajectory:
    """An annual GMT trajectory (absolute degC unless ``kind="delta"``).

    ``values`` is stored as a read-only float64 copy; instances are
    immutable value objects (:func:`add_noise` returns a new one).

    ``kind="delta"``: values are warming (K) relative to 1850-1900
    (``baseline`` is filled with :data:`DELTA_BASELINE`; any other value is
    rejected). Build with :meth:`from_delta`. ``kind="absolute"`` may carry
    ``baseline`` + ``reference_level`` (the known absolute mean over
    ``baseline``; provenance of an anchored ΔT input).
    """

    values: np.ndarray
    start_year: int
    name: str = field(default="")
    kind: str = field(default="absolute")
    baseline: tuple[int, int] | None = field(default=None)
    reference_level: float | None = field(default=None)

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=float)
        if values.ndim != 1:
            raise DataError(
                f"Trajectory values must be 1-D, got shape {values.shape}"
            )
        if values.size == 0:
            raise DataError("Trajectory values must not be empty")
        if not np.all(np.isfinite(values)):
            raise DataError("Trajectory values contain NaN or infinite entries")
        values = values.copy()
        values.setflags(write=False)
        object.__setattr__(self, "values", values)
        if self.kind not in TRAJECTORY_KINDS:
            raise DataError(
                f"Trajectory kind must be one of {TRAJECTORY_KINDS}, got {self.kind!r}"
            )
        if self.baseline is not None:
            object.__setattr__(self, "baseline", _as_pair(self.baseline))
        if self.kind == "delta":
            if self.baseline is None:
                object.__setattr__(self, "baseline", DELTA_BASELINE)
            elif self.baseline != DELTA_BASELINE:
                raise DataError(
                    f"delta trajectories are always relative to "
                    f"{DELTA_BASELINE[0]}-{DELTA_BASELINE[1]}; got baseline "
                    f"{self.baseline}"
                )
            if self.reference_level is not None:
                raise DataError(
                    "reference_level is 0 by definition for a delta trajectory"
                )
        if self.reference_level is not None:
            if self.baseline is None:
                raise DataError("reference_level requires a baseline")
            level = float(self.reference_level)
            if not np.isfinite(level):
                raise DataError("reference_level must be finite")
            object.__setattr__(self, "reference_level", level)

    @property
    def years(self) -> np.ndarray:
        """Calendar years, ``start_year .. start_year + len - 1``."""
        return np.arange(self.start_year, self.start_year + self.values.size)

    @property
    def end_year(self) -> int:
        return self.start_year + self.values.size - 1

    @property
    def is_delta(self) -> bool:
        return self.kind == "delta"

    def __len__(self) -> int:
        return self.values.size

    @classmethod
    def from_delta(cls, values, start_year: int, name: str = "") -> "Trajectory":
        """A ``kind="delta"`` trajectory: warming (K) relative to 1850-1900."""
        return cls(
            np.asarray(values, dtype=float),
            start_year=int(start_year),
            name=name,
            kind="delta",
            baseline=DELTA_BASELINE,
        )

    def replace(self, **changes) -> "Trajectory":
        """Copy with ``changes`` applied (re-validated)."""
        data = {
            "values": self.values,
            "start_year": self.start_year,
            "name": self.name,
            "kind": self.kind,
            "baseline": self.baseline,
            "reference_level": self.reference_level,
        }
        data.update(changes)
        return Trajectory(**data)


def _read_txt(path: Path) -> np.ndarray:
    """One value per line; blank lines and ``#`` comments tolerated."""
    values: list[float] = []
    for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            values.append(float(line))
        except ValueError:
            raise DataError(
                f"{path.name}:{lineno}: cannot parse {line!r} as a temperature "
                "(expected one value per line)"
            ) from None
    if not values:
        raise DataError(f"{path.name}: no temperature values found")
    return np.asarray(values, dtype=float)


def load_trajectory(
    path_or_array: str | Path | list | tuple | np.ndarray,
    *,
    start_year: int,
    name: str | None = None,
    kind: str = "absolute",
) -> Trajectory:
    """Load and validate a GMT trajectory.

    Accepts a ``.txt`` file (one value per line, comments/blanks
    tolerated), a ``.npy`` file, or a list/tuple/ndarray of floats.
    ``start_year`` anchors the first value on the calendar. Raises
    :class:`DataError` on missing files, unparseable content, non-1-D
    input, non-finite values, or implausible values:

    * ``kind="absolute"`` (default): absolute GMST in degC within
      [:data:`GSAT_MIN`, :data:`GSAT_MAX`];
    * ``kind="delta"``: warming in K relative to 1850-1900 within
      [:data:`DELTA_MIN`, :data:`DELTA_MAX`].
    """
    if kind not in TRAJECTORY_KINDS:
        raise DataError(f"kind must be one of {TRAJECTORY_KINDS}, got {kind!r}")
    if isinstance(path_or_array, (str, Path)):
        path = Path(path_or_array)
        if not path.is_file():
            raise DataError(f"Trajectory file not found: {path}")
        suffix = path.suffix.lower()
        if suffix in (".npy", ".np"):
            try:
                values = np.asarray(np.load(path), dtype=float)
            except Exception as exc:
                raise DataError(f"Cannot load {path.name}: {exc}") from exc
        elif suffix == ".txt":
            values = _read_txt(path)
        else:
            raise DataError(
                f"Unsupported trajectory file format {suffix!r} for "
                f"{path.name} (expected .txt or .npy)"
            )
        inferred_name = path.stem
    elif isinstance(path_or_array, (list, tuple, np.ndarray)):
        try:
            values = np.asarray(path_or_array, dtype=float)
        except (TypeError, ValueError) as exc:
            raise DataError(f"Cannot convert input to a float array: {exc}") from exc
        inferred_name = "array"
    else:
        raise DataError(
            f"Unsupported trajectory input type {type(path_or_array).__name__}; "
            "expected a path, list, tuple or ndarray"
        )

    if values.ndim != 1:
        raise DataError(f"Trajectory must be 1-D, got shape {values.shape}")
    if values.size == 0:
        raise DataError("Trajectory is empty")
    if not np.all(np.isfinite(values)):
        n_bad = int(np.sum(~np.isfinite(values)))
        raise DataError(f"Trajectory contains {n_bad} NaN/infinite value(s)")

    if kind == "delta":
        if np.any((values < DELTA_MIN) | (values > DELTA_MAX)):
            raise DataError(
                f"Delta trajectory values outside the plausible warming range "
                f"[{DELTA_MIN}, {DELTA_MAX}] K vs 1850-1900 (min="
                f"{values.min():.3f}, max={values.max():.3f}); absolute "
                "temperatures must be loaded with kind='absolute'"
            )
        return Trajectory.from_delta(
            values, start_year=int(start_year), name=name or inferred_name
        )

    if np.any((values < GSAT_MIN) | (values > GSAT_MAX)):
        raise DataError(
            f"Trajectory values outside plausible absolute GSAT range "
            f"[{GSAT_MIN}, {GSAT_MAX}] degC (min={values.min():.3f}, "
            f"max={values.max():.3f}); expected absolute temperatures like "
            "the GTS reference files, not anomalies (load warming vs "
            "1850-1900 with kind='delta')"
        )

    return Trajectory(values, start_year=int(start_year), name=name or inferred_name)


def add_noise(
    trajectory: Trajectory, std: float, rng: np.random.Generator
) -> Trajectory:
    """Return a new trajectory with i.i.d. Gaussian noise added.

    Never mutates ``trajectory``; all randomness comes from the explicit
    ``rng`` (no global state is touched). Kind and baseline are kept.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            f"rng must be a numpy.random.Generator, got {type(rng).__name__}"
        )
    if std < 0:
        raise ValueError(f"std must be non-negative, got {std}")
    noisy = trajectory.values + rng.normal(0.0, std, trajectory.values.size)
    suffix_name = f"{trajectory.name}_noisy" if trajectory.name else "noisy"
    return trajectory.replace(values=noisy, name=suffix_name)
