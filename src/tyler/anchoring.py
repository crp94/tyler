"""ΔGMT (warming vs 1850-1900) inputs: anchoring into the matcher's space.

TYLER's reference library holds *absolute* GMST (degC) and its matcher
scores absolute levels by default. IAMs (MAGICC, FaIR) and IPCC AR6
report warming ΔT relative to **1850-1900**, the only ΔT baseline TYLER
accepts (:data:`tyler.io.trajectories.DELTA_BASELINE`). An *anchor* says
how a ΔT input is placed against the library:

``pool`` (default for ΔT)
    absolute = ΔT + mean over the donor pool of each donor's 1850-1900
    mean GMT (:func:`pool_baseline_gmt`, from the
    :class:`~tyler.io.gts.EmulatorLibrary`; equal weight per donor model).
    The input is matched in absolute space against every donor.

``per-donor``
    each donor is matched in its *own* anomaly space relative to its own
    1850-1900 mean: the ``historical_anomaly`` level space of
    :class:`~tyler.config.EmulatorConfig` with ``reference_period =
    (1850, 1900)`` (:func:`config_for_anchor`). The donor side uses each
    donor's GTS history (1850+); the input side uses the ΔT definition
    itself (its 1850-1900 mean is 0), so the input need not cover
    1850-1900. Internally the input is carried as ΔT + pool constant (only
    so reported ``input_temp`` / ``matched_temp`` stay on a familiar degC
    scale); the constant cancels in the matching cost. The lattice matcher
    refuses non-absolute level spaces and falls back to the exact matcher
    (:func:`tyler.matching.lattice.lattice_unsupported_reason`).

``observed``
    absolute = ΔT + an observational absolute GMST climatology for
    1850-1900. **User-supplied** (``observed_gmt``): no citable absolute
    1850-1900 value could be verified for this module (HadCRUT5 and
    W5E5-based products are distributed as anomalies; the one widely cited
    absolute climatology, Jones et al. 1999, is for 1961-1990, and
    re-baselining it needs a 1961-1990 vs 1850-1900 offset that was not
    verified here). :data:`OBSERVATIONAL_REFERENCE_VALUES` lists the values
    that *were* verified, for documentation only.

Absolute inputs (``kind="absolute"``) pass through unchanged; the anchor
only applies to ΔT inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .errors import ConfigurationError, DataError
from .io.trajectories import DELTA_BASELINE, Trajectory

if TYPE_CHECKING:  # pragma: no cover
    from .config import EmulatorConfig
    from .io.gts import EmulatorLibrary, ModelTemperatures

__all__ = [
    "ANCHORS",
    "DEFAULT_ANCHOR",
    "OBSERVATIONAL_REFERENCE_VALUES",
    "ObservationalReference",
    "AnchorRecord",
    "donor_baseline_gmt",
    "pool_baseline_gmt",
    "anchor_trajectory",
    "config_for_anchor",
    "delta_from_absolute",
]

#: Supported anchors (see module docstring).
ANCHORS: tuple[str, ...] = ("pool", "per-donor", "observed")
DEFAULT_ANCHOR = "pool"


@dataclass(frozen=True)
class ObservationalReference:
    """A verified, citable observational reference value (documentation)."""

    value: float
    unit: str
    period: tuple[int, int] | None
    quantity: str
    source: str


#: Observational reference values verified for this module. None of them is
#: an absolute 1850-1900 GMST, so the ``observed`` anchor takes a
#: user-supplied constant; they are listed so a user can build one with a
#: stated derivation.
OBSERVATIONAL_REFERENCE_VALUES: dict[str, ObservationalReference] = {
    "jones1999_absolute_1961_1990": ObservationalReference(
        value=14.0,
        unit="degC",
        period=(1961, 1990),
        quantity="absolute global-mean surface air temperature (+/-0.5 degC)",
        source=(
            "Jones, P. D., New, M., Parker, D. E., Martin, S., Rigor, I. G. "
            "(1999): Surface air temperature and its changes over the past "
            "150 years, Rev. Geophys. 37(2), 173-199; shown as 14.0 +/- 0.5 "
            "degC in IPCC AR6 WG1 Fig. 1.11"
        ),
    ),
    "ar6_warming_1995_2014_vs_1850_1900": ObservationalReference(
        value=0.85,
        unit="K",
        period=(1995, 2014),
        quantity="observed GMST change 1850-1900 -> 1995-2014 (central estimate)",
        source="IPCC AR6 WG1 (2021), Cross-Chapter Box 2.3 / Chapter 4",
    ),
}


@dataclass(frozen=True)
class AnchorRecord:
    """Provenance of how an input was placed against the library."""

    input_kind: str
    baseline: tuple[int, int] | None
    anchor: str | None
    offset: float | None  # K added to ΔT to reach the matcher's degC scale
    source: str | None = None

    def as_dict(self) -> dict:
        return {
            "input_kind": self.input_kind,
            "baseline": None if self.baseline is None else list(self.baseline),
            "anchor": self.anchor,
            "anchor_offset": self.offset,
            "anchor_source": self.source,
        }


def _period_mean(years: np.ndarray, values: np.ndarray, period: tuple[int, int]) -> float | None:
    wanted = np.arange(int(period[0]), int(period[1]) + 1)
    pos = np.searchsorted(years, wanted)
    if (
        pos.size != wanted.size
        or np.any(pos >= years.size)
        or np.any(years[np.minimum(pos, years.size - 1)] != wanted)
    ):
        return None
    vals = np.asarray(values, dtype=float)[pos]
    if not np.all(np.isfinite(vals)):
        return None
    return float(np.mean(vals))


def donor_baseline_gmt(
    temperatures: "ModelTemperatures", period: tuple[int, int] = DELTA_BASELINE
) -> float:
    """A donor's mean GMT over ``period`` (complete coverage required).

    Uses the ``historical`` run; periods reaching past its end use the
    model's canonical SSP continuation
    (:func:`tyler.io.gts.historical_continuation_series`).
    """
    from .io.gts import historical_continuation_series

    hist = temperatures.series.get("historical")
    if hist is not None and hist[0].size:
        mean = _period_mean(np.asarray(hist[0]), hist[1], period)
        if mean is not None:
            return mean
    ext = historical_continuation_series(temperatures)
    if ext is not None:
        mean = _period_mean(ext[0], ext[1], period)
        if mean is not None:
            return mean
    raise ConfigurationError(
        f"donor {temperatures.model.key!r} has no complete GMT record over "
        f"{period[0]}-{period[1]} (needed for anomaly anchoring)"
    )


def pool_baseline_gmt(
    library: "EmulatorLibrary",
    models: Sequence[str] | None = None,
    period: tuple[int, int] = DELTA_BASELINE,
) -> float:
    """Donor-pool mean GMT over ``period`` (equal weight per donor model)."""
    keys = tuple(library.model_keys) if models is None else tuple(models)
    if not keys:
        raise ConfigurationError("pool anchor needs at least one donor model")
    return float(np.mean([donor_baseline_gmt(library[k], period) for k in keys]))


def anchor_trajectory(
    trajectory: Trajectory,
    *,
    anchor: str = DEFAULT_ANCHOR,
    library: "EmulatorLibrary | None" = None,
    models: Sequence[str] | None = None,
    observed_gmt: float | None = None,
) -> tuple[Trajectory, AnchorRecord]:
    """Map ``trajectory`` into the matcher's absolute degC scale.

    Absolute inputs are returned unchanged (record ``input_kind=absolute``).
    ΔT inputs become absolute trajectories ``ΔT + offset`` carrying
    ``baseline=(1850, 1900)`` and ``reference_level=offset`` (so the
    ``historical_anomaly`` level space knows the input's 1850-1900 mean
    without the years being present). ``pool`` / ``per-donor`` take the
    offset from ``library`` (restricted to ``models`` when given);
    ``observed`` needs the user-supplied ``observed_gmt`` (degC, absolute
    1850-1900 GMST).
    """
    if anchor not in ANCHORS:
        raise ConfigurationError(f"anchor must be one of {ANCHORS}, got {anchor!r}")
    if not trajectory.is_delta:
        return trajectory, AnchorRecord("absolute", None, None, None)
    if anchor == "observed":
        if observed_gmt is None:
            raise ConfigurationError(
                "anchor='observed' needs observed_gmt: the absolute 1850-1900 "
                "GMST (degC) of your observational reference. No verified "
                "default exists (see tyler.anchoring.OBSERVATIONAL_REFERENCE_VALUES)."
            )
        offset = float(observed_gmt)
        if not (5.0 < offset < 25.0):
            raise DataError(f"observed_gmt={offset} is not a plausible absolute GMST")
        source = "user-supplied observed 1850-1900 GMST"
    else:
        if library is None:
            raise ConfigurationError(f"anchor={anchor!r} needs the donor library")
        offset = pool_baseline_gmt(library, models)
        n = len(tuple(library.model_keys) if models is None else tuple(models))
        source = f"donor-pool mean 1850-1900 GMT ({n} models)"
    out = trajectory.replace(
        values=trajectory.values + offset,
        kind="absolute",
        baseline=DELTA_BASELINE,
        reference_level=offset,
    )
    return out, AnchorRecord("delta", DELTA_BASELINE, anchor, offset, source)


def config_for_anchor(config: "EmulatorConfig", anchor: str) -> "EmulatorConfig":
    """The :class:`EmulatorConfig` an anchor needs.

    ``per-donor`` switches to ``level_space="historical_anomaly"`` with
    ``reference_period=(1850, 1900)``; the other anchors keep ``config``.
    """
    if anchor not in ANCHORS:
        raise ConfigurationError(f"anchor must be one of {ANCHORS}, got {anchor!r}")
    if anchor != "per-donor":
        return config
    return replace(
        config, level_space="historical_anomaly", reference_period=DELTA_BASELINE
    )


def delta_from_absolute(
    trajectory: Trajectory, temperatures: "ModelTemperatures | None" = None,
    *, reference_level: float | None = None,
) -> Trajectory:
    """ΔT (vs 1850-1900) of an absolute trajectory.

    The 1850-1900 mean comes from ``reference_level`` if given, else from
    ``temperatures`` (the producing model's own GTS history; used by the
    LOMO harness, whose held-out input starts after 1900), else from the
    trajectory itself (it must cover 1850-1900).
    """
    if trajectory.is_delta:
        return trajectory
    if reference_level is None:
        if temperatures is not None:
            reference_level = donor_baseline_gmt(temperatures, DELTA_BASELINE)
        else:
            reference_level = _period_mean(
                trajectory.years, trajectory.values, DELTA_BASELINE
            )
            if reference_level is None:
                raise ConfigurationError(
                    "trajectory does not cover 1850-1900; pass reference_level "
                    "or the model's temperatures"
                )
    return Trajectory.from_delta(
        trajectory.values - float(reference_level),
        start_year=trajectory.start_year,
        name=trajectory.name,
    )
