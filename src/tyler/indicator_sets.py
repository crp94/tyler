"""Data-driven indicator registry: which indicators a store holds, and what they are.

TYLER used to hard-code the nine GDL indicators (``tyler.naming.INDICATORS``)
in the store schema, the lookup columns, the LOMO truth cubes, the metric rows
and the baselines. An :class:`IndicatorSet` replaces that constant: an ordered
tuple of :class:`IndicatorSpec` (key + metadata). The set is recorded in the
store's ``_meta.json`` at ingest (``meta["indicator_set"]``) and everything
downstream reads the indicator list from the store
(:attr:`tyler.io.gdl.IndicatorStore.indicators`), the fold
(``FoldContext.indicators``) or the training data -- never from a module
constant.

Sets are DATA: each lives in a TOML file (``tyler/data/indicator_sets/*.toml``,
package data; extra files/directories via ``$TYLER_INDICATOR_SETS`` or a
``.toml`` path passed wherever a set name is accepted), so a new dataset needs
no code change. File layout: :func:`load_indicator_set_toml`.

Built-in sets
-------------
``legacy_gdl9``
    The nine GDL CSV indicators (``PEXT .. SPEI``), the default for stores
    ingested before the registry existed (no ``indicator_set`` in their meta)
    and for ``IndicatorStore.ingest`` without ``indicator_set``.
``isimip3b_country24``
    The 24 ISIMIP3b bias-adjusted country-level indicators
    (``data/isimip3b/README.txt``): 10 daily-mean-temperature bins
    (``TM5_*``), 5 precipitation bins (``PRb_*``), 4 Tmax exceedance counts
    (``TX*``), 4 flood proxies (``RX1``, ``P_above_20/50``, ``CWD``) and the
    per-model-calibrated SPEI-6 drought-duration count ``spei_6_dur_x``
    (``model_relative=True``).
``isimip3b_country_annual``
    The announced ISIMIP3b annual indices (TM, TN, TX, ..., T_POLY1-4, RR,
    RX = Rx5day, PEXT*, HW*, ...), from which the legacy nine can be
    re-expressed; ingest any subset present in the CSV.
``isimip3b_country51``
    The corrected 2026-11-02 ISIMIP3b delivery: the 24 indicators of
    ``isimip3b_country24`` plus the 27 annual indices (TM ... HW3_rob_ref);
    near-duplicates, polynomial sums and robustness variants carry
    ``pooled = false``.

Per-indicator metadata (:class:`IndicatorSpec`)
-----------------------------------------------
``family`` (physical group, e.g. ``temperature_bins``), ``units``, ``lower`` /
``upper`` physical bounds (``None`` = unbounded; distributional
baselines censor predictions at these), ``kind``
(``count_days`` | ``magnitude`` | ``index`` | ``sum``; ``sum`` = an annual sum
over days whose magnitude scales with the number of days, e.g. T_POLY*, RR,
HW degree-days), ``model_relative`` (values only meaningful relative to the
same model -- thresholds or calibration from the model's own historical
climate, e.g. SPEI, HW, PEXT; a method may prefer an anomaly lookup for it),
``reference_period`` (that calibration period), ``definition``, ``label``
(legacy / display label), ``short_label`` (compact display label; falls back to
``label``), ``mesmerx_family`` (default conditional-distribution family of the
MESMER-X baseline), ``monotone`` (``"increasing"`` / ``"decreasing"`` / None;
the surrogate's monotone constraint), ``zero_block_qc`` (whether the
store's zero-filled-block QC may mask this indicator: True for GDL exports,
which write fill zeros; False where an exact 0 is a legitimate value, e.g.
day counts of rare events), ``pooled`` (enters the equal-weight pooled
"ALL" skill averages; False for near-duplicates such as ``W`` of ``WD``,
annual polynomial sums and robustness variants) and ``partition`` (name of a day-count partition
whose members must sum to the days of the year: the bin-sum QC rule).

Set-level fields: ``fill_row_sentinel`` (indicator whose exact 0 marks a GDL
fill row; ``None`` disables the fill-row QC), ``days_tolerance`` (bin-sum
QC tolerance in days) and ``model_relative_lookup`` (``"absolute"`` |
``"anomaly"`` | unset: the default cross-model lookup convention for the
set's ``model_relative`` indicators, see :mod:`tyler.model_relative` and
:func:`default_model_relative_lookup`; ``legacy_gdl9`` pins ``"absolute"``
so v1.0-v1.3 numbers stay reproducible).

Back-compat: ``tyler.naming.INDICATORS`` is a deprecated alias of
``LEGACY_GDL9.keys``.
"""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

from .errors import ConfigurationError

__all__ = [
    "INDICATOR_KINDS",
    "IndicatorSpec",
    "IndicatorSet",
    "LEGACY_GDL9",
    "ISIMIP3B_COUNTRY24",
    "ISIMIP3B_COUNTRY_ANNUAL",
    "ISIMIP3B_COUNTRY51",
    "BUILTIN_DIR",
    "load_indicator_set_toml",
    "load_indicator_sets",
    "INDICATOR_SETS",
    "DEFAULT_INDICATOR_SET",
    "register_indicator_set",
    "get_indicator_set",
    "resolve_indicator_set",
    "indicators_of",
    "indicator_set_of",
    "MODEL_RELATIVE_LOOKUPS",
    "default_model_relative_lookup",
]

#: Allowed ``IndicatorSpec.kind`` values.
INDICATOR_KINDS: tuple[str, ...] = ("count_days", "magnitude", "index", "sum")
#: Allowed lookup conventions for ``model_relative`` indicators
#: (:mod:`tyler.model_relative`): ``absolute`` = raw donor values (legacy),
#: ``anomaly`` = donor anomaly vs its own reference period + donor-pool anchor.
MODEL_RELATIVE_LOOKUPS: tuple[str, ...] = ("absolute", "anomaly")
_MONOTONE = (None, "increasing", "decreasing")


@dataclass(frozen=True)
class IndicatorSpec:
    """One indicator's key and metadata (see the module docstring)."""

    key: str
    family: str = "generic"
    units: str = ""
    lower: float | None = None
    upper: float | None = None
    kind: str = "magnitude"
    model_relative: bool = False
    label: str | None = None
    #: compact display label (axis ticks, chips); None = fall back to ``label``
    short_label: str | None = None
    definition: str = ""
    reference_period: tuple[int, int] | None = None
    mesmerx_family: str = "normal"
    monotone: str | None = None
    zero_block_qc: bool = False
    partition: str | None = None
    #: included in pooled ("ALL") skill averages; False for near-duplicates
    #: of another indicator, annual sums of polynomial terms and
    #: robustness variants, so equal-weight pooling does not double count
    pooled: bool = True

    def __post_init__(self) -> None:
        if not self.key or not isinstance(self.key, str):
            raise ConfigurationError(f"indicator key must be a non-empty string, got {self.key!r}")
        if self.kind not in INDICATOR_KINDS:
            raise ConfigurationError(
                f"indicator {self.key!r}: kind must be one of {INDICATOR_KINDS}, got {self.kind!r}"
            )
        if self.monotone not in _MONOTONE:
            raise ConfigurationError(
                f"indicator {self.key!r}: monotone must be one of {_MONOTONE}, got {self.monotone!r}"
            )
        for name in ("lower", "upper"):
            v = getattr(self, name)
            if v is not None:
                v = float(v)
                if math.isinf(v):
                    v = None
                object.__setattr__(self, name, v)
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ConfigurationError(f"indicator {self.key!r}: lower > upper")
        object.__setattr__(self, "model_relative", bool(self.model_relative))
        if self.reference_period is not None:
            rp = tuple(int(y) for y in self.reference_period)
            if len(rp) != 2 or rp[0] > rp[1]:
                raise ConfigurationError(
                    f"indicator {self.key!r}: reference_period must be [y0, y1], got {self.reference_period!r}"
                )
            object.__setattr__(self, "reference_period", rp)
        object.__setattr__(self, "zero_block_qc", bool(self.zero_block_qc))
        object.__setattr__(self, "pooled", bool(self.pooled))

    @property
    def bounds(self) -> tuple[float, float]:
        """``(lower, upper)`` with ``-inf`` / ``inf`` for unbounded sides."""
        return (
            -math.inf if self.lower is None else float(self.lower),
            math.inf if self.upper is None else float(self.upper),
        )

    @property
    def display(self) -> str:
        return self.label or self.key

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["reference_period"] is not None:
            d["reference_period"] = list(d["reference_period"])
        return d

    @classmethod
    def from_dict(cls, data: Mapping) -> "IndicatorSpec":
        known = {f for f in cls.__dataclass_fields__}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ConfigurationError(f"unknown IndicatorSpec fields {unknown}")
        return cls(**dict(data))


@dataclass(frozen=True)
class IndicatorSet:
    """An ordered, named set of indicators (the store's column schema).

    Iterating yields the keys in order, so ``list(indicator_set)`` and
    ``len(indicator_set)`` behave like the old ``INDICATORS`` tuple.
    """

    name: str
    specs: tuple[IndicatorSpec, ...]
    description: str = ""
    fill_row_sentinel: str | None = None
    days_tolerance: float = 0.5
    #: default lookup convention for the model_relative indicators; None =
    #: rule of :func:`default_model_relative_lookup`
    model_relative_lookup: str | None = None
    _index: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        specs = tuple(
            s if isinstance(s, IndicatorSpec) else IndicatorSpec.from_dict(s) for s in self.specs
        )
        if not specs:
            raise ConfigurationError(f"indicator set {self.name!r} is empty")
        keys = [s.key for s in specs]
        dup = sorted({k for k in keys if keys.count(k) > 1})
        if dup:
            raise ConfigurationError(f"indicator set {self.name!r}: duplicate keys {dup}")
        reserved = {"model", "scenario", "ssp", "year", "region", "iso3", "gdlcode", "member", "t_index"}
        clash = sorted(set(keys) & reserved)
        if clash:
            raise ConfigurationError(f"indicator set {self.name!r}: reserved column names {clash}")
        if self.fill_row_sentinel is not None and self.fill_row_sentinel not in keys:
            raise ConfigurationError(
                f"indicator set {self.name!r}: fill_row_sentinel {self.fill_row_sentinel!r} not in set"
            )
        if not float(self.days_tolerance) >= 0.0:
            raise ConfigurationError("days_tolerance must be >= 0")
        if (
            self.model_relative_lookup is not None
            and self.model_relative_lookup not in MODEL_RELATIVE_LOOKUPS
        ):
            raise ConfigurationError(
                f"indicator set {self.name!r}: model_relative_lookup must be one of "
                f"{MODEL_RELATIVE_LOOKUPS}, got {self.model_relative_lookup!r}"
            )
        object.__setattr__(self, "specs", specs)
        object.__setattr__(self, "days_tolerance", float(self.days_tolerance))
        object.__setattr__(self, "_index", {s.key: i for i, s in enumerate(specs)})

    # -- sequence behaviour -------------------------------------------------

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(s.key for s in self.specs)

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys)

    def __len__(self) -> int:
        return len(self.specs)

    def __contains__(self, key: object) -> bool:
        return key in self._index

    def __getitem__(self, key: str) -> IndicatorSpec:
        try:
            return self.specs[self._index[key]]
        except KeyError:
            raise KeyError(f"indicator {key!r} not in set {self.name!r} ({list(self.keys)})") from None

    def index(self, key: str) -> int:
        return self._index[key]

    # -- metadata views -------------------------------------------------------

    def bounds(self) -> dict[str, tuple[float, float]]:
        """``{key: (lower, upper)}`` with infinities for unbounded sides."""
        return {s.key: s.bounds for s in self.specs}

    def model_relative(self) -> tuple[str, ...]:
        return tuple(s.key for s in self.specs if s.model_relative)

    def pooled_keys(self) -> tuple[str, ...]:
        """Indicators that enter pooled ("ALL") averages (``pooled=True``)."""
        return tuple(s.key for s in self.specs if s.pooled)

    def zero_block_keys(self) -> tuple[str, ...]:
        """Indicators the zero-filled-block QC may mask."""
        return tuple(s.key for s in self.specs if s.zero_block_qc)

    def partitions(self) -> dict[str, tuple[str, ...]]:
        """``{partition: member keys}`` of the day-count partitions (bin-sum QC)."""
        out: dict[str, list[str]] = {}
        for s in self.specs:
            if s.partition:
                out.setdefault(s.partition, []).append(s.key)
        return {k: tuple(v) for k, v in out.items()}

    def by_family(self) -> dict[str, tuple[str, ...]]:
        out: dict[str, list[str]] = {}
        for s in self.specs:
            out.setdefault(s.family, []).append(s.key)
        return {k: tuple(v) for k, v in out.items()}

    def subset(self, keys: Iterable[str], name: str | None = None) -> "IndicatorSet":
        """A new set with ``keys`` (in the given order); unknown keys raise."""
        keys = [str(k) for k in keys]
        missing = [k for k in keys if k not in self._index]
        if missing:
            raise ConfigurationError(
                f"indicators {missing} not in set {self.name!r} ({list(self.keys)})"
            )
        sentinel = self.fill_row_sentinel if self.fill_row_sentinel in keys else None
        return replace(
            self,
            name=name or (self.name if keys == list(self.keys) else f"{self.name}[{','.join(keys)}]"),
            specs=tuple(self[k] for k in keys),
            fill_row_sentinel=sentinel,
        )

    # -- (de)serialisation ------------------------------------------------------

    def to_meta(self) -> dict:
        """JSON-able record (stored in the store's ``_meta.json``)."""
        out = {
            "name": self.name,
            "description": self.description,
            "fill_row_sentinel": self.fill_row_sentinel,
            "days_tolerance": self.days_tolerance,
            "indicators": [s.to_dict() for s in self.specs],
        }
        if self.model_relative_lookup is not None:  # omitted when unset (old metas unchanged)
            out["model_relative_lookup"] = self.model_relative_lookup
        return out

    @classmethod
    def from_meta(cls, data: Mapping) -> "IndicatorSet":
        return cls(
            name=str(data["name"]),
            specs=tuple(IndicatorSpec.from_dict(d) for d in data["indicators"]),
            description=str(data.get("description", "")),
            fill_row_sentinel=data.get("fill_row_sentinel"),
            days_tolerance=float(data.get("days_tolerance", 0.5)),
            model_relative_lookup=data.get("model_relative_lookup"),
        )


# ---------------------------------------------------------------------------
# loading sets from data files
# ---------------------------------------------------------------------------

#: Directory of the built-in set files (package data).
BUILTIN_DIR = Path(__file__).resolve().parent / "data" / "indicator_sets"

#: Environment variable: extra set files / directories (``os.pathsep``-separated),
#: loaded at import after the built-ins (a new dataset needs no code change).
ENV_VAR = "TYLER_INDICATOR_SETS"

_SET_FIELDS = {"name", "description", "fill_row_sentinel", "days_tolerance", "model_relative_lookup"}


def load_indicator_set_toml(path: Path | str) -> IndicatorSet:
    """Read one indicator-set file.

    Layout::

        [set]                 # name (required), description, fill_row_sentinel, days_tolerance
        [defaults]            # optional IndicatorSpec fields applied to every indicator
        [[indicator]]         # one table per indicator, in column order; key + IndicatorSpec fields

    ``lower`` / ``upper`` omitted (or ``"inf"`` / ``"-inf"``) = unbounded;
    ``reference_period`` = ``[y0, y1]``.
    """
    path = Path(path)
    try:
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigurationError(f"cannot read indicator-set file {path}: {exc}") from exc
    head = dict(raw.get("set", {}))
    unknown = sorted(set(head) - _SET_FIELDS)
    if unknown or "name" not in head:
        raise ConfigurationError(f"{path}: [set] needs 'name'; unknown keys {unknown}")
    defaults = dict(raw.get("defaults", {}))
    rows = raw.get("indicator", [])
    if not rows:
        raise ConfigurationError(f"{path}: no [[indicator]] tables")
    specs = []
    for row in rows:
        merged = {**defaults, **dict(row)}
        try:
            specs.append(IndicatorSpec.from_dict(merged))
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(f"{path}: indicator {row.get('key')!r}: {exc}") from exc
    return IndicatorSet(
        name=str(head["name"]),
        specs=tuple(specs),
        description=str(head.get("description", "")),
        fill_row_sentinel=head.get("fill_row_sentinel"),
        days_tolerance=float(head.get("days_tolerance", 0.5)),
        model_relative_lookup=head.get("model_relative_lookup"),
    )


def _set_files(spec: str | Path) -> list[Path]:
    p = Path(spec)
    if p.is_dir():
        return sorted(p.glob("*.toml"))
    return [p] if p.is_file() else []


def load_indicator_sets(*paths: Path | str, overwrite: bool = False) -> list[IndicatorSet]:
    """Load and register every set file in ``paths`` (files or directories)."""
    out = []
    for spec in paths:
        for f in _set_files(spec):
            out.append(register_indicator_set(load_indicator_set_toml(f), overwrite=overwrite))
    return out


INDICATOR_SETS: dict[str, IndicatorSet] = {}

def register_indicator_set(indicator_set: IndicatorSet, *, overwrite: bool = False) -> IndicatorSet:
    if indicator_set.name in INDICATOR_SETS and not overwrite:
        if INDICATOR_SETS[indicator_set.name] != indicator_set:
            raise ConfigurationError(f"indicator set {indicator_set.name!r} already registered")
    INDICATOR_SETS[indicator_set.name] = indicator_set
    return indicator_set


def get_indicator_set(name: str) -> IndicatorSet:
    try:
        return INDICATOR_SETS[str(name)]
    except KeyError:
        raise ConfigurationError(
            f"unknown indicator set {name!r}; known: {sorted(INDICATOR_SETS)}"
        ) from None


def resolve_indicator_set(
    spec: "IndicatorSet | str | Mapping | Sequence[str] | None",
) -> IndicatorSet:
    """Normalise an indicator-set spec.

    ``None`` -> :data:`DEFAULT_INDICATOR_SET`; a name -> the registered set; a
    path to a ``.toml`` set file -> that set (registered); a
    mapping -> :meth:`IndicatorSet.from_meta`; a sequence of keys -> a subset of
    the first built-in set holding all of them (else a set of generic specs).
    """
    if spec is None:
        return DEFAULT_INDICATOR_SET
    if isinstance(spec, IndicatorSet):
        return spec
    if isinstance(spec, (str, Path)):
        if str(spec) in INDICATOR_SETS:
            return INDICATOR_SETS[str(spec)]
        if str(spec).endswith(".toml") and Path(spec).is_file():
            return register_indicator_set(load_indicator_set_toml(spec), overwrite=True)
        return get_indicator_set(str(spec))
    if isinstance(spec, Mapping):
        return IndicatorSet.from_meta(spec)
    keys = [str(k) for k in spec]
    for s in INDICATOR_SETS.values():
        if all(k in s for k in keys):
            return s.subset(keys)
    return IndicatorSet(name="custom", specs=tuple(IndicatorSpec(k) for k in keys))


def indicator_set_of(obj: object) -> IndicatorSet:
    """The :class:`IndicatorSet` of a store / fold / training-data object.

    Falls back to :data:`DEFAULT_INDICATOR_SET` for objects that predate the
    registry (no ``indicator_set`` attribute).
    """
    s = getattr(obj, "indicator_set", None)
    if isinstance(s, IndicatorSet):
        return s
    keys = getattr(obj, "indicators", None)
    if keys is not None:
        return resolve_indicator_set(tuple(keys))
    return DEFAULT_INDICATOR_SET


def default_model_relative_lookup(indicator_set: "IndicatorSet | None") -> str:
    """The default lookup convention of a set's ``model_relative`` indicators.

    1. the set's own ``model_relative_lookup`` field, when given;
    2. else the field of the *registered* set of the same base name (a set
       read back from an older store meta, or a ``subset`` named
       ``"<name>[...]"``, inherits the registry's pin -- so a stored
       ``legacy_gdl9`` record stays ``"absolute"``);
    3. else ``"anomaly"`` when the set flags any ``model_relative``
       indicator, ``"absolute"`` otherwise.
    """
    iset = DEFAULT_INDICATOR_SET if indicator_set is None else indicator_set
    if iset.model_relative_lookup is not None:
        return iset.model_relative_lookup
    base = iset.name.split("[", 1)[0]
    reg = INDICATOR_SETS.get(base)
    if reg is not None and reg.model_relative_lookup is not None:
        return reg.model_relative_lookup
    return "anomaly" if iset.model_relative() else "absolute"


def indicators_of(obj: object) -> tuple[str, ...]:
    """Ordered indicator keys of a store / fold / training-data object."""
    keys = getattr(obj, "indicators", None)
    if keys is not None and not callable(keys):
        return tuple(keys)
    return indicator_set_of(obj).keys


# ---------------------------------------------------------------------------
# built-in sets (package data) + user sets ($TYLER_INDICATOR_SETS)
# ---------------------------------------------------------------------------

load_indicator_sets(BUILTIN_DIR)
for _extra in filter(None, os.environ.get(ENV_VAR, "").split(os.pathsep)):
    load_indicator_sets(_extra, overwrite=True)

LEGACY_GDL9: IndicatorSet = INDICATOR_SETS["legacy_gdl9"]
ISIMIP3B_COUNTRY24: IndicatorSet = INDICATOR_SETS["isimip3b_country24"]
ISIMIP3B_COUNTRY_ANNUAL: IndicatorSet = INDICATOR_SETS["isimip3b_country_annual"]
ISIMIP3B_COUNTRY51: IndicatorSet = INDICATOR_SETS["isimip3b_country51"]
#: Set assumed for stores without an ``indicator_set`` record.
DEFAULT_INDICATOR_SET: IndicatorSet = LEGACY_GDL9
