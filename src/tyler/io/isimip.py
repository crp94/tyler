"""ISIMIP3b country-level indicator CSVs -> :class:`~tyler.io.gdl.IndicatorStore`.

Input (the raw country tables of the TYLER data record): per weighting (``area`` | ``pop``) one
historical file ``isimip_bins_and_spei_hist_country_<w>_weight_1850_2014_final.csv``
(columns ``iso3, year, model, <indicators>``; no ``ssp`` column) and one
projection file ``isimip_bins_and_spei_proj_country_<w>_weight_2015_2100_final.csv``
(``iso3, year, model, ssp, <indicators>``). Column ORDER differs between the
two files; columns are mapped by name. Model labels are TYLER canonical keys.

Ingest (:func:`ingest_isimip3b`) writes ONE ``country`` store (regions = iso3)
holding the 24-indicator set :data:`tyler.indicator_sets.ISIMIP3B_COUNTRY24`:

* historical rows get the GDL scenario label ``hist``;
* ``ssp534-over`` is aliased to the canonical ``ssp534`` (its 2015-2039 rows
  equal ssp585 -- the expected branch copy, kept, exactly as LOMO splices the
  ssp534 GMT input from ssp585 before the branch);
* known defects are handled by the store QC, not dropped at ingest:
  model-years with missing days (bin sums != 365/366: EC_EARTH3 hist 1927,
  MIRO_C6 ssp585 2096, UK_ESM1 / IPSL_CM6A ssp245 2096) are masked at read
  time by the bin-sum rule and listed in ``_qc_report.csv`` (``kind ==
  "bin_sum"``); all-NaN countries (e.g. ~40 small countries in the
  population-weighted historical file) and mostly-missing indicators (e.g.
  CAN_ESM5 historical CWD / TX27_5) are reported (``all_nan_region``,
  ``missing_indicator``) and stay NaN.
"""

from __future__ import annotations

import logging
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Mapping

from ..errors import ConfigurationError, DataError
from ..indicator_sets import ISIMIP3B_COUNTRY24, IndicatorSet, resolve_indicator_set
from ..naming import HIST_LABEL
from .gdl import IndicatorStore, IngestSource

__all__ = [
    "ISIMIP3B_SCENARIO_ALIASES",
    "ISIMIP3B_WEIGHTS",
    "ISIMIP3B_FILE_TOKENS",
    "IsimipDataConfig",
    "isimip3b_sources",
    "ingest_isimip3b",
]

logger = logging.getLogger(__name__)

#: Raw ISIMIP ``ssp`` labels -> TYLER (GDL) scenario labels.
ISIMIP3B_SCENARIO_ALIASES: dict[str, str] = {"ssp534-over": "ssp534"}

#: Available spatial weightings of the country means.
ISIMIP3B_WEIGHTS: tuple[str, ...] = ("area", "pop", "popstatic")

#: Weighting -> (hist file token, proj file token) substituted for ``{weight}``
#: in the file patterns. ``popstatic`` pairs the (static-2015) population-
#: weighted hist file with the 2026-11-02 ``popstatic2015`` projection file;
#: ``pop`` uses the SSP-varying projected population after 2014.
ISIMIP3B_FILE_TOKENS: dict[str, tuple[str, str]] = {
    "area": ("area", "area"),
    "pop": ("pop", "pop"),
    "popstatic": ("pop", "popstatic2015"),
}

_HIST_PATTERN = "isimip_bins_and_spei_hist_country_{weight}_weight_*_final.csv"
_PROJ_PATTERN = "isimip_bins_and_spei_proj_country_{weight}_weight_*_final.csv"


@dataclass(frozen=True)
class IsimipDataConfig:
    """Data config of an ISIMIP3b ingest (e.g. the packaged ``isimip3b_country51`` TOML)."""

    data_dir: Path
    weight: str = "area"
    indicator_set: str = ISIMIP3B_COUNTRY24.name
    region_level: str = "country"
    hist_pattern: str = _HIST_PATTERN
    proj_pattern: str = _PROJ_PATTERN
    scenario_aliases: Mapping[str, str] = field(
        default_factory=lambda: dict(ISIMIP3B_SCENARIO_ALIASES)
    )
    qc_bin_sums: bool = True
    #: None = all indicators of the set; a list = that subset; "present" =
    #: the set's indicators found in both files
    indicators: "tuple[str, ...] | str | None" = None
    #: columns that are not indicators of the set: "error" | "ignore"
    unknown_columns: str = "error"
    #: rows the data producer flags as approximate (kept, not masked; listed
    #: in the store QC report as ``kind == "approximate"``): dicts with
    #: ``model``, ``scenario`` (GDL label), ``years`` and ``indicators``
    #: (+ optional ``note``); from ``[[approximate]]`` tables of the TOML
    approximate: tuple = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_dir", Path(self.data_dir))
        if self.weight not in ISIMIP3B_WEIGHTS:
            raise ConfigurationError(
                f"weight must be one of {ISIMIP3B_WEIGHTS}, got {self.weight!r}"
            )
        if self.region_level != "country":
            raise ConfigurationError("ISIMIP3b data is country level (region_level='country')")
        object.__setattr__(self, "scenario_aliases", dict(self.scenario_aliases))
        appr = []
        for a in self.approximate or ():
            a = dict(a)
            missing = {"model", "scenario", "years", "indicators"} - set(a)
            if missing:
                raise ConfigurationError(f"[[approximate]] entry {a} lacks {sorted(missing)}")
            appr.append({
                "model": str(a["model"]), "scenario": str(a["scenario"]),
                "years": [int(y) for y in a["years"]],
                "indicators": [str(k) for k in a["indicators"]],
                "note": str(a.get("note", "")),
            })
        object.__setattr__(self, "approximate", tuple(appr))
        if self.indicators is not None and not isinstance(self.indicators, str):
            object.__setattr__(self, "indicators", tuple(str(k) for k in self.indicators))
        if self.unknown_columns not in ("error", "ignore"):
            raise ConfigurationError("unknown_columns must be 'error' or 'ignore'")

    @classmethod
    def from_toml(cls, path: Path | str, **overrides) -> "IsimipDataConfig":
        """Load ``[isimip3b]`` from a TOML; ``data_dir`` resolves against the
        file's directory; ``overrides`` (non-None) win."""
        path = Path(path)
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)
        data = dict(raw.get("isimip3b", raw))
        data.pop("format", None)
        if "scenario_aliases" in raw:
            data["scenario_aliases"] = dict(raw["scenario_aliases"])
        if "approximate" in raw:
            data["approximate"] = tuple(raw["approximate"])
        ov = {k: v for k, v in overrides.items() if v is not None}
        data.update(ov)
        if "data_dir" not in data:
            raise ConfigurationError(f"{path}: [isimip3b] needs data_dir")
        d = Path(data["data_dir"])
        if not d.is_absolute() and "data_dir" not in ov:
            d = Path(os.path.normpath(path.parent.absolute() / d))
        data["data_dir"] = d
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ConfigurationError(f"{path}: unknown [isimip3b] keys {unknown}")
        return cls(**data)


def _one(data_dir: Path, pattern: str) -> Path:
    hits = sorted(data_dir.glob(pattern))
    if len(hits) != 1:
        raise DataError(
            f"expected exactly one file matching {pattern!r} in {data_dir}, found "
            f"{[h.name for h in hits]}"
        )
    return hits[0]


def isimip3b_sources(
    data_dir: Path | str,
    weight: Literal["area", "pop"] | str = "area",
    *,
    hist_pattern: str = _HIST_PATTERN,
    proj_pattern: str = _PROJ_PATTERN,
    scenario_aliases: Mapping[str, str] | None = None,
) -> list[IngestSource]:
    """The (historical, projection) :class:`IngestSource` pair of one weighting."""
    if weight not in ISIMIP3B_WEIGHTS:
        raise ConfigurationError(f"weight must be one of {ISIMIP3B_WEIGHTS}, got {weight!r}")
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise DataError(f"ISIMIP3b data dir not found: {data_dir}")
    aliases = dict(ISIMIP3B_SCENARIO_ALIASES if scenario_aliases is None else scenario_aliases)
    hist_tok, proj_tok = ISIMIP3B_FILE_TOKENS[weight]
    hist = _one(data_dir, hist_pattern.format(weight=hist_tok))
    proj = _one(data_dir, proj_pattern.format(weight=proj_tok))
    return [
        IngestSource(hist, scenario=HIST_LABEL),
        IngestSource(proj, scenario_aliases=aliases),
    ]


def ingest_isimip3b(
    data_dir: Path | str | None,
    cache_dir: Path | str,
    weight: str = "area",
    *,
    indicator_set: IndicatorSet | str = ISIMIP3B_COUNTRY24,
    config: IsimipDataConfig | None = None,
    backend: str | None = None,
    build_mmap: bool = True,
    qc_bin_sums: bool | None = None,
    indicators: "tuple[str, ...] | str | None" = None,
    unknown_columns: str = "error",
    approximate: "tuple | None" = None,
    overwrite: bool = True,
) -> IndicatorStore:
    """Ingest one ISIMIP3b weighting into ``cache_dir/country/``.

    With ``config`` its fields win over ``data_dir`` / ``weight`` /
    ``indicator_set`` (pass ``data_dir=None`` then).
    """
    if config is not None:
        data_dir, weight, indicator_set = config.data_dir, config.weight, config.indicator_set
        qc_bin_sums = config.qc_bin_sums if qc_bin_sums is None else qc_bin_sums
        indicators = config.indicators if indicators is None else indicators
        unknown_columns = config.unknown_columns
        approximate = config.approximate if approximate is None else approximate
        sources = isimip3b_sources(
            data_dir, weight, hist_pattern=config.hist_pattern,
            proj_pattern=config.proj_pattern, scenario_aliases=config.scenario_aliases,
        )
    else:
        if data_dir is None:
            raise ConfigurationError("ingest_isimip3b: data_dir or config required")
        sources = isimip3b_sources(data_dir, weight)
    iset = resolve_indicator_set(indicator_set)
    store = IndicatorStore.ingest_sources(
        sources,
        cache_dir,
        "country",
        backend=backend,
        build_mmap=build_mmap,
        indicator_set=iset,
        qc_bin_sums=qc_bin_sums,
        region_column="iso3",
        source_format=f"isimip3b_{weight}",
        indicators=indicators,
        unknown_columns=unknown_columns,
        overwrite=overwrite,
        extra_meta={
            "isimip3b": {
                "weight": weight,
                "scenario_aliases": dict(sources[1].scenario_aliases),
                "notes": [
                    "hist rows labelled 'hist'; ssp534-over -> ssp534 "
                    "(2015-2039 = ssp585 branch copy, kept)",
                    "spei_6_dur_x is calibrated per model (model_relative): "
                    "compare within a model only",
                ],
            },
            **({"qc_approximate": [dict(a) for a in approximate]} if approximate else {}),
        },
    )
    logger.info("ISIMIP3b (%s-weighted) store -> %s", weight, store.store_dir)
    return store
