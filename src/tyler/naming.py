"""Canonical climate-model and scenario registries.

This module is the single source of truth for model and scenario naming
across TYLER. It replaces two classes of defects in the legacy code:

* positional scenario lists hardcoded in four places (any reordering of
  the GTS source rows silently corrupted scenario indexing), and
* an ambiguous short-name mapping (``"ESM2"`` could plausibly mean
  ``CNRM_ESM2`` or ``MRI_ESM2``).

Canonical model keys follow the GDL projections CSV ``model`` column
(e.g. ``CAN_ESM5``). Canonical scenario names follow the GTS file
convention (e.g. ``historical``, ``ssp534``); the GDL CSV labels the
historical scenario ``hist``, exposed here as :attr:`Scenario.gdl_label`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .indicator_sets import LEGACY_GDL9

__all__ = [
    "ClimateModel",
    "Scenario",
    "MODELS",
    "MODELS_BY_KEY",
    "SCENARIOS",
    "SCENARIOS_BY_NAME",
    "LEGACY_ALIASES",
    "HIST_LABEL",
    "INDICATORS",
    "model_for_gts_stem",
    "resolve_model",
    "resolve_scenario",
]

HIST_LABEL = "hist"

#: DEPRECATED alias of ``tyler.indicator_sets.LEGACY_GDL9.keys`` (the nine
#: GDL projections-CSV indicators). The indicator list is data-driven: read it
#: from the store (``IndicatorStore.indicators``), the fold
#: (``FoldContext.indicators``) or an :class:`~tyler.indicator_sets.IndicatorSet`.
#: Kept so legacy scripts and tests keep working.
INDICATORS: tuple[str, ...] = LEGACY_GDL9.keys


@dataclass(frozen=True, slots=True)
class ClimateModel:
    """One CMIP6 model in the reference database.

    key
        Canonical id, as used in the GDL CSV ``model`` column.
    gts_stem
        Filename stem of the GMT file: ``GTS_{gts_stem}_1850_2300.txt``.
    cmip6
        Official CMIP6 source id (for the paper's data table).
    """

    key: str
    gts_stem: str
    cmip6: str


MODELS: tuple[ClimateModel, ...] = (
    ClimateModel("CAN_ESM5", "CanESM5", "CanESM5"),
    ClimateModel("CNRM_CM6", "CNRM-CM6-1", "CNRM-CM6-1"),
    ClimateModel("CNRM_ESM2", "CNRM-ESM2-1", "CNRM-ESM2-1"),
    ClimateModel("EC_EARTH3", "EC-Earth3", "EC-Earth3"),
    ClimateModel("GFDL_ESM4", "GFDL-ESM4", "GFDL-ESM4"),
    ClimateModel("IPSL_CM6A", "IPSL-CM6A-LR", "IPSL-CM6A-LR"),
    ClimateModel("MIRO_C6", "MIROC6", "MIROC6"),
    ClimateModel("MPI_ESM1", "MPI-ESM1-2-HR", "MPI-ESM1-2-HR"),
    ClimateModel("MRI_ESM2", "MRI-ESM2-0", "MRI-ESM2-0"),
    ClimateModel("UK_ESM1", "UKESM1-0-LL", "UKESM1-0-LL"),
)

MODELS_BY_KEY: dict[str, ClimateModel] = {m.key: m for m in MODELS}
_MODELS_BY_GTS_STEM: dict[str, ClimateModel] = {m.gts_stem: m for m in MODELS}

#: Legacy short names used by the frozen batch scripts and old output
#: filenames (``w3_ESM5_...json``). ``ESM2`` resolved to CNRM_ESM2 in the
#: legacy mapping; that (ambiguous) behaviour is preserved here for parity
#: with old artifacts, but new code must use canonical keys.
LEGACY_ALIASES: dict[str, str] = {
    "ESM5": "CAN_ESM5",
    "CM6": "CNRM_CM6",
    "ESM2": "CNRM_ESM2",
    "Earth3": "EC_EARTH3",
    "ESM4": "GFDL_ESM4",
    "CM6A": "IPSL_CM6A",
    "MIROC6": "MIRO_C6",
    "ESM1": "MPI_ESM1",
    "MRI": "MRI_ESM2",
    "UK": "UK_ESM1",
}


@dataclass(frozen=True, slots=True)
class Scenario:
    """One scenario row of the GTS files.

    name
        Canonical name (GTS convention).
    gts_row
        0-based row index in the ``GTS_*.txt`` files. Kept only for
        reading those files; nothing downstream may index by position.
    gdl_label
        Label used in the GDL CSV ``ssp`` column, or ``None`` when the
        scenario has no indicator data at all (``hist-natural``).
    """

    name: str
    gts_row: int
    gdl_label: str | None


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("historical", 0, HIST_LABEL),
    Scenario("hist-natural", 1, None),
    Scenario("ssp119", 2, "ssp119"),
    Scenario("ssp126", 3, "ssp126"),
    Scenario("ssp245", 4, "ssp245"),
    Scenario("ssp370", 5, "ssp370"),
    Scenario("ssp460", 6, "ssp460"),
    Scenario("ssp534", 7, "ssp534"),
    Scenario("ssp585", 8, "ssp585"),
)

SCENARIOS_BY_NAME: dict[str, Scenario] = {s.name: s for s in SCENARIOS}
_SCENARIOS_BY_GDL_LABEL: dict[str, Scenario] = {
    s.gdl_label: s for s in SCENARIOS if s.gdl_label is not None
}


def model_for_gts_stem(stem: str) -> ClimateModel:
    """Resolve a GTS filename stem (e.g. ``"CanESM5"``) to its model."""
    try:
        return _MODELS_BY_GTS_STEM[stem]
    except KeyError:
        raise KeyError(
            f"Unknown GTS model stem {stem!r}; known: {sorted(_MODELS_BY_GTS_STEM)}"
        ) from None


def resolve_model(name: str, *, allow_legacy: bool = False) -> ClimateModel:
    """Resolve a model identifier to its registry entry.

    Accepts canonical keys (``CAN_ESM5``) and GTS stems (``CanESM5``).
    Legacy short names (``ESM5``) are accepted only with
    ``allow_legacy=True``, for reading old artifacts.
    """
    if name in MODELS_BY_KEY:
        return MODELS_BY_KEY[name]
    if name in _MODELS_BY_GTS_STEM:
        return _MODELS_BY_GTS_STEM[name]
    if allow_legacy and name in LEGACY_ALIASES:
        return MODELS_BY_KEY[LEGACY_ALIASES[name]]
    hint = " (legacy short name; pass allow_legacy=True)" if name in LEGACY_ALIASES else ""
    raise KeyError(f"Unknown climate model {name!r}{hint}")


def resolve_scenario(name: str) -> Scenario:
    """Resolve a scenario by canonical name or GDL label (``hist``)."""
    if name in SCENARIOS_BY_NAME:
        return SCENARIOS_BY_NAME[name]
    if name in _SCENARIOS_BY_GDL_LABEL:
        return _SCENARIOS_BY_GDL_LABEL[name]
    raise KeyError(
        f"Unknown scenario {name!r}; known: {[s.name for s in SCENARIOS]}"
    )
