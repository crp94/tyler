"""Closed-form GMT -> indicator surrogates for GAMS/IAM embedding.

Fork of the former ``src/surrogate`` prototype (removed 2026-11). Key differences:

* GTS parsing and model/scenario naming are imported from
  :mod:`tyler.io.gts` and :mod:`tyler.naming` (no local copies).
* The DEFAULT candidate library holds **259** functional forms across 121
  families (84 smooth tier), including path-aware bases (departure/drawdown
  hinges, EWMA and window-mean states, cumulative exceedance and cumulative
  drawdown, gradient-volatility and leaky-running-max states, drawdown
  tensors, gated warming/cooling rates, smoothed drawdown) and flexible
  memoryless bases (natural cubic splines, RBF / Lorentzian / logistic /
  probit / Gompertz / softplus / Fourier / Chebyshev / monotone-ramp /
  Ricker / boxcar / bent-cable / saturation features). The legacy library
  had 28 (its docs said 25). Quote
  :func:`tyler.surrogate.features.library_summary`, not this docstring.
* v1.3 (opt-in, ``library="extended"``): **28** more forms in 19 families,
  all smooth tier -- softplus replacements of the hinge / running-max /
  drawdown terms (incl. a causal soft running max replacing the non-causal
  ``SDD``), causal rate x level interactions on EWMA-smoothed gradients,
  anomaly-in/anomaly-out forms, and nonlinear-in-parameter bounded-count
  (logistic / cloglog with registry bounds) and log-link forms fitted by
  bounded NLS with fit status (:data:`tyler.surrogate.features.LINK_FORMS`).
  Extended metrics and the LOMO protocol live in
  :mod:`tyler.surrogate.evaluation`; uncertainty modes (``per_model``,
  ``mean_cov``, ``quantile``) in :mod:`tyler.surrogate.uq` /
  :mod:`tyler.surrogate.export_uq` (``docs/surrogate_uq.md``). Defaults are
  unchanged byte for byte (``tests/test_surrogate_golden.py``).
* :func:`tyler.surrogate.fit.fit_dataset` holds out ``ssp370`` by default
  (legacy library default was ``ssp245``; see the fit module docstring).
* The CLI orchestration is a callable pair
  (:class:`tyler.surrogate.runner.FitArgs`,
  :func:`tyler.surrogate.runner.run_fit`) instead of a script.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .data_sources import (
    build_gmt_table,
    load_emulator_dataset,
    load_gdl_dataset,
    load_store_dataset,
)
from .features import (
    ALL_TERMS,
    EXTENDED_FORMS,
    FORM_META,
    FORMS,
    LINK_FORMS,
    library_forms,
    library_summary,
    compute_form_constants,
    design_matrix,
    evaluate,
    required_inputs,
    running_mean,
)
from .fit import (
    DEFAULT_HOLDOUT_SCENARIO,
    CandidateFit,
    FitResult,
    fit_dataset,
    fits_summary,
    fits_to_dataframe,
    select_form,
)

if TYPE_CHECKING:  # pragma: no cover
    from .runner import FitArgs, build_arg_parser, run_fit

#: Lazily re-exported so ``python -m tyler.surrogate.runner`` does not
#: trigger the runpy double-import warning (PEP 562).
_RUNNER_EXPORTS = ("FitArgs", "build_arg_parser", "run_fit")


def __getattr__(name: str):
    if name in _RUNNER_EXPORTS:
        from . import runner

        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ALL_TERMS",
    "EXTENDED_FORMS",
    "FORMS",
    "LINK_FORMS",
    "library_forms",
    "library_summary",
    "load_store_dataset",
    "FORM_META",
    "DEFAULT_HOLDOUT_SCENARIO",
    "CandidateFit",
    "FitArgs",
    "FitResult",
    "build_arg_parser",
    "build_gmt_table",
    "compute_form_constants",
    "design_matrix",
    "evaluate",
    "required_inputs",
    "fit_dataset",
    "fits_summary",
    "fits_to_dataframe",
    "load_emulator_dataset",
    "load_gdl_dataset",
    "run_fit",
    "running_mean",
    "select_form",
]
