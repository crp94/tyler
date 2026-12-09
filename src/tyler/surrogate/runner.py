"""Fit country-level GMT -> indicator surrogates and write GAMS-ready outputs.

The orchestration lives in :func:`run_fit`, driven by a :class:`FitArgs`
dataclass, and :func:`build_arg_parser` exposes the argparse wiring so the
top-level ``tyler`` CLI can attach it as the ``fit-surrogate`` subcommand::

    sub = subparsers.add_parser("fit-surrogate", help=...)
    build_arg_parser(sub)
    sub.set_defaults(func=lambda ns: run_fit(FitArgs.from_namespace(ns)))

Direct use (country indicator store fetched with ``tyler fetch-data``)::

    python -m tyler.surrogate.runner --source store \
        --store-dir ~/.cache/tyler/stores/area \
        --output-dir surrogate_out

The hold-out default is ``ssp370`` (present for all 10 models in the
country GDL CSV); the paper's E4a protocol overrides it with
``--holdout-scenario ssp534``, and the B5 memoryless-polynomial baseline
restricts the library with ``--forms P1 P2 P3``.
"""

from __future__ import annotations

import argparse
import json
import glob
import sys

import pandas as pd
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ..errors import ConfigurationError, DataError
from . import data_sources, export, fit
from .features import LIBRARIES

#: Legacy default GTS directory (GDL source); the store source defaults to
#: :data:`tyler.surrogate.data_sources.ISIMIP_TEMPERATURE_DIR` instead.
LEGACY_TEMPERATURE_DIR = Path("data/projections_temperatures")

_DESCRIPTION = "Fit closed-form GMT->indicator surrogates and write GAMS-ready outputs."


@dataclass
class FitArgs:
    """Arguments for :func:`run_fit`. Mirrors the CLI one-to-one."""

    source: str  # "gdl" | "emulator" | "store"
    output_dir: Path
    gdl_csv: Path | None = None
    temperature_dir: Path = Path("data/projections_temperatures")
    emulator_json: Sequence[str] | None = None
    countries: Sequence[str] | None = None
    indicators: Sequence[str] | None = None
    models: Sequence[str] | None = None
    forms: Sequence[str] | None = None
    holdout_scenario: str = fit.DEFAULT_HOLDOUT_SCENARIO
    delta_r2: float = 0.01
    monotone_gate: bool = True
    r2_floor: float = 0.0
    cv_folds: int = 0
    #: Deprecated alias of selection="loso" (the default); kept for callers.
    cv_select: bool = False
    selection: str | None = None
    cv_scheme: str = fit.DEFAULT_CV_SCHEME
    alpha_selection: str = fit.DEFAULT_ALPHA_SELECTION
    extra_gmt_csv: Path | None = None
    t_bar_window: int = 30
    jobs: int = -1
    quiet: bool = False
    #: IAM start year: when set, write initial_states.csv / initial_history.csv
    #: (recursive states at start_year - 1 from the 1850-spliced paths).
    gams_start_year: int | None = None
    #: Scenario path for the initial states when start_year lies in the
    #: scenario period (default: the first scenario covering it).
    gams_ssp: str | None = None
    #: Also write one equation-mode GAMS model per climate model
    #: (surrogate_model_<model>.gms; needs gams_start_year).
    gams_model: bool = False
    # ---- v1.3 (all opt-in; defaults reproduce the pre-v1.3 outputs) --------
    #: Indicator set name (registry): the GDL CSV columns (default
    #: legacy_gdl9) or the set the store must hold (``source="store"``).
    indicator_set: str | None = None
    #: IndicatorStore cache dir for ``source="store"`` (e.g.
    #: ~/.cache/tyler/stores/area) and its region level.
    store_dir: Path | None = None
    region_level: str = "country"
    #: Candidate pool when ``forms`` is None: default / extended / extended_only.
    library: str = "default"
    #: Write metrics_extended.csv (+ overview, forced hysteresis on overshoot
    #: holdouts): noise-normalised / decadal RMSE, extrapolation share,
    #: monotonicity / bound violation rates (within-model holdout, secondary).
    extended_metrics: bool = False
    #: Write lomo_metrics.csv: leave-one-model-out donor-mean protocol.
    lomo: bool = False
    #: UQ modes: "none" (default) or any of per_model / mean_cov / quantile
    #: (list or comma-separated).
    uq: Sequence[str] | str = "none"
    uq_quantiles: Sequence[float] = (0.05, 0.5, 0.95)
    #: Force one common form for mean_cov / quantile (default: chosen per group).
    uq_form: str | None = None
    #: Restrict UQ common forms to the smooth tier (GAMS NLP-embeddable).
    uq_smooth_only: bool = True

    @classmethod
    def from_namespace(cls, ns: argparse.Namespace) -> "FitArgs":
        """Build from a namespace produced by :func:`build_arg_parser`."""
        return cls(
            source=ns.source,
            output_dir=Path(ns.output_dir),
            gdl_csv=Path(ns.gdl_csv) if ns.gdl_csv is not None else None,
            temperature_dir=Path(ns.temperature_dir),
            emulator_json=ns.emulator_json,
            countries=ns.countries,
            indicators=ns.indicators,
            models=ns.models,
            forms=ns.forms,
            holdout_scenario=ns.holdout_scenario,
            delta_r2=ns.delta_r2,
            monotone_gate=not ns.no_monotone_gate,
            r2_floor=ns.r2_floor,
            cv_folds=ns.cv_folds,
            cv_select=ns.cv_select,
            selection=ns.selection,
            cv_scheme=ns.cv_scheme,
            alpha_selection=ns.alpha_selection,
            extra_gmt_csv=(
                Path(ns.extra_gmt_csv) if ns.extra_gmt_csv is not None else None
            ),
            t_bar_window=ns.t_bar_window,
            jobs=ns.jobs,
            quiet=ns.quiet,
            gams_start_year=getattr(ns, "gams_start_year", None),
            gams_ssp=getattr(ns, "gams_ssp", None),
            gams_model=getattr(ns, "gams_model", False),
            indicator_set=getattr(ns, "indicator_set", None),
            store_dir=(
                Path(ns.store_dir) if getattr(ns, "store_dir", None) is not None else None
            ),
            region_level=getattr(ns, "region_level", "country"),
            library=getattr(ns, "library", "default"),
            extended_metrics=getattr(ns, "extended_metrics", False),
            lomo=getattr(ns, "lomo", False),
            uq=getattr(ns, "uq", None) or "none",
            uq_quantiles=tuple(getattr(ns, "uq_quantiles", None) or (0.05, 0.5, 0.95)),
            uq_form=getattr(ns, "uq_form", None),
            uq_smooth_only=not getattr(ns, "uq_allow_nonsmooth", False),
        )


def build_arg_parser(
    parser: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    """Populate (or create) an argparse parser for the fit-surrogate command.

    Pass an existing (sub)parser to graft these options onto the top-level
    ``tyler`` CLI; call with no argument for standalone use.
    """
    p = parser if parser is not None else argparse.ArgumentParser(description=_DESCRIPTION)
    p.add_argument("--source", choices=("gdl", "emulator", "store"), required=True)
    p.add_argument(
        "--store-dir",
        type=Path,
        default=None,
        help="IndicatorStore cache dir (--source store), e.g. ~/.cache/tyler/stores/area.",
    )
    p.add_argument("--region-level", default="country",
                   help="Store region level (--source store; default country).")
    p.add_argument(
        "--indicator-set",
        default=None,
        help="Registry indicator set (GDL CSV columns / the set the store must hold).",
    )

    p.add_argument(
        "--gdl-csv",
        type=Path,
        default=None,
        help="Country-level GDL projections CSV (--source gdl).",
    )
    p.add_argument(
        "--temperature-dir",
        type=Path,
        default=Path("data/projections_temperatures"),
        help=(
            "Directory with GTS_*.txt GMT trajectories (--source gdl / store; "
            "--source store defaults to the TYLER GMT library, see tyler.paths.gmt_dir)."
        ),
    )

    p.add_argument(
        "--emulator-json",
        nargs="+",
        default=None,
        help="One or more paths (or globs) to emulator JSON outputs (--source emulator).",
    )

    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Where to write coefficients.csv / validation_report.csv / surrogate_eval.gms.",
    )

    p.add_argument("--countries", nargs="+", default=None, help="Restrict to these ISO3 codes.")
    p.add_argument("--indicators", nargs="+", default=None, help="Restrict to these indicators.")
    p.add_argument("--models", nargs="+", default=None, help="Restrict to these climate models.")
    p.add_argument(
        "--forms",
        nargs="+",
        default=None,
        help=(
            "Restrict candidate functional forms to this allowlist "
            "(e.g. --forms P1 P2 P3 for the memoryless-polynomial baseline). "
            "Default: the full library (see features.library_summary())."
        ),
    )

    p.add_argument(
        "--holdout-scenario",
        default=fit.DEFAULT_HOLDOUT_SCENARIO,
        help=(
            "Scenario withheld for out-of-sample R². Default ssp370 because it's "
            "present for all 10 models in the country GDL CSV (ssp245 and ssp119 "
            "are partially missing)."
        ),
    )
    p.add_argument("--delta-r2", type=float, default=0.01)
    p.add_argument(
        "--no-monotone-gate",
        action="store_true",
        help="Disable the monotonicity gate for indicators flagged as monotone.",
    )
    p.add_argument(
        "--r2-floor",
        type=float,
        default=0.0,
        help=(
            "Drop candidate forms with hold-out R² below this floor before "
            "form selection. Default 0.0 — forms that extrapolate worse than "
            "the hold-out mean are rejected; if all candidates fail, falls "
            "back to the lowest-parameter form. Set negative to disable."
        ),
    )
    p.add_argument(
        "--cv-folds",
        type=int,
        default=0,
        help=(
            "If > 0, select form by k-fold CV over the *combined* dataset "
            "(no held-out scenario; folds per --cv-scheme) and refit chosen "
            "form on all data. Default 0 = held-out-scenario mode (uses "
            "--holdout-scenario)."
        ),
    )
    p.add_argument(
        "--cv-scheme",
        choices=fit.CV_SCHEMES,
        default=fit.DEFAULT_CV_SCHEME,
        help=(
            "Fold scheme for --cv-folds > 0: 'loso' (scenario groups, default) "
            "and 'decade' (year//10 blocks) are generalisation scores; "
            "'kfold_interpolation' (shuffled rows) measures interpolation only."
        ),
    )
    p.add_argument(
        "--selection",
        choices=fit.SELECTION_MODES,
        default=None,
        help=(
            "Form selection in held-out-scenario mode: 'loso' (default; honest "
            "leave-one-scenario-out CV within the training scenarios) or "
            "'leaky_diagnostic' (selects on the held-out scenario; diagnostic only)."
        ),
    )
    p.add_argument(
        "--alpha-selection",
        choices=fit.ALPHA_SELECTION_MODES,
        default=fit.DEFAULT_ALPHA_SELECTION,
        help="Ridge alpha: 'grouped' CV (default) or legacy 'loo_rows'.",
    )
    p.add_argument(
        "--cv-select",
        action="store_true",
        help=(
            "Deprecated: honest LOSO selection is now the default "
            "(--selection loso). Mutually exclusive with --cv-folds > 0."
        ),
    )
    p.add_argument(
        "--extra-gmt-csv",
        type=Path,
        default=None,
        help=(
            "Optional CSV of additional (synthetic) GMT trajectories in the "
            "build_gmt_table schema, appended before the indicator join "
            "(--source gdl; used by the E4e augmented-training arms)."
        ),
    )
    p.add_argument("--t-bar-window", type=int, default=30)
    p.add_argument(
        "--jobs",
        type=int,
        default=-1,
        help="Parallel workers for fitting (joblib). -1 = all cores, 1 = serial.",
    )
    p.add_argument(
        "--gams-start-year",
        type=int,
        default=None,
        help=(
            "First IAM period: also write initial_states.csv and "
            "initial_history.csv (states at start_year - 1 from the "
            "1850-spliced GMT paths; --source gdl only)."
        ),
    )
    p.add_argument(
        "--gams-ssp",
        default=None,
        help="Scenario path for the initial states (default: first covering).",
    )
    p.add_argument(
        "--gams-model",
        action="store_true",
        help=(
            "Also write an equation-mode GAMS model per climate model "
            "(surrogate_model_<model>.gms; smooth-tier fits get equations). "
            "Needs --gams-start-year."
        ),
    )
    v13 = p.add_argument_group("v1.3 extensions (opt-in)")
    v13.add_argument("--library", choices=LIBRARIES, default="default",
                     help="Candidate pool when --forms is not given; 'smooth' = only the forms a gradient-based GAMS solver can use (C^1 in T and states).")
    v13.add_argument("--extended-metrics", action="store_true",
                     help="Write metrics_extended.csv (+ overview, forced hysteresis).")
    v13.add_argument("--lomo", action="store_true",
                     help="Write lomo_metrics.csv (leave-one-model-out donor mean).")
    v13.add_argument("--uq", nargs="+", default=None,
                     help="UQ modes: none | per_model mean_cov quantile.")
    v13.add_argument("--uq-quantiles", nargs="+", type=float, default=None)
    v13.add_argument("--uq-form", default=None, help="Force one UQ common form.")
    v13.add_argument("--uq-allow-nonsmooth", action="store_true",
                     help="Allow non-smooth-tier UQ common forms.")
    p.add_argument("--quiet", action="store_true")
    return p


def _expand_globs(patterns: Sequence[str]) -> list[Path]:
    out: list[Path] = []
    for pat in patterns:
        pat = str(pat)
        matches = [Path(p) for p in sorted(glob.glob(pat))]
        if not matches and Path(pat).exists():
            matches = [Path(pat)]
        out.extend(matches)
    return out


def _load_dataset(args: FitArgs):
    if args.source == "gdl":
        if args.gdl_csv is None:
            raise ConfigurationError("--gdl-csv is required for --source gdl")
        if not args.quiet:
            print(f"Loading GDL dataset from {args.gdl_csv}")
        kwargs = {}
        if args.indicator_set is not None:  # default call stays the legacy one
            kwargs["indicator_set"] = args.indicator_set
        return data_sources.load_gdl_dataset(
            gdl_csv=args.gdl_csv,
            temperature_dir=args.temperature_dir,
            t_bar_window=args.t_bar_window,
            extra_gmt_csv=args.extra_gmt_csv,
            **kwargs,
        )
    if args.source == "emulator":
        if not args.emulator_json:
            raise ConfigurationError("--emulator-json is required for --source emulator")
        json_paths = _expand_globs(args.emulator_json)
        if not json_paths:
            raise DataError(f"No JSON files matched: {list(args.emulator_json)}")
        if not args.quiet:
            print(f"Loading {len(json_paths)} emulator JSON file(s)")
        return data_sources.load_emulator_dataset(
            json_paths=json_paths,
            t_bar_window=args.t_bar_window,
        )
    if args.source == "store":
        if args.store_dir is None:
            raise ConfigurationError("--store-dir is required for --source store")
        tdir = Path(args.temperature_dir)
        if tdir == LEGACY_TEMPERATURE_DIR:  # not given: the ISIMIP3b GMT library
            from ..paths import gmt_dir

            tdir = gmt_dir()
        if not args.quiet:
            print(f"Loading store {args.store_dir}/{args.region_level} (GMT: {tdir})")
        return data_sources.load_store_dataset(
            args.store_dir, args.region_level, temperature_dir=tdir,
            t_bar_window=args.t_bar_window, indicator_set=args.indicator_set,
            countries=args.countries, indicators=args.indicators, models=args.models,
            extra_gmt_csv=args.extra_gmt_csv,
        )
    raise ConfigurationError(
        f"Unknown source {args.source!r}; expected 'gdl', 'emulator' or 'store'"
    )


def run_fit(args: FitArgs) -> None:
    """Load the dataset, fit all groups, and write the four output files.

    Outputs in ``args.output_dir``: ``coefficients.csv``,
    ``validation_report.csv``, ``fits_summary.csv``, ``metrics_overview.csv``
    (per-indicator medians of R², RMSE, decadal R² and the common-denominator
    hold-out R²), ``surrogate_eval.gms``.
    """
    if args.gams_model and args.gams_start_year is None:
        raise ConfigurationError("--gams-model needs --gams-start-year")
    if args.library not in LIBRARIES:
        raise ConfigurationError(f"library must be one of {LIBRARIES}, got {args.library!r}")
    from .uq import parse_uq

    uq_modes = parse_uq(args.uq)
    dataset = _load_dataset(args)
    gmt_paths = dataset.attrs.get("gmt_paths")
    if args.gams_start_year is not None and gmt_paths is None:
        raise ConfigurationError(
            "--gams-start-year needs the 1850-spliced GMT paths "
            "(--source gdl); emulator datasets carry none"
        )

    if not args.quiet:
        print(
            f"Dataset: {len(dataset):,} rows, "
            f"{dataset['iso3'].nunique()} ISO3, "
            f"{dataset['indicator'].nunique()} indicators, "
            f"{dataset['climate_model'].nunique()} models"
        )

    fits, candidates = fit.fit_dataset(
        dataset,
        holdout_scenario=args.holdout_scenario,
        delta_r2=args.delta_r2,
        enforce_monotone=args.monotone_gate,
        forms=args.forms,
        indicators=args.indicators,
        countries=args.countries,
        models=args.models,
        progress=not args.quiet,
        n_jobs=args.jobs,
        r2_floor=args.r2_floor,
        cv_folds=args.cv_folds,
        # cv_select=False is the "not given" default, not a request for the
        # retired holdout selection (that is selection="leaky_diagnostic").
        cv_select=True if args.cv_select else None,
        selection=args.selection,
        cv_scheme=args.cv_scheme,
        alpha_selection=args.alpha_selection,
        **({"library": args.library} if args.library != "default" else {}),
    )

    if not fits:
        raise DataError(
            "No fits produced. Check filters / hold-out scenario availability."
        )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    coef_path = export.write_coefficients_csv(fits, out / "coefficients.csv")
    val_path = export.write_validation_report(candidates, fits, out / "validation_report.csv")
    summ_path = out / "fits_summary.csv"
    summary = fit.fits_summary(fits)
    summary.to_csv(summ_path, index=False)
    # R² next to RMSE, decadal R² and the common-denominator hold-out R².
    overview_path = out / "metrics_overview.csv"
    fit.metrics_overview(summary).to_csv(overview_path, index=False)
    data_qc = dataset.attrs.get("data_qc")
    if data_qc is not None:
        # dropped fill-row / zero-block / NaN-target counts of the input CSV
        (out / "data_qc.json").write_text(json.dumps(data_qc, indent=2))
    gms_path = export.write_gams_template(out / "surrogate_eval.gms")
    extra_paths: list[Path] = []
    if args.gams_start_year is not None:
        extra_paths.extend(
            export.write_initial_states(
                fits, gmt_paths, int(args.gams_start_year), out, ssp=args.gams_ssp
            )
        )
    if args.gams_model:
        for model in sorted({f.climate_model for f in fits}):
            extra_paths.append(
                export.write_gams_model(
                    fits, out / f"surrogate_model_{model}.gms", gmt_paths,
                    int(args.gams_start_year), climate_model=model,
                    ssp=args.gams_ssp,
                )
            )

    if args.extended_metrics or args.lomo or uq_modes:
        extra_paths.extend(
            _write_v13_outputs(args, uq_modes, dataset, gmt_paths, fits, candidates, out)
        )

    if not args.quiet:
        print(f"Wrote {len(fits):,} fits.")
        print(f"  coefficients : {coef_path}")
        print(f"  validation   : {val_path}")
        print(f"  summary      : {summ_path}")
        print(f"  metrics      : {overview_path}")
        print(f"  GAMS template: {gms_path}")
        for extra in extra_paths:
            print(f"  GAMS extra   : {extra}")


def _filtered(dataset, args):
    df = dataset
    if args.indicators is not None:
        df = df[df["indicator"].isin(set(args.indicators))]
    if args.countries is not None:
        df = df[df["iso3"].isin(set(args.countries))]
    if args.models is not None:
        df = df[df["climate_model"].isin(set(args.models))]
    df = df[df["value"].notna() & df["T"].notna()]
    return df


def _write_v13_outputs(args, uq_modes, dataset, gmt_paths, fits, candidates, out: Path):
    """Opt-in v1.3 outputs: extended metrics, LOMO metrics, UQ exports."""
    from . import evaluation, export_uq, uq

    written: list[Path] = []
    attrs = dict(dataset.attrs)
    df = _filtered(dataset, args)
    paths = fit.gmt_paths_to_dict(gmt_paths) if gmt_paths is not None else {}
    if args.extended_metrics and args.cv_folds <= 0:
        em = evaluation.within_model_metrics(fits, df, args.holdout_scenario, paths)
        p = out / "metrics_extended.csv"
        em.to_csv(p, index=False)
        evaluation.overview(em).to_csv(out / "metrics_extended_overview.csv", index=False)
        written += [p, out / "metrics_extended_overview.csv"]
        if args.holdout_scenario == evaluation.OVERSHOOT_SCENARIO:
            wp = evaluation.within_model_predictions(fits, df, args.holdout_scenario, paths)
            if len(wp):
                hy = evaluation.forced_hysteresis_table(
                    wp, "climate_model", protocol="within_model_holdout (secondary)"
                )
                hy.to_csv(out / "hysteresis_within_model.csv", index=False)
                written.append(out / "hysteresis_within_model.csv")
    if args.lomo:
        lp = evaluation.lomo_predictions(fits, df, paths, anomaly=args.library != "default")
        lm = evaluation.lomo_metrics(lp, args.holdout_scenario)
        if "pred_anomaly" in lp.columns and lp["pred_anomaly"].notna().any():
            lm = pd.concat([lm, evaluation.lomo_metrics(
                lp[lp["pred_anomaly"].notna()], args.holdout_scenario, "pred_anomaly"
            )], ignore_index=True)
        lm.to_csv(out / "lomo_metrics.csv", index=False)
        evaluation.overview(lm, ("protocol", "scope", "prediction", "indicator")).to_csv(
            out / "lomo_metrics_overview.csv", index=False)
        hy = evaluation.forced_hysteresis_table(lp, "heldout_model")
        hy.to_csv(out / "hysteresis_lomo.csv", index=False)
        written += [out / "lomo_metrics.csv", out / "lomo_metrics_overview.csv",
                    out / "hysteresis_lomo.csv"]
    start = args.gams_start_year
    if "per_model" in uq_modes:
        written += export_uq.write_per_model(
            fits, out / "uq_per_model", gmt_paths, start, ssp=args.gams_ssp)
    if {"mean_cov", "quantile"} & set(uq_modes):
        forms_map = uq.choose_common_forms(
            fits, candidates, df.columns, smooth_only=args.uq_smooth_only,
            delta_r2=args.delta_r2, override=args.uq_form,
        )
        holdout = None if args.cv_folds > 0 else args.holdout_scenario
        if "mean_cov" in uq_modes:
            mm = uq.fit_multi_model(df, forms_map, holdout_scenario=holdout)
            written += export_uq.write_mean_cov(
                mm, out / "uq_mean_cov", gmt_paths, start, ssp=args.gams_ssp)
        if "quantile" in uq_modes:
            qf = uq.fit_quantile(df, forms_map, args.uq_quantiles, holdout_scenario=holdout)
            written += export_uq.write_quantile(
                qf, out / "uq_quantile", gmt_paths, start, ssp=args.gams_ssp)
    dataset.attrs.update(attrs)
    return written


def main(argv: list[str] | None = None) -> int:
    """Standalone entry point (``python -m tyler.surrogate.runner``)."""
    ns = build_arg_parser().parse_args(argv)
    try:
        run_fit(FitArgs.from_namespace(ns))
    except (ConfigurationError, DataError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
