"""TYLER command-line interface.

Subcommands
-----------
fetch-data
    Download the country indicator stores, GMT library and raw tables from
    the archived data record (checksummed) into the TYLER data directory.
ingest
    Indicator CSVs (ISIMIP3b country tables or GDL) -> partitioned parquet
    store.
precompute-splines
    Warm the gradient-spline window cache for a GMT library directory.
emulate
    Emulate one GMT trajectory; writes ``emulation.parquet`` (plus
    ``projection.parquet`` and ``bands.parquet`` when an indicator store
    is given).
fit-surrogate
    Fit closed-form GMT->indicator surrogates and export them to GAMS
    (:mod:`tyler.surrogate.runner`).
doctor
    Health check of the GMT library and indicator stores.

Conventions: every subcommand with randomness takes an explicit,
required ``--seed`` (nothing in TYLER ever touches global RNG state);
:class:`tyler.errors.TylerError` failures exit with status 2.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import tomllib
from pathlib import Path

import numpy as np

from . import __version__
from .config import EmulatorConfig
from .errors import ConfigurationError, TylerError
from .io.gdl import IndicatorStore, REGION_LEVELS
from .io.gts import EmulatorLibrary
from .io.trajectories import load_trajectory
from .surrogate.runner import FitArgs, build_arg_parser as build_fit_parser, run_fit

__all__ = ["build_parser", "main"]

logger = logging.getLogger(__name__)

_CONFIG_FIELDS = {f.name for f in dataclasses.fields(EmulatorConfig)}

#: Optional modules contributing extra subcommands (see :func:`_register_extensions`).
_EXTENSION_MODULES = ("tyler.experiments._cli",)


# ---------------------------------------------------------------------------
# subcommand implementations
# ---------------------------------------------------------------------------

def _indicator_arg(value: str | None):
    """``--indicators``: None, ``present`` or a comma-separated key list."""
    if value is None:
        return None
    if value.strip() == "present":
        return "present"
    return tuple(k.strip() for k in value.split(",") if k.strip())


def _cmd_ingest(ns: argparse.Namespace) -> int:
    fmt = getattr(ns, "format", "gdl") or "gdl"
    cache_dir = ns.cache_dir
    if cache_dir is None:
        raise ConfigurationError("tyler ingest: --cache-dir/--out is required")
    if fmt == "isimip3b":
        from .io.isimip import IsimipDataConfig, ingest_isimip3b

        if getattr(ns, "data_config", None) is not None:
            from .ingest_configs import is_packaged, resolve
            from .paths import raw_dir

            config_path = resolve(ns.data_config)
            data_dir = ns.data_dir
            if data_dir is None and is_packaged(config_path):
                data_dir = raw_dir()
            cfg = IsimipDataConfig.from_toml(
                config_path, data_dir=data_dir, weight=ns.weight,
                indicator_set=ns.indicator_set, indicators=_indicator_arg(ns.indicators),
                unknown_columns="ignore" if ns.allow_unknown_columns else None,
            )
        else:
            if ns.data_dir is None:
                raise ConfigurationError("tyler ingest --format isimip3b needs --data-dir or --data-config")
            cfg = IsimipDataConfig(
                data_dir=ns.data_dir, weight=ns.weight or "area",
                **({"indicator_set": ns.indicator_set} if ns.indicator_set else {}),
                indicators=_indicator_arg(ns.indicators),
                unknown_columns="ignore" if ns.allow_unknown_columns else "error",
            )
        store = ingest_isimip3b(
            None, cache_dir, config=cfg, overwrite=not getattr(ns, "no_overwrite", False)
        )
        logger.info(
            "Ingested ISIMIP3b (%s-weighted) -> %s (%d rows, %d regions, %d indicators)",
            cfg.weight, store.store_dir, store.meta["n_rows"], store.meta["n_regions"],
            len(store.indicators),
        )
        return 0
    if ns.csv is None or ns.region_level is None:
        raise ConfigurationError("tyler ingest --format gdl needs --csv and --region-level")
    store = IndicatorStore.ingest(
        ns.csv, cache_dir, ns.region_level,
        allow_unconfirmed_indicators=getattr(ns, "allow_unconfirmed_indicators", False),
        indicator_set=getattr(ns, "indicator_set", None),
        overwrite=not getattr(ns, "no_overwrite", False),
    )
    logger.info(
        "Ingested %s -> %s (%d rows, %d regions)",
        ns.csv,
        store.store_dir,
        store.meta["n_rows"],
        store.meta["n_regions"],
    )
    if ns.derive_country_mean:
        derived = store.derive_country_mean(cache_dir)
        logger.info(
            "Derived country_mean store -> %s (%d rows, %d countries)",
            derived.store_dir,
            derived.meta["n_rows"],
            derived.meta["n_regions"],
        )
    return 0


def _cmd_precompute_splines(ns: argparse.Namespace) -> int:
    from .paths import gmt_dir

    library = EmulatorLibrary.load(gmt_dir(ns.temperature_dir), cache_dir=ns.cache_dir)
    windows = library.window_library(ns.window_size, ns.spline_degree)
    n_windows = sum(windows[key].n_windows for key in windows.model_keys)
    logger.info(
        "Spline cache warm: %d models, W=%d, degree=%d, %d candidate windows",
        len(windows.model_keys),
        windows.window_size,
        windows.spline_degree,
        n_windows,
    )
    return 0


def _build_emulate_config(ns: argparse.Namespace) -> EmulatorConfig:
    """EmulatorConfig from defaults <- TOML file <- CLI overrides."""
    data: dict = {}
    if ns.config_toml is not None:
        with open(ns.config_toml, "rb") as fh:
            data = tomllib.load(fh)
        unknown = sorted(set(data) - _CONFIG_FIELDS)
        if unknown:
            raise ConfigurationError(
                f"{ns.config_toml}: unknown EmulatorConfig keys {unknown}; "
                f"valid: {sorted(_CONFIG_FIELDS)}"
            )
        if data.get("year_range") is not None:
            data["year_range"] = tuple(int(y) for y in data["year_range"])
        if data.get("active_scenarios") is not None:
            data["active_scenarios"] = tuple(
                str(s) for s in data["active_scenarios"]
            )
    if ns.n_samples is not None:
        data["n_samples"] = ns.n_samples
    if ns.top_k is not None:
        data["top_k"] = ns.top_k
    return EmulatorConfig(**data)


def _cmd_emulate(ns: argparse.Namespace) -> int:
    from .emulator import TylerEmulator
    from .projections import project_indicators

    import json

    from .anchoring import config_for_anchor

    config = _build_emulate_config(ns)
    delta = bool(getattr(ns, "delta", False))
    anchor = getattr(ns, "anchor", None)
    if anchor is not None and not delta:
        raise ConfigurationError("--anchor only applies to --delta inputs")
    anchor = anchor or "pool"
    if delta:
        config = config_for_anchor(config, anchor)
    # Load only the active scenarios (plus historical, which every anchor
    # needs for the donors' 1850-1900 baseline): the emulator then skips
    # per-candidate scenario vetoes entirely (see tyler.emulator module docs).
    scenarios = tuple(config.active_scenarios)
    if delta and "historical" not in scenarios:
        scenarios = scenarios + ("historical",)
    from .paths import gmt_dir, store_dir

    library = EmulatorLibrary.load(gmt_dir(ns.temperature_dir), scenarios=scenarios)
    store = None
    store_root = ns.store_cache_dir
    if store_root is None and getattr(ns, "store", None):
        store_root = store_dir(ns.store)
    if store_root is not None:
        store = IndicatorStore.open(store_root, ns.region_level)

    emulator = TylerEmulator(
        library, config, indicator_store=store,
        input_anchor=anchor if delta else "pool",
        observed_gmt=getattr(ns, "observed_gmt", None),
    )
    trajectory = load_trajectory(
        ns.trajectory, start_year=ns.start_year,
        kind="delta" if delta else "absolute",
    )
    noise = float(getattr(ns, "input_noise", 0.0) or 0.0)
    noise_seed = getattr(ns, "input_noise_seed", None)
    noise_seed = int(ns.seed if noise_seed is None else noise_seed)
    result = emulator.emulate(
        trajectory, seed=ns.seed, models=ns.models,
        input_noise=noise, input_noise_seed=noise_seed,
    )

    output = Path(ns.output)
    output.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output / "emulation.parquet")
    logger.info("Wrote %s", output / "emulation.parquet")
    matching = dict(result.matching or {})
    provenance = {
        "tyler_version": __version__,
        "trajectory": str(ns.trajectory),
        "start_year": int(ns.start_year),
        "input_kind": "delta" if delta else "absolute",
        "baseline": [1850, 1900] if delta else None,
        "anchor": anchor if delta else None,
        "anchor_offset": matching.get("anchor_offset"),
        "anchor_source": matching.get("anchor_source"),
        "level_space": config.level_space,
        "reference_period": list(config.reference_period),
        "seed": int(ns.seed),
        "models": ns.models,
    }
    if noise:
        from .input_noise import GMT_IAV_RHO, GMT_IAV_SIGMA, with_gmt_noise

        provenance.update({
            "input_noise": noise,
            "input_noise_seed": noise_seed,
            "input_noise_sigma": GMT_IAV_SIGMA,
            "input_noise_rho": GMT_IAV_RHO,
        })
        noisy = with_gmt_noise(trajectory, noise, noise_seed)
        import pandas as pd

        pd.DataFrame({
            "year": trajectory.years,
            "input": trajectory.values,
            "input_with_noise": noisy.values,
        }).to_csv(output / "input_trajectory.csv", index=False)
        logger.info("Wrote %s", output / "input_trajectory.csv")
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    if ns.diagnostics:
        diagnostics = emulator.diagnostics(trajectory, models=ns.models)
        diagnostics.to_parquet(output / "match_diagnostics.parquet", index=False)
        logger.info("Wrote %s", output / "match_diagnostics.parquet")

    if store is not None:
        projection = project_indicators(
            result, store,
            model_relative_lookup=getattr(ns, "model_relative_lookup", None),
        )
        projection.to_parquet(output / "projection.parquet")
        projection.bands().to_parquet(output / "bands.parquet", index=False)
        logger.info(
            "Wrote %s and %s",
            output / "projection.parquet",
            output / "bands.parquet",
        )
    else:
        logger.info(
            "No --store-cache-dir given: skipping projection.parquet / "
            "bands.parquet"
        )
    return 0


def _cmd_fetch_data(ns: argparse.Namespace) -> int:
    from .data_fetch import fetch

    what = "all" if ns.what == ["all"] else ns.what
    out = fetch(what, dest=ns.dest, registry=ns.registry, build_mmap=not ns.no_mmap,
                keep_downloads=ns.keep_downloads)
    for item, path in out.items():
        print(f"{item}: {path}")
    return 0


def _cmd_fit_surrogate(ns: argparse.Namespace) -> int:
    run_fit(FitArgs.from_namespace(ns))
    return 0


def _is_lfs_pointer(path: Path) -> bool:
    if path.stat().st_size > 1024:
        return False
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
        return content.startswith("version https://git-lfs.github.com/spec/v1") or "oid sha256:" in content
    except Exception:
        return False


def _check_excel_truncation(path: Path) -> bool:
    EXCEL_LIMIT = 1048576
    try:
        with open(path, "rb") as f:
            lines = sum(1 for _ in f)
        return lines in (EXCEL_LIMIT, EXCEL_LIMIT + 1)
    except Exception:
        return False


GMT_STEP_THRESHOLD = 0.3


def _doctor_store_qc(store_root: Path, root: Path) -> None:
    """Print the load-time QC summary of every indicator store under ``store_root``."""
    found = False
    for level in REGION_LEVELS:
        try:
            store = IndicatorStore.open(store_root, level, backend="parquet")
        except TylerError:
            continue
        found = True
        blocks = store.qc_blocks()
        dead = store.all_zero_tm_regions()
        fill = store.fill_rows()
        n_fill = int(fill["n_fill"].sum()) if len(fill) else 0
        label = f"{level} store ({store_root}, indicator set {store.stored_indicator_set.name})"
        bs = store.bin_sum_blocks()
        bs_all = bs[bs["partition"] == "ALL"] if len(bs) else bs
        if len(bs_all):
            print(
                f"⚠️ Indicator QC [{label}]: {int(bs_all['n_bad'].sum())} rows in "
                f"{len(bs_all)} (model, scenario, year) blocks whose day-count bins do not "
                "sum to 365/366 (masked to NaN at load): "
                + ", ".join(f"{r.model} {r.scenario} {r.year}" for r in bs_all.itertuples())
            )
        if len(blocks) == 0 and not dead and n_fill == 0:
            print(
                f"✅ Indicator QC [{label}]: no zero-filled blocks, no fill rows, "
                "no all-zero-TM regions.\n"
            )
            continue
        fill_state = "masked to NaN at load" if store.qc_fill_rows else "NOT masked (qc off)"
        print(
            f"⚠️ Indicator QC [{label}]: {len(blocks)} zero-filled "
            f"(model, scenario, year, indicator) blocks (>= {store.qc_zero_fraction:.0%} "
            f"of regions exactly 0; masked to NaN at load), {n_fill} fill rows "
            f"(all indicators exactly 0, TM == 0; {fill_state}), {len(dead)} all-zero-TM "
            "regions (excluded from derived country means)."
        )
        if n_fill:
            by = fill.groupby("scenario")["n_fill"].sum()
            print(
                "   - fill rows by scenario: "
                + ", ".join(f"{k} {int(v)}" for k, v in by.items())
            )
        if len(blocks):
            g = (
                blocks.groupby(["model", "scenario", "indicator"])["year"]
                .agg(["min", "max", "count"])
                .reset_index()
            )
            for r in g.itertuples(index=False):
                print(f"   - {r.model} {r.scenario} {r.indicator}: {r.count} yr ({r.min}-{r.max})")
        if dead:
            print(f"   - all-zero-TM regions: {', '.join(dead[:8])}{' ...' if len(dead) > 8 else ''}")
        print()
    if not found:
        print(f"ℹ️ Indicator QC: no indicator stores found under {store_root}.\n")


def _doctor_gmt_steps(gts_dir: Path, root: Path) -> None:
    """Flag |GMT_ssp(2015) - GMT_historical(2014)| > GMT_STEP_THRESHOLD per model/scenario."""
    from .io.gts import GTS_FIRST_YEAR, discover_gts_files, load_gts_file

    try:
        files = discover_gts_files(gts_dir)
    except TylerError:
        return
    i14 = 2014 - GTS_FIRST_YEAR
    flagged: list[tuple[str, str, float]] = []
    for key, (_model, path) in sorted(files.items()):
        if _is_lfs_pointer(path):
            continue
        try:
            data = load_gts_file(path)
        except TylerError:
            continue
        # The SSP rows start in 2015 (NaN before) and the historical row ends
        # in 2014, so the seam step is SSP(2015) - historical(2014). Fall
        # back to the scenario's own 2014 value only when the historical row
        # is missing there (e.g. a file with full-length SSP rows).
        hist = data.get("historical")
        h14 = (
            float(hist[i14])
            if hist is not None and len(hist) > i14 and np.isfinite(hist[i14])
            else float("nan")
        )
        for scen, temps in data.items():
            if scen in ("historical", "hist-natural") or len(temps) <= i14 + 1:
                continue
            base = h14 if np.isfinite(h14) else float(temps[i14])
            step = float(temps[i14 + 1] - base)
            if np.isfinite(step) and abs(step) > GMT_STEP_THRESHOLD:
                flagged.append((key, scen, step))
    if flagged:
        print(
            f"⚠️ GMT 2014->2015 steps > {GMT_STEP_THRESHOLD} °C "
            f"({gts_dir.relative_to(root) if gts_dir.is_relative_to(root) else gts_dir}): "
            f"{len(flagged)} model/scenario series"
        )
        for key, scen, step in flagged:
            print(f"   - {key} {scen}: {step:+.2f} °C")
        print()
    else:
        print(f"✅ GMT continuity: no 2014->2015 step > {GMT_STEP_THRESHOLD} °C.\n")


def _gts_dirs(root: Path) -> list[Path]:
    """GMT library directories to check: the resolved TYLER GMT directory plus
    any directory under ``<root>/data`` holding ``GTS_*.txt`` files."""
    from .paths import gmt_dir

    found: list[Path] = []
    candidates = [gmt_dir()]
    data = root / "data"
    if data.is_dir():
        candidates += sorted(p for p in data.rglob("*") if p.is_dir())
    for d in candidates:
        d = d.resolve() if d.exists() else d
        if d.is_dir() and any(d.glob("GTS_*.txt")) and d not in found:
            found.append(d)
    return found


def _cmd_doctor(ns: argparse.Namespace) -> int:
    from .paths import data_dir

    root = (ns.root or Path.cwd()).resolve()
    data_dirs = [d for d in dict.fromkeys([root / "data", data_dir()]) if d.is_dir()]
    issues = 0

    print(f"Checking TYLER data at {root} and {data_dir()}...\n")

    # Check Git LFS pointer files
    lfs_pointers: list[Path] = []
    for d in data_dirs:
        for p in d.rglob("*"):
            if p.is_file() and p.suffix in (".csv", ".txt", ".parquet"):
                if _is_lfs_pointer(p):
                    lfs_pointers.append(p)

    def _rel(p: Path) -> Path:
        return p.relative_to(root) if p.is_relative_to(root) else p

    if lfs_pointers:
        issues += len(lfs_pointers)
        print(f"❌ Found {len(lfs_pointers)} unresolved Git LFS pointer file(s):")
        for p in lfs_pointers:
            print(f"   - {_rel(p)} ({p.stat().st_size} bytes)")
        print("   -> Action: install git-lfs and run: git lfs pull\n")
    else:
        print("✅ Git LFS: No unresolved pointer files detected.\n")

    # Check Excel truncation in CSVs
    truncated_csvs: list[Path] = []
    for d in data_dirs:
        for p in d.rglob("*.csv"):
            if p.is_file() and not _is_lfs_pointer(p) and _check_excel_truncation(p):
                truncated_csvs.append(p)

    if truncated_csvs:
        issues += len(truncated_csvs)
        print(f"⚠️ Found {len(truncated_csvs)} CSV file(s) with exactly 1,048,576 rows (Excel row limit truncation):")
        for p in truncated_csvs:
            print(f"   - {_rel(p)}")
        print("   -> Action: regenerate CSV without saving in Excel.\n")
    else:
        print("✅ Data integrity: No Excel 2^20 row truncation detected.\n")

    # Check the GMT library
    gts_dirs = _gts_dirs(root)
    for gd in gts_dirs:
        gts_files = sorted(gd.glob("GTS_*.txt"))
        print(f"✅ GMT library: Found {len(gts_files)} climate-model file(s) in {_rel(gd)}.")
        for gf in gts_files:
            if _is_lfs_pointer(gf):
                continue
            lines = [l for l in gf.read_text().splitlines() if l.strip()]
            if len(lines) != 9:
                print(f"   ⚠️ {gf.name}: expected 9 scenario rows, found {len(lines)}")
                issues += 1

    if not gts_dirs:
        print("⚠️ No GMT library (GTS_*.txt) found; run `tyler fetch-data --what gmt`.\n")

    # QC of indicator stores and GMT 2014->2015 steps (informational: they
    # never change the exit code, the loaders mask/ignore them).
    if getattr(ns, "store_cache_dir", None):
        store_roots = [Path(ns.store_cache_dir)]
    else:
        store_roots = [p for p in sorted((data_dir() / "stores").glob("*")) if p.is_dir()]
    for store_root in store_roots:
        _doctor_store_qc(store_root, root)
    if not store_roots:
        print("ℹ️ Indicator QC: no indicator stores found; run `tyler fetch-data` or pass --store-cache-dir.\n")
    for gd in gts_dirs:
        _doctor_gmt_steps(gd, root)

    if issues == 0:
        print("\n🎉 Doctor check passed: core data assets are valid and healthy!")
        return 0
    else:
        print(f"\n⚠️ Doctor found {issues} potential data issue(s). See actions above.")
        return 1


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tyler",
        description="TYLER (Tyler, the Emulator): trajectory-aware lookup-table "
        "climate emulation with closed-form surrogates.",
    )
    parser.add_argument("--version", action="version", version=f"tyler {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="command")

    p = subparsers.add_parser(
        "fetch-data",
        help="Download the country indicator stores, GMT library and raw tables (checksummed)",
    )
    from .data_fetch import main_args as _fetch_args

    _fetch_args(p)
    p.set_defaults(func=_cmd_fetch_data)

    p = subparsers.add_parser(
        "ingest",
        help="Convert indicator CSVs (GDL or ISIMIP3b) into the partitioned parquet store",
    )
    p.add_argument(
        "--format",
        choices=("gdl", "isimip3b"),
        default="gdl",
        help="Input format: one GDL projections CSV (default) or the ISIMIP3b "
        "country-level hist+proj file pair (see --data-config)",
    )
    p.add_argument("--csv", type=Path, default=None, help="GDL projections CSV (--format gdl)")
    p.add_argument(
        "--cache-dir", "--out",
        dest="cache_dir",
        type=Path,
        default=None,
        help="Store root; data goes to <cache-dir>/<region-level>/ (ISIMIP3b: <out>/country/)",
    )
    p.add_argument(
        "--region-level",
        choices=("gdlcode", "country"),
        default=None,
        help="Region column of the CSV (gdlcode or iso3); --format gdl only",
    )
    p.add_argument("--data-dir", type=Path, default=None, help="ISIMIP3b data directory")
    p.add_argument(
        "--data-config", type=Path, default=None,
        help="ISIMIP3b data TOML, or the name of a packaged config (isimip3b_country51); flags override it",
    )
    p.add_argument("--weight", choices=("area", "pop", "popstatic"), default=None, help="ISIMIP3b country weighting")
    p.add_argument(
        "--indicator-set", default=None,
        help="Indicator set: a registered name or a .toml set file (default: legacy_gdl9 for gdl, "
        "isimip3b_country24 for isimip3b); see tyler.indicator_sets",
    )
    p.add_argument(
        "--indicators", default=None,
        help="ISIMIP3b: 'present' (ingest the set's indicators found in the files) or a "
        "comma-separated subset; default: every indicator of the set is required",
    )
    p.add_argument(
        "--allow-unknown-columns", action="store_true",
        help="ISIMIP3b: ignore CSV columns that are not indicators of the set (default: error)",
    )
    p.add_argument(
        "--derive-country-mean",
        action="store_true",
        help="Also derive the unweighted country_mean store (gdlcode only)",
    )
    p.add_argument(
        "--allow-unconfirmed-indicators",
        action="store_true",
        help="Permit ingesting a tyler.data pipeline CSV (has a .provenance.json sidecar) whose indicators are "
        "unconfirmed hypotheses; the resulting store is still refused by IndicatorStore.open without the same flag",
    )
    p.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Refuse to replace an existing store at <cache-dir>/<region-level>/ (default: "
        "replace it; the new store is built in a staging directory and swapped in only "
        "after it is complete, so a failed ingest leaves the old store intact)",
    )
    p.set_defaults(func=_cmd_ingest)

    p = subparsers.add_parser(
        "precompute-splines",
        help="Build the gradient-spline window cache for a temperature dir",
    )
    p.add_argument(
        "--temperature-dir", type=Path, default=None,
        help="GMT library (GTS_*.txt files); default: the TYLER GMT library (tyler.paths.gmt_dir)",
    )
    p.add_argument("--window-size", type=int, default=3)
    p.add_argument(
        "--spline-degree",
        type=int,
        default=None,
        help="Default: legacy auto rule min(3, max(1, W - 2))",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Default: <temperature-dir>/.tyler_spline_cache",
    )
    p.set_defaults(func=_cmd_precompute_splines)

    p = subparsers.add_parser(
        "emulate", help="Emulate one GMT trajectory (deterministic or ensemble)"
    )
    p.add_argument(
        "--trajectory", type=Path, required=True, help=".txt or .npy GMT input"
    )
    p.add_argument(
        "--delta",
        action="store_true",
        help=(
            "The trajectory is warming (K) relative to 1850-1900 (the IAM / "
            "AR6 convention; the only ΔT baseline). Default: absolute GMST degC"
        ),
    )
    p.add_argument(
        "--anchor",
        choices=("pool", "per-donor", "observed"),
        default=None,
        help=(
            "How a --delta input is placed against the library: pool (default; "
            "+ donor-pool 1850-1900 mean GMT), per-donor (match each donor in "
            "its own 1850-1900 anomaly space; exact matcher), observed "
            "(+ --observed-gmt). See tyler.anchoring"
        ),
    )
    p.add_argument(
        "--observed-gmt",
        type=float,
        default=None,
        help=(
            "Absolute 1850-1900 GMST (degC) for --anchor observed; user-supplied "
            "(no verified default)"
        ),
    )
    p.add_argument(
        "--start-year",
        type=int,
        required=True,
        help="Calendar year of the first trajectory value",
    )
    p.add_argument(
        "--temperature-dir", type=Path, default=None,
        help="GMT library (GTS_*.txt files); default: the TYLER GMT library (tyler.paths.gmt_dir)",
    )
    p.add_argument(
        "--config-toml",
        type=Path,
        default=None,
        help="TOML with EmulatorConfig fields (CLI flags override it)",
    )
    p.add_argument(
        "--store-cache-dir",
        type=Path,
        default=None,
        help="Indicator store root (enables feasibility masking + projections)",
    )
    p.add_argument(
        "--store",
        choices=("area", "popstatic"),
        default=None,
        help="Shortcut for --store-cache-dir: a store downloaded with `tyler fetch-data`",
    )
    p.add_argument(
        "--region-level",
        choices=REGION_LEVELS,
        default="country",
        help="Which store level under --store-cache-dir to open (default: country)",
    )
    p.add_argument(
        "--model-relative-lookup",
        choices=("absolute", "anomaly"),
        default=None,
        help=(
            "Lookup convention of model_relative indicators (tyler.model_relative); "
            "default: the store's indicator-set default (legacy_gdl9: absolute)"
        ),
    )
    p.add_argument(
        "--seed", type=int, required=True, help="Ensemble seed (explicit, no default)"
    )
    p.add_argument("--n-samples", type=int, default=None, help="Override config")
    p.add_argument("--top-k", type=int, default=None, help="Override config")
    p.add_argument(
        "--input-noise",
        type=float,
        default=0.0,
        metavar="SCALE",
        help=(
            "Add AR(1) interannual noise to the input GMT, as a multiple of the "
            "ESMs' own variability (sd 0.10 degC, lag-1 0.39); 0 = off (default)"
        ),
    )
    p.add_argument(
        "--input-noise-seed",
        type=int,
        default=None,
        help="Seed of the input noise (default: --seed)",
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Donor models (canonical keys or GTS stems); default: all in library",
    )
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for emulation/projection/bands parquet files",
    )
    p.add_argument(
        "--diagnostics",
        action="store_true",
        help="Also write additive match_diagnostics.parquet (does not alter emulation output)",
    )
    p.set_defaults(func=_cmd_emulate)

    p = subparsers.add_parser(
        "fit-surrogate",
        help="Fit closed-form GMT->indicator surrogates (GAMS export)",
    )
    build_fit_parser(p)
    p.set_defaults(func=_cmd_fit_surrogate)

    p = subparsers.add_parser(
        "doctor",
        help="Health check of the GMT library and indicator stores",
    )
    p.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Working directory whose data/ folder is also checked (default: current directory)",
    )
    p.add_argument(
        "--store-cache-dir",
        type=Path,
        default=None,
        help="Indicator store cache dir to QC (default: every store under <TYLER data dir>/stores)",
    )
    p.set_defaults(func=_cmd_doctor)

    _register_extensions(subparsers)
    return parser


def _register_extensions(subparsers) -> None:
    """Attach optional subcommands from modules that are present in this install.

    Each extension module exposes ``register(subparsers)``. Missing modules are
    skipped, so the core commands never depend on them.
    """
    import importlib
    import importlib.util

    for name in _EXTENSION_MODULES:
        try:
            if importlib.util.find_spec(name) is None:
                continue
        except ModuleNotFoundError:
            continue
        importlib.import_module(name).register(subparsers)


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "func", None) is None:
        parser.print_help()
        return 0
    _configure_logging()
    try:
        return int(args.func(args))
    except TylerError as exc:
        logger.error("%s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
