"""End-to-end tests of the ``tyler`` CLI (in-process via cli.main)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tyler.cli import build_parser, main
from tyler.emulator import EmulationResult
from tyler.io.gdl import META_FILENAME
from tyler.projections import IndicatorProjection

from test_emulator import ramp, write_gts

FIXTURES = Path(__file__).resolve().parent / "fixtures"
GDL_FIXTURE = FIXTURES / "gdl_tiny_gdlcode.csv"


@pytest.fixture(scope="module")
def gts_dir(tmp_path_factory) -> Path:
    """Synthetic GTS dir aligned with the tiny GDL fixture store."""
    directory = tmp_path_factory.mktemp("cli_gts")
    write_gts(
        directory,
        "CAN_ESM5",
        {
            "historical": ramp(1950, 1959, 13.0, 0.1),
            "ssp126": ramp(2015, 2024, 14.0, 0.1),
            "ssp534": ramp(2040, 2049, 15.0, 0.1),
        },
    )
    write_gts(directory, "UK_ESM1", {"ssp126": ramp(2015, 2024, 14.02, 0.1)})
    return directory


@pytest.fixture(scope="module")
def store_cache(tmp_path_factory) -> Path:
    """Indicator store built through the CLI ingest command."""
    cache = tmp_path_factory.mktemp("cli_store")
    rc = main(
        [
            "ingest",
            "--csv",
            str(GDL_FIXTURE),
            "--cache-dir",
            str(cache),
            "--region-level",
            "gdlcode",
        ]
    )
    assert rc == 0
    return cache


# ------------------------------------------------------------------ basics


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for command in (
        "ingest",
        "precompute-splines",
        "emulate",
        "fit-surrogate",
        "doctor",
    ):
        assert command in out


def test_no_command_prints_help_and_exits_zero(capsys):
    assert main([]) == 0
    assert "usage: tyler" in capsys.readouterr().out


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "tyler" in capsys.readouterr().out


def test_missing_seed_is_an_argparse_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "emulate",
                "--trajectory",
                "x.txt",
                "--start-year",
                "2000",
                "--temperature-dir",
                str(tmp_path),
                "--output",
                str(tmp_path),
            ]
        )
    assert exc.value.code == 2
    assert "--seed" in capsys.readouterr().err


# ---------------------------------------------------------------- commands


def test_ingest_smoke_and_derive_country_mean(tmp_path):
    rc = main(
        [
            "ingest",
            "--csv",
            str(GDL_FIXTURE),
            "--cache-dir",
            str(tmp_path),
            "--region-level",
            "gdlcode",
            "--derive-country-mean",
        ]
    )
    assert rc == 0
    assert (tmp_path / "gdlcode" / META_FILENAME).is_file()
    assert (tmp_path / "country_mean" / META_FILENAME).is_file()


def test_ingest_missing_csv_returns_2(tmp_path):
    rc = main(
        [
            "ingest",
            "--csv",
            str(tmp_path / "nope.csv"),
            "--cache-dir",
            str(tmp_path),
            "--region-level",
            "gdlcode",
        ]
    )
    assert rc == 2


def test_precompute_splines_smoke(gts_dir, tmp_path):
    cache = tmp_path / "splines"
    rc = main(
        [
            "precompute-splines",
            "--temperature-dir",
            str(gts_dir),
            "--window-size",
            "3",
            "--cache-dir",
            str(cache),
        ]
    )
    assert rc == 0
    assert list(cache.glob("*.npz"))  # cache was warmed


def test_fit_surrogate_help_shows_grafted_options(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["fit-surrogate", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for option in ("--source", "--holdout-scenario", "--forms", "--output-dir"):
        assert option in out


# ------------------------------------------------------------- emulate e2e


def test_emulate_end_to_end(gts_dir, store_cache, tmp_path):
    trajectory = tmp_path / "input_q_50.txt"
    trajectory.write_text("15.4\n15.5\n15.6\n")
    config_toml = tmp_path / "config.toml"
    config_toml.write_text(
        "\n".join(
            [
                'active_scenarios = ["historical", "ssp126", "ssp534"]',
                "top_k = 3",
                "weight_temperature = 0.5",
                'model_sampling = "per_member"',
                "year_range = [1950, 2100]",
            ]
        )
        + "\n"
    )
    out = tmp_path / "run"
    rc = main(
        [
            "emulate",
            "--trajectory",
            str(trajectory),
            "--start-year",
            "2044",
            "--temperature-dir",
            str(gts_dir),
            "--config-toml",
            str(config_toml),
            "--store-cache-dir",
            str(store_cache),
            "--region-level",
            "gdlcode",
            "--seed",
            "7",
            "--n-samples",
            "3",
            "--models",
            "CAN_ESM5",
            "--output",
            str(out),
        ]
    )
    assert rc == 0
    for name in ("emulation.parquet", "projection.parquet", "bands.parquet"):
        assert (out / name).is_file()

    result = EmulationResult.from_parquet(out / "emulation.parquet")
    assert result.n_members == 3
    assert result.config.top_k == 3  # TOML applied
    assert result.config.n_samples == 3  # CLI override applied
    assert len(result.frame) == 3 * 3
    assert set(result.frame["model"]) == {"CAN_ESM5"}
    # Feasibility mask active: the 2045 store hole was never matched.
    assert 2045 not in set(result.frame["year"])

    projection = IndicatorProjection.from_parquet(out / "projection.parquet")
    assert projection.region_level == "gdlcode"
    assert len(projection.frame) == 3 * 3 * 3 * 9

    bands = pd.read_parquet(out / "bands.parquet")
    for col in ("mean", "std", "q05", "q50", "q95"):
        assert col in bands.columns
    assert len(bands) == 3 * 3 * 9  # (t, region, indicator) groups


def test_emulate_without_store_writes_only_emulation(gts_dir, tmp_path):
    trajectory = tmp_path / "input.txt"
    trajectory.write_text("15.4\n15.5\n15.6\n")
    out = tmp_path / "run"
    rc = main(
        [
            "emulate",
            "--trajectory",
            str(trajectory),
            "--start-year",
            "2044",
            "--temperature-dir",
            str(gts_dir),
            "--seed",
            "1",
            "--models",
            "CAN_ESM5",
            "--output",
            str(out),
        ]
    )
    assert rc == 0
    assert (out / "emulation.parquet").is_file()
    assert not (out / "projection.parquet").exists()
    assert not (out / "bands.parquet").exists()


def test_emulate_unknown_toml_key_returns_2(gts_dir, tmp_path):
    trajectory = tmp_path / "input.txt"
    trajectory.write_text("15.4\n15.5\n15.6\n")
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("not_a_config_key = 1\n")
    rc = main(
        [
            "emulate",
            "--trajectory",
            str(trajectory),
            "--start-year",
            "2044",
            "--temperature-dir",
            str(gts_dir),
            "--config-toml",
            str(bad_toml),
            "--seed",
            "1",
            "--output",
            str(tmp_path / "run"),
        ]
    )
    assert rc == 2


def test_emulate_missing_trajectory_returns_2(gts_dir, tmp_path):
    rc = main(
        [
            "emulate",
            "--trajectory",
            str(tmp_path / "absent.txt"),
            "--start-year",
            "2044",
            "--temperature-dir",
            str(gts_dir),
            "--seed",
            "1",
            "--output",
            str(tmp_path / "run"),
        ]
    )
    assert rc == 2


def test_parser_prog_and_subcommand_registry():
    parser = build_parser()
    assert parser.prog == "tyler"


def test_doctor_command(tmp_path):
    clean_dir = tmp_path / "clean_repo"
    gts_dir = clean_dir / "data" / "projections_temperatures"
    gts_dir.mkdir(parents=True)
    lines = [" ".join(["15.0"] * 10) for _ in range(9)]
    (gts_dir / "GTS_CanESM5_1850_2300.txt").write_text("\n".join(lines) + "\n")

    rc = main(["doctor", "--root", str(clean_dir)])
    assert rc == 0

    # Test detecting an LFS pointer
    (clean_dir / "data" / "lfs_dummy.txt").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:1234\nsize 100\n"
    )
    rc_lfs = main(["doctor", "--root", str(clean_dir)])
    assert rc_lfs == 1


def test_doctor_reports_qc_and_gmt_steps(tmp_path, capsys):
    """doctor prints zero-block QC and 2014->2015 GMT step diagnostics
    without changing the exit code (informational checks)."""
    import pandas as pd

    from tyler.io.gdl import IndicatorStore
    from tyler.naming import INDICATORS

    root = tmp_path / "repo"
    gts_dir = root / "data" / "projections_temperatures"
    gts_dir.mkdir(parents=True)
    # Realistic GTS layout (451 columns, 1850-2300): the historical row
    # ends in 2014, the SSP rows are NA before 2015 (ssp534 before 2040).
    # The seam step must be measured against historical(2014).
    rows = []
    n_years, i15 = 451, 2015 - 1850
    for r in range(9):
        if r == 0:  # historical: 1850-2014
            temps = ["15.0"] * i15 + ["NA"] * (n_years - i15)
        elif r == 1:  # hist-natural: 1850-2020
            temps = ["14.0"] * (i15 + 6) + ["NA"] * (n_years - i15 - 6)
        else:
            start = 2040 - 1850 if r == 7 else i15
            level = "14.5" if r == 3 else "15.1"  # ssp126 steps down by 0.5 degC
            temps = ["NA"] * start + [level] * (2101 - 1850 - start) + ["NA"] * (n_years - 251)
        rows.append(" ".join(temps))
    (gts_dir / "GTS_CanESM5_1850_2300.txt").write_text("\n".join(rows) + "\n")

    recs = []
    for i in range(100):
        recs.append({"year": 2015, "gdlcode": f"AFGr{i:03d}", "ssp": "ssp534",
                     "model": "CAN_ESM5", **{k: 0.0 if k == "HW" else 1.0 + i for k in INDICATORS}})
    csv = tmp_path / "ind.csv"
    pd.DataFrame(recs).to_csv(csv, index=False)
    IndicatorStore.ingest(csv, root / "runs" / "stores", "gdlcode")

    rc = main(["doctor", "--root", str(root), "--store-cache-dir", str(root / "runs" / "stores")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Indicator QC" in out and "zero-filled" in out
    assert "GMT 2014->2015 steps" in out and "CAN_ESM5" in out and "-0.50" in out
    assert "1 model/scenario series" in out and "ssp126" in out


def test_doctor_gmt_steps_flag_miroc_and_mpi_on_real_gts(capsys):
    """Real GTS files: SSP(2015) - historical(2014) exceeds 0.3 degC in
    MIROC6 and MPI-ESM1-2-HR (WS1 audit, issue 1)."""
    from tyler.cli import _doctor_gmt_steps, _is_lfs_pointer

    repo = Path(__file__).resolve().parents[2]
    gts_dir = repo / "data" / "projections_temperatures"
    files = sorted(gts_dir.glob("GTS_*.txt")) if gts_dir.is_dir() else []
    needed = [p for p in files if "MIROC6" in p.name or "MPI-ESM1-2-HR" in p.name]
    if len(needed) < 2 or any(_is_lfs_pointer(p) for p in needed):
        pytest.skip("real GTS files not available (missing or Git LFS pointers)")
    _doctor_gmt_steps(gts_dir, repo)
    out = capsys.readouterr().out
    assert "GMT 2014->2015 steps" in out
    lines = [ln for ln in out.splitlines() if ln.strip().startswith("- ")]
    flagged = {ln.split()[1] for ln in lines}
    assert any(k.replace("_", "").startswith("MIROC") for k in flagged), out
    assert any("MPI" in k for k in flagged), out
    # Real steps are cooling steps of 0.40-0.55 degC.
    for ln in lines:
        if "MIRO" in ln or "MPI" in ln:
            assert float(ln.split()[-2]) < -0.3
