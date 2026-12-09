"""Golden regression guard: the DEFAULT surrogate fit + export is frozen.

The extended library, extended metrics and UQ modes (v1.3) are opt-in; with
default arguments ``run_fit`` must write byte-identical outputs to the ones
captured from commit 9f008b7 (before any v1.3 surrogate change) on the small
fixture in ``fixtures/surrogate_golden`` (two models, two countries, an
ssp534 overshoot branch; inputs built by ``make_fixture.py``).

Two configurations are pinned:

* ``default``: full default library (259 forms), TM/WD/RX, holdout ssp370,
  initial states + equation-mode GAMS models;
* ``states``: a state-heavy allowlist (EWMA, T_bar, lags, TVOL, CE, DEP),
  holdout ssp534, initial states + GAMS models.

``data_qc.json`` records the input CSV path, so it is compared without that
key. Every other file must match byte for byte, or, when another platform or
numpy/scipy build differs in the last float digits, token for token: every
non-numeric token identical and every number within a relative 1e-9.
To regenerate after an INTENDED default change, rerun the two configurations
below and copy the outputs into ``expected/`` (document why in the commit).
"""

from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path

import pytest

from tyler.surrogate import runner

FIX = Path(__file__).resolve().parent / "fixtures" / "surrogate_golden"

CONFIGS = {
    "default": dict(indicators=["TM", "WD", "RX"]),
    "states": dict(
        indicators=["TM", "RX"],
        forms=("EWL80", "A1", "L2", "VOL80", "DQ1", "CE1", "DEP1", "RTB2", "EW90"),
        holdout_scenario="ssp534",
    ),
}


def _first_diff(a: bytes, b: bytes) -> str:
    la, lb = a.decode().splitlines(), b.decode().splitlines()
    for i, (x, y) in enumerate(zip(la, lb)):
        if x != y:
            return f"line {i + 1}:\n  got      {x[:200]}\n  expected {y[:200]}"
    return f"length differs: {len(la)} vs {len(lb)} lines"


_NUM = re.compile(rb"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _same_up_to_float_noise(a: bytes, b: bytes, rel: float = 1e-9, abs_: float = 1e-12) -> bool:
    """Identical text apart from numbers that agree to ``rel`` (last-digit noise)."""
    if _NUM.sub(b"#", a) != _NUM.sub(b"#", b):
        return False
    return all(math.isclose(float(x), float(y), rel_tol=rel, abs_tol=abs_)
               for x, y in zip(_NUM.findall(a), _NUM.findall(b)))


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_default_outputs_byte_identical(tmp_path, name):
    out = tmp_path / name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runner.run_fit(runner.FitArgs(
            source="gdl", output_dir=out, gdl_csv=FIX / "country.csv",
            temperature_dir=FIX / "gts", jobs=1, quiet=True,
            gams_start_year=2030, gams_ssp="ssp245", gams_model=True,
            **CONFIGS[name],
        ))
    expected_dir = FIX / "expected" / name
    expected = sorted(p.name for p in expected_dir.iterdir())
    got = sorted(p.name for p in out.iterdir())
    assert got == expected, "default run must write exactly the pinned file set"
    for fname in expected:
        a, b = (out / fname).read_bytes(), (expected_dir / fname).read_bytes()
        if fname == "data_qc.json":
            ja, jb = json.loads(a), json.loads(b)
            ja.pop("source_csv"), jb.pop("source_csv")
            assert ja == jb
            continue
        assert a == b or _same_up_to_float_noise(a, b), f"{name}/{fname} changed: {_first_diff(a, b)}"
