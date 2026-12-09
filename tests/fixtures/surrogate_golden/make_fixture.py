"""Build the small surrogate golden-regression fixture (inputs only).

Run once; the files it writes are committed. Inputs:

* ``gts/GTS_<model>_1850_2300.txt`` for two registry models (CanESM5,
  MIROC6): historical 1850-2014 plus ssp126/245/370/585 (2015-2100) and an
  ssp534-over overshoot branch (2040-2100, peak ~2060), with deterministic
  pseudo-noise;
* ``country.csv`` in the GDL country-CSV schema for two countries and the
  legacy-nine indicator columns (only TM, WD, RX carry signal; the others
  are constant-plus-noise so they still fit).

The expected outputs (``expected/``) are written by
``tests/test_surrogate_golden.py --regen`` semantics (see that test).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
YEARS = np.arange(1850, 2301)
MODELS = {"CanESM5": ("CAN_ESM5", 13.6, 1.25), "MIROC6": ("MIRO_C6", 13.1, 0.85)}
SCEN_ORDER = ("historical", "hist-natural", "ssp119", "ssp126", "ssp245",
              "ssp370", "ssp460", "ssp534", "ssp585")
#: end-of-century warming (degC above 2014) per scenario before model scaling
SCEN_WARM = {"ssp126": 0.6, "ssp245": 1.4, "ssp370": 2.4, "ssp585": 3.3}


def _noise(seed: int, n: int, scale: float, rho: float = 0.5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0, scale, n)
    out = np.empty(n)
    out[0] = e[0]
    for i in range(1, n):
        out[i] = rho * out[i - 1] + e[i]
    return out


def gts_rows(stem: str) -> dict[str, np.ndarray]:
    _, base, sens = MODELS[stem]
    seed0 = 11 if stem == "CanESM5" else 23
    hist = np.full(YEARS.shape, np.nan)
    h = YEARS <= 2014
    frac = (YEARS[h] - 1850) / 164.0
    hist[h] = base + 1.1 * sens * frac ** 2.2 + _noise(seed0, h.sum(), 0.08)
    t14 = float(np.mean(hist[(YEARS >= 2005) & (YEARS <= 2014)]))
    out = {"historical": hist, "hist-natural": np.full(YEARS.shape, np.nan)}
    sc = (YEARS >= 2015) & (YEARS <= 2100)
    x = (YEARS[sc] - 2014) / 86.0
    for k, (name, warm) in enumerate(SCEN_WARM.items()):
        v = np.full(YEARS.shape, np.nan)
        v[sc] = t14 + warm * sens * (x ** 1.3) + _noise(seed0 + 7 * (k + 1), sc.sum(), 0.09)
        out[name] = v
    # ssp534-over: follows ssp585 to 2040, peaks ~2060, declines to ~ssp245-level
    v = np.full(YEARS.shape, np.nan)
    o = (YEARS >= 2040) & (YEARS <= 2100)
    yy = YEARS[o]
    t40 = t14 + SCEN_WARM["ssp585"] * sens * ((2040 - 2014) / 86.0) ** 1.3
    peak = t40 + 0.55 * sens
    path = np.where(yy <= 2060, t40 + (peak - t40) * (yy - 2040) / 20.0,
                    peak - (peak - (t14 + 0.9 * sens)) * (yy - 2060) / 40.0)
    v[o] = path + _noise(seed0 + 99, o.sum(), 0.09)
    out["ssp534"] = v
    for name in ("ssp119", "ssp460"):
        out[name] = np.full(YEARS.shape, np.nan)
    return out


def write_gts(directory: Path) -> dict[str, dict[str, np.ndarray]]:
    directory.mkdir(parents=True, exist_ok=True)
    allm = {}
    for stem in MODELS:
        rows = gts_rows(stem)
        lines = [" ".join("NA" if np.isnan(v) else f"{v:.4f}" for v in rows[s])
                 for s in SCEN_ORDER]
        (directory / f"GTS_{stem}_1850_2300.txt").write_text("\n".join(lines) + "\n")
        # re-read at file precision so the indicators see the same T
        allm[stem] = {s: np.round(rows[s], 4) for s in SCEN_ORDER}
    return allm


def write_country_csv(path: Path, gts: dict) -> None:
    recs = []
    for stem, (key, base, _sens) in MODELS.items():
        for c, iso in enumerate(("AAA", "BBB")):
            for s_i, (scen, label) in enumerate((
                ("historical", "hist"), ("ssp126", "ssp126"), ("ssp245", "ssp245"),
                ("ssp370", "ssp370"), ("ssp534", "ssp534"), ("ssp585", "ssp585"),
            )):
                t = gts[stem][scen]
                yrs = YEARS[~np.isnan(t)]
                yrs = yrs[yrs >= 1950]
                tt = t[np.isin(YEARS, yrs)]
                # trailing 30-yr mean over the spliced path (memory signal)
                full = np.where(np.isnan(t), gts[stem]["historical"], t)
                if scen == "ssp534":
                    full = np.where(np.isnan(full), gts[stem]["ssp585"], full)
                tbar = pd.Series(full).rolling(30, min_periods=1).mean().to_numpy()
                tb = tbar[np.isin(YEARS, yrs)]
                n = yrs.size
                seed = 1000 * (c + 1) + 100 * s_i + (5 if key == "CAN_ESM5" else 9)
                a = tt - base
                tm = 8.0 + 4 * c + 1.1 * a + 0.4 * (tt - tb) + _noise(seed, n, 0.15)
                wd = np.clip(120 + 40 * c + 25 * a - 6 * a ** 2 + _noise(seed + 1, n, 4.0), 0, 366)
                rx = np.exp(3.2 + 0.07 * a + 0.05 * c) * (1 + _noise(seed + 2, n, 0.04))
                const = {k: 10.0 + _noise(seed + 3 + j, n, 0.5)
                         for j, k in enumerate(("PEXT", "RR", "TVAR", "HW", "SPI", "SPEI"))}
                for i, y in enumerate(yrs):
                    recs.append({
                        "year": int(y), "iso3": iso, "ssp": label, "model": key,
                        "PEXT": round(const["PEXT"][i], 4), "RR": round(const["RR"][i], 4),
                        "TM": round(tm[i], 4), "TVAR": round(const["TVAR"][i], 4),
                        "WD": round(wd[i], 4), "HW": round(abs(const["HW"][i]), 4),
                        "RX": round(rx[i], 4), "SPI": round(const["SPI"][i], 4),
                        "SPEI": round(const["SPEI"][i], 4),
                    })
    pd.DataFrame(recs).to_csv(path, index=False)


if __name__ == "__main__":
    g = write_gts(HERE / "gts")
    write_country_csv(HERE / "country.csv", g)
    print("wrote", HERE)
