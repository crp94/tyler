"""Regenerate the tiny GDL CSV fixtures (provenance script, run manually).

Both fixtures mimic the real exports' pathology: CRLF line endings and
double-CSV encoding (every physical line wrapped in outer quotes with
inner quotes doubled). Values follow the deterministic formula
:func:`fixture_value`, which the tests replicate for exact assertions.

* ``gdl_tiny_gdlcode.csv`` - region column ``gdlcode``; models CAN_ESM5 +
  UK_ESM1; hist 1950-1959, ssp126 2015-2024 (both models), ssp534
  2040-2049 *without 2045* (CAN_ESM5 only -> non-contiguous coverage);
  two missing cells (empty fields).
* ``gdl_tiny_country.csv`` - region column ``iso3``; CAN_ESM5 only; hist
  1950-1954 + ssp126 2015-2019 over AFG/USA = exactly 20 data rows (the
  truncation test monkeypatches EXCEL_ROW_LIMIT to 20).

Run: ``python gdl_make_fixtures.py`` from this directory.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent

INDICATORS = ("PEXT", "RR", "TM", "TVAR", "WD", "HW", "RX", "SPI", "SPEI")

GDL_MODELS = ("CAN_ESM5", "UK_ESM1")
GDL_REGIONS = ("AFGr101", "AFGr102", "USAr101")
SSP_INDEX = {"hist": 0, "ssp126": 1, "ssp534": 2}

#: (model, ssp, region, indicator) cells left empty in gdl_tiny_gdlcode.csv.
MISSING_CELLS = {
    ("CAN_ESM5", "hist", 1950, "AFGr101", "SPEI"),
    ("UK_ESM1", "ssp126", 2016, "USAr101", "HW"),
}


def fixture_value(model_i: int, ssp: str, year: int, region_i: int, ind_i: int) -> float:
    """Deterministic cell value; replicated in test_gdl_io.py."""
    return model_i * 1000 + SSP_INDEX[ssp] * 100 + (year - 1900) + region_i * 0.5 + ind_i * 0.01


def _wrap(inner: str) -> str:
    """Apply the double-CSV encoding to one line."""
    return '"' + inner.replace('"', '""') + '"'


def _rows_gdlcode() -> list[tuple[str, str, int, str]]:
    rows: list[tuple[str, str, int, str]] = []  # (model, ssp, year, region)
    for model in GDL_MODELS:
        for region in GDL_REGIONS:
            for year in range(1950, 1960):
                rows.append((model, "hist", year, region))
            for year in range(2015, 2025):
                rows.append((model, "ssp126", year, region))
            if model == "CAN_ESM5":
                for year in range(2040, 2050):
                    if year == 2045:  # coverage hole
                        continue
                    rows.append((model, "ssp534", year, region))
    return rows


def _rows_country() -> list[tuple[str, str, int, str]]:
    rows: list[tuple[str, str, int, str]] = []
    for region in ("AFG", "USA"):
        for year in range(1950, 1955):
            rows.append(("CAN_ESM5", "hist", year, region))
        for year in range(2015, 2020):
            rows.append(("CAN_ESM5", "ssp126", year, region))
    return rows


def _write(path: Path, region_col: str, rows, regions, missing) -> None:
    model_index = {m: i for i, m in enumerate(GDL_MODELS)}
    region_index = {r: i for i, r in enumerate(regions)}
    header = f'year,"{region_col}","ssp","model",' + ",".join(
        f'"{name}"' for name in INDICATORS
    )
    lines = [_wrap(header)]
    for model, ssp, year, region in rows:
        cells = []
        for ind_i, ind in enumerate(INDICATORS):
            if (model, ssp, year, region, ind) in missing:
                cells.append("")
            else:
                cells.append(
                    f"{fixture_value(model_index[model], ssp, year, region_index[region], ind_i):.4f}"
                )
        inner = f'{year},"{region}","{ssp}","{model}",' + ",".join(cells)
        lines.append(_wrap(inner))
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
    print(f"wrote {path.name}: {len(lines) - 1} data rows")


def main() -> None:
    _write(
        HERE / "gdl_tiny_gdlcode.csv",
        "gdlcode",
        _rows_gdlcode(),
        GDL_REGIONS,
        MISSING_CELLS,
    )
    _write(
        HERE / "gdl_tiny_country.csv",
        "iso3",
        _rows_country(),
        ("AFG", "USA"),
        set(),
    )


if __name__ == "__main__":
    main()
