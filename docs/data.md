# The TYLER country indicator dataset

TYLER emulates from an archive of climate-model simulations: the global-mean temperature (GMT) of
every simulation and annual country-level indicators of the same simulations. The archive is
published as a separate data record on Zenodo ([doi:10.5281/zenodo.25017823](https://doi.org/10.5281/zenodo.25017823), CC BY 4.0) and downloaded with

```bash
tyler fetch-data                    # default: gmt + area
tyler fetch-data --what all         # gmt, area, popstatic and the raw tables
tyler fetch-data --dest /some/dir   # instead of $TYLER_DATA_DIR or ~/.cache/tyler
```

Every file is checked against the sha256 in the package's registry before it is unpacked.

## Contents

| Item | What | Size |
|---|---|---|
| `gmt` | GMT library: one `GTS_<model>_1850_2300.txt` per climate model, 9 rows (historical, hist-natural, ssp119, ssp126, ssp245, ssp370, ssp460, ssp534-over, ssp585) × 451 years (1850-2300), `NA` where a run does not exist | < 1 MB |
| `area` | Indicator store, area-weighted country means | ~340 MB (+ ~1 GB cube built locally) |
| `popstatic` | Indicator store, population-weighted with a static 2015 population (the same weights in the historical and projection periods) | ~320 MB (+ ~1 GB) |
| `raw` | The country tables the stores are built from (CSV) | ~2.3 GB |

## Coverage

- **Climate models (10):** CanESM5, CNRM-CM6-1, CNRM-ESM2-1, EC-Earth3, GFDL-ESM4, IPSL-CM6A-LR,
  MIROC6, MPI-ESM1-2-HR, MRI-ESM2-0, UKESM1-0-LL: the ISIMIP3b bias-adjusted CMIP6 simulations
  (member r1i1p1f1; r1i1p1f2 for CNRM-CM6-1, CNRM-ESM2-1 and UKESM1-0-LL).
- **Scenarios:** historical (1850-2014) and SSP1-1.9, SSP1-2.6, SSP2-4.5, SSP3-7.0, SSP4-6.0,
  SSP5-3.4-OS and SSP5-8.5 (2015-2100) where ISIMIP3b provides them. Coverage is uneven by design:
  not every model ran every scenario (SSP4-6.0 only for IPSL-CM6A-LR and MRI-ESM2-0). SSP5-3.4-OS is
  labelled `ssp534` in the stores.
- **Countries:** 257 ISO3 codes.
- **Indicators:** 51 annual indicators (temperature day-count bins, Tmax exceedances, annual
  temperature aggregates and variability, precipitation totals, intensity and extremes, heatwaves,
  SPEI-6 extreme-drought duration); see [indicators.md](indicators.md).

## Processing

Indicators are computed from daily ISIMIP3b fields (tasmin, tasmax, tas, pr) on the 0.5° grid and
aggregated to countries with exact fractional-coverage zonal statistics. Indicators marked
*per-model* in [indicators.md](indicators.md) are calibrated within each model (e.g. SPEI is fitted
per model on 1981-2010), so compare them within a model.

`tyler ingest` builds a store from the raw tables and runs quality checks at read time:
day-count bins must add up to the days of the year, all-zero blocks and fill rows are masked to NaN,
and every check is listed in the store's `_qc_report.csv`. The stores in the data record were built
with the packaged ingest configuration:

```bash
tyler ingest --format isimip3b --data-config isimip3b_country51 --weight area --out <dir>
tyler ingest --format isimip3b --data-config isimip3b_country51 --weight popstatic --out <dir>
```

## Known issues

- Four December months in the ISIMIP3b source files contain missing values (EC-Earth3 historical
  1927; UKESM1-0-LL and IPSL-CM6A-LR SSP2-4.5 2096; MIROC6 SSP5-8.5 2096). They were patched before
  computing the indicators (temperature interpolated in time, precipitation filled from the previous
  December). Precipitation extremes, SPEI-6 and some temperature-variability indicators of those
  years are therefore approximate; they are kept and listed as `approximate` in `_qc_report.csv`.
- The EC-Earth3 historical GMT is missing for 1927 (`NA` in the GMT library).
- Heatwave indicators (`HW*`) of entirely Southern-Hemisphere countries are NaN in 2100 (a summer
  season extending into 2101 is not available).
- Population-weighted values of 12 uninhabited territories are NaN.

## Licence and citation

CC BY 4.0. Please cite the data record and the TYLER paper, and acknowledge ISIMIP (Lange & Büchner,
ISIMIP3b bias-adjusted climate input data) and the CMIP6 modelling groups.
