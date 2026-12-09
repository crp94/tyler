# TYLER: climate emulation along any warming pathway

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25018400.svg)](https://doi.org/10.5281/zenodo.25018400) [![PyPI](https://img.shields.io/pypi/v/tyler-emulator)](https://pypi.org/project/tyler-emulator/) [![tests](https://github.com/crp94/tyler/actions/workflows/test.yml/badge.svg)](https://github.com/crp94/tyler/actions/workflows/test.yml)

TYLER turns an annual global-mean temperature (GMT) pathway into country-level climate indicators
(hot days, heatwaves, temperature and precipitation extremes, drought duration, …), including for
**overshoot pathways** that rise above a warming level and come back down.

It needs no training. For every year of the input, TYLER finds the climate-model years whose 3-year
GMT window best matches the input in level and local trend, and returns the indicators those
simulated years actually produced. Because matching uses the direction of change, years on the
cooling side of an overshoot are matched to cooling analogues where the archive has them.

TYLER also fits **closed-form surrogates** (small differentiable functions of GMT and its recent
history) and exports them as GAMS models, so integrated assessment models (IAMs) can use the
indicators inside their solvers.

- Web explorer, no installation needed: <https://tyler.eunice-erc.eu/>
- Dataset: country indicators of 10 CMIP6 models (ISIMIP3b), [doi:10.5281/zenodo.25017823](https://doi.org/10.5281/zenodo.25017823); see [docs/data.md](docs/data.md)

## Install

```bash
pip install tyler-emulator
```

> The PyPI package is called **`tyler-emulator`**; `pip install tyler` installs an unrelated package.
> The import name is `tyler`.

Python ≥ 3.11. For the notebooks: `pip install "tyler-emulator[notebooks]"`.

## Quickstart

A small sample of the dataset ships with the package, so this runs offline:

```python
import numpy as np
import tyler
from tyler import paths
from tyler.anchoring import config_for_anchor

library = tyler.EmulatorLibrary.load(paths.sample_gmt_dir())        # GMT of the climate models
store = tyler.IndicatorStore.open(paths.sample_store_dir(), "country", backend="parquet")

years = np.arange(2015, 2101)                                         # warming above 1850-1900 (K)
dT = np.where(years <= 2060, 1.2 + 0.8 * (years - 2015) / 45, 2.0 - 0.6 * (years - 2060) / 40)
pathway = tyler.Trajectory.from_delta(dT, start_year=2015)

config = config_for_anchor(tyler.EmulatorConfig.ensemble(), "per-donor")   # TYLER-ens
emulator = tyler.TylerEmulator(library, config, indicator_store=store, input_anchor="per-donor")
bands = tyler.project_indicators(emulator.emulate(pathway, seed=0), store).bands()
bands[(bands.region == "IND") & (bands.indicator == "TX30")].head()
```

For the full dataset (10 models, 257 countries, 51 indicators):

```bash
tyler fetch-data                      # GMT library + area-weighted store into ~/.cache/tyler
tyler emulate --trajectory my_pathway.txt --start-year 2015 --delta --anchor per-donor \
    --store area --seed 0 --output my_run
```

`my_pathway.txt` holds one warming value per year. The run writes `emulation.parquet` (which
climate-model year was matched for each input year), `projection.parquet` (all members),
`bands.parquet` (mean and quantiles per country, indicator and year) and `provenance.json`.

## Notebooks

| Notebook | Contents |
|---|---|
| [01 Quickstart](notebooks/01_quickstart.ipynb) | Emulate an overshoot pathway, inspect the matches, plot country indicators |
| [02 Ensembles and uncertainty](notebooks/02_ensembles_and_uncertainty.ipynb) | Deterministic TYLER vs TYLER-ens, input noise, matching diagnostics |
| [03 Closed-form surrogates](notebooks/03_closed_form_surrogates.ipynb) | Fit surrogates, check held-out skill, export GAMS models |
| [04 Full dataset](notebooks/04_full_dataset.ipynb) | Download the dataset, emulate all countries, look at hysteresis |
| [05 Many pathways](notebooks/05_many_pathways.ipynb) | Loops over pathway families, timing and the match cache |

Notebooks 01-03 and 05 run offline on the sample data.

## Command line

| Command | Purpose |
|---|---|
| `tyler fetch-data` | Download the dataset items `gmt`, `area`, `popstatic`, `raw` (checksummed) |
| `tyler emulate` | Emulate one pathway (absolute GMT or `--delta` warming), optionally project indicators |
| `tyler fit-surrogate` | Fit closed-form surrogates and export GAMS models |
| `tyler ingest` | Build an indicator store from country indicator tables (e.g. the raw CSVs of the dataset) |
| `tyler precompute-splines` | Warm the matching cache of a GMT library |
| `tyler doctor` | Check the GMT library and indicator stores |

`tyler <command> --help` lists every option.

## How it works

1. **Input.** A warming pathway (K above 1850-1900) or absolute GMT. With `--anchor per-donor`,
   each climate model's GMT is compared as warming above its own 1850-1900 mean.
2. **Matching.** For each target year, a centred 3-year window of the input is compared with every
   3-year window of every scenario of every donor model. The cost combines level distance
   (weight 0.75, Gaussian-weighted towards the centre year) and slope distance (weight 0.25).
3. **Members.** Deterministic TYLER keeps the best window per donor model (one member per model).
   TYLER-ens keeps the five best per model and draws 50 members with softmax weights on the cost.
4. **Lookup.** Each member reads the country indicators of its matched (model, scenario, year).

See [docs/method.md](docs/method.md), the paper, and [docs/user_guide.md](docs/user_guide.md) for
every configuration option. All opt-in extensions are off by default.

## Data

The country indicator dataset is archived on Zenodo ([doi:10.5281/zenodo.25017823](https://doi.org/10.5281/zenodo.25017823), CC BY 4.0) and downloaded with
`tyler fetch-data`; see [docs/data.md](docs/data.md) and [docs/indicators.md](docs/indicators.md).
To use your own indicators, build a store with `tyler ingest` from tables in the same layout.

## Tests

```bash
pip install "tyler-emulator[dev]"
pytest
```

## Citing

If you use TYLER, please cite the software ([doi:10.5281/zenodo.25018400](https://doi.org/10.5281/zenodo.25018400); see [CITATION.cff](CITATION.cff)); if
you use the dataset, cite the data record as well.

## Licence

Code: MIT (see [LICENSE](LICENSE)). Dataset: CC BY 4.0. The dataset is derived from ISIMIP3b
bias-adjusted CMIP6 simulations; please also acknowledge ISIMIP and the CMIP6 modelling groups.

## Acknowledgements

Supported by the European Research Council (ERC) under grant agreement No. 101044703 (EUNICE).
