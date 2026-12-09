# User guide: configuration and performance

TYLER is configured through `tyler.EmulatorConfig` (an immutable dataclass) and
`tyler.IndicatorStore`. `EmulatorConfig()` is the published deterministic operating point and
`EmulatorConfig.ensemble()` the probabilistic TYLER-ens; both accept field overrides. Every option
below that is not part of these presets is **opt-in** and off by default.

From the CLI, put any fields in a TOML file and pass `tyler emulate --config-toml my.toml`
(`--n-samples` and `--top-k` override the file).

## Data locations

| What | Resolution order |
|---|---|
| Data directory | argument → `$TYLER_DATA_DIR` → `$XDG_CACHE_HOME/tyler` → `~/.cache/tyler` |
| GMT library | argument / `--temperature-dir` → `$TYLER_GMT_DIR` → `./data/projections_temperatures_isimip3b` → `<data dir>/gmt` |
| Indicator store | argument / `--store-cache-dir` / `--store area\|popstatic` → `$TYLER_STORE_DIR` → `<data dir>/stores/<weight>` |

`tyler.paths` exposes these (`data_dir`, `gmt_dir`, `store_dir`, `sample_gmt_dir`, `sample_store_dir`).

## Matching

| Field | Default | Meaning |
|---|---|---|
| `window_size` | 3 | Window length W (odd). 1 = level-only matching |
| `spline_degree` | auto | Degree of the derivative spline, `min(3, max(1, W − 2))` |
| `magnitude_weight`, `gradient_weight` | 0.75, 0.25 | Weights of the level and slope terms |
| `temporal_weighting`, `center_weight_strength` | `"center"`, 2.0 | Gaussian weights centred on the target year |
| `year_range` | (1950, 2100) | Admissible donor years |
| `active_scenarios` | historical + SSPs with data | Donor scenarios |
| `max_temperature_distance` | 2.0 | Candidate tolerance (°C); the closest candidate is used if none is within it |
| `level_space`, `reference_period` | `"absolute"`, (1995, 2014) | `"historical_anomaly"` matches levels as anomalies over the reference period (set automatically by the `per-donor` anchor with 1850-1900) |
| `matching_backend` | `"exact"` | `"lattice"`: a certified proposer that re-ranks with the exact cost and falls back to it when it cannot certify; same matches |

## Ensembles

| Field | Default (TYLER / TYLER-ens) | Meaning |
|---|---|---|
| `top_k` | 1 / 5 | Candidate pool per year and donor model |
| `n_samples` | 1 / 50 | Members drawn |
| `weight_kernel`, `weight_temperature` | `"softmax"`, 0.05 | Member-draw weights `exp(−(L − L_min)/τ)`; `"uniform"` ignores the cost |
| `adaptive_temperature`, `target_ess` | `"fixed"`, None | `"target_ess"` picks τ per step to reach an effective sample size |
| `model_sampling` | `"per_member"` | One donor model per member; `"per_year"` redraws the model every year |

`emulate(..., input_noise=k, input_noise_seed=s)` adds AR(1) noise with `k` times the archive's GMT
interannual variability (sd ≈ 0.10 °C, lag-1 autocorrelation ≈ 0.39) to the input before matching
(`tyler.gmt_noise`, `tyler.with_gmt_noise` for the noise alone).

## Overshoot and sequence controls (opt-in)

| Field | Default | Meaning |
|---|---|---|
| `drawdown_weight` | 0 | Adds the distance between input and candidate drawdown below their running (smoothed) GMT peak |
| `cooling_match_policy` | `"ignore"` | `"prefer"` down-weights warming analogues on cooling years; `"require"` rejects them (and raises if none exist) |
| `asymmetric_slope_weight` | 0 | Penalty when candidate and input slopes have opposite signs |
| `sequence_matching` | `"independent"` | `"dp"`: Viterbi choice of whole donor paths with `switch_penalty` (change of donor curve) and `jump_penalty` (non-consecutive donor years) over the `sequence_top_m` best candidates per year |
| `gradient_window`, `gradient_normalization`, `gradient_features`, `gradient_presmooth` | W, `"none"`, `"spline"`, 0 | Alternative slope features (longer windows, normalisation, multiscale slopes, pre-smoothing) |

Donor-anomaly bias correction: `tyler.climatology.anomaly_offsets(library, store)` gives offsets
that `project_indicators(..., value_offsets=...)` adds to the matched values, replacing each donor
model's mean state by the multi-model mean.

## Performance

| Option | Default | Effect |
|---|---|---|
| `IndicatorStore.open(..., backend=...)` | `"mmap"` (`$TYLER_STORE_BACKEND`) | Memory-mapped dense cube; falls back to parquet (with a warning) when the cube is missing. `store.build_mmap()` builds it; `tyler fetch-data` does so automatically |
| `backend="mmap-i16"` | off | int16-quantised cube (`store.build_mmap_i16()`); values within half a quantisation step |
| `EmulatorConfig(match_cache=True)` | off | Exact-key cache of matches for loops over similar pathways; identical results |
| `EmulatorConfig(batch_tensorization=True, batch_chunk_size=256)` | off | Vectorised matching across many pathways in `emulate_batch` |
| `tyler precompute-splines` | – | Builds the window cache of a GMT library once |

`with tyler.fastpath.disabled(): ...` runs the slower reference implementation of the lookup path,
which gives bitwise identical results.

## Outputs

- `EmulationResult.frame`: one row per member and input year: matched `model`, `scenario`, `year`,
  `matched_temp`, `distance`. `result.matching` records the effective matching settings.
- `IndicatorProjection.frame`: one row per member, input year, country and indicator.
- `IndicatorProjection.bands(q=...)`: mean, standard deviation and quantiles per
  (input year, country, indicator).
- `TylerEmulator.diagnostics(trajectory)`: candidate-pool and direction diagnostics; does not change
  results.
