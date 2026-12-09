# Method

This is a short description of what the code computes; the paper has the full formulation and the
evaluation.

## Inputs

- **Pathway** `T = (T_1, …, T_Y)`: annual GMT. Either absolute (°C) or warming above 1850-1900
  (`Trajectory.from_delta`, CLI `--delta`). Warming inputs are anchored to the archive with
  `input_anchor`: `per-donor` (the paper's setting) compares the input with each donor model's own
  warming above its 1850-1900 mean; `pool` adds the donor models' mean 1850-1900 GMT and matches in absolute space.
- **Archive**: for each donor model `m` and scenario `s`, the GMT series `G^{m,s}(y)` and country
  indicators `C^{m,s}_q(y, r)` (indicator `q`, country `r`).

## Matching

For each target year `t`, TYLER takes the centred 3-year window of the input
`x_t = (T_{t-1}, T_t, T_{t+1})` and compares it with every 3-year window `ξ_c` of every donor series,
`c = (m, s, y)`:

- **level distance** `d_lev = Σ_j w_j |x_{t,j} − ξ_{c,j}|` with Gaussian weights centred on the
  target year (`w ≈ (0.25, 0.49, 0.25)`, strength γ = 2);
- **slope distance** `d_grad`: Euclidean distance between the derivative-spline coefficients of the
  two windows (at W = 3: the two consecutive annual differences);
- **cost** `L = 0.75 d_lev + 0.25 d_grad`.

SSP windows are built on each donor's SSP series spliced onto its own historical run, so windows
crossing 2014/2015 exist; series ends are edge-padded so 2014 and 2100 are reachable. Candidates are
restricted to 1950-2100 and to scenarios with indicator data.

## Members and lookup

- **TYLER** (deterministic): per donor model, the lowest-cost window (`top_k=1`), one member per
  model (`EmulatorConfig(model_sampling="fixed")` with `TylerEmulator.emulate_per_donor`).
- **TYLER-ens** (`EmulatorConfig.ensemble()`): per donor model and year, the five lowest-cost
  windows form a pool; 50 members are drawn, one donor model per member, with softmax weights
  `exp(−(L − L_min)/τ)`, τ = 0.05. Random numbers come from explicit seeded generators.

Each member then reads `C^{m,s}_q(y, r)` at its matched `(m, s, y)` for every country and indicator
(`project_indicators`). `IndicatorProjection.bands()` summarises members by mean and quantiles.

Because the slope enters the cost, a year on the falling side of an overshoot is preferentially
matched to falling windows of the archive (e.g. SSP5-3.4-OS after its peak, or SSP1-1.9), so
indicators can differ between the warming and the cooling side at the same warming level.

## Closed-form surrogates

`tyler fit-surrogate` fits, per country, indicator and donor model, closed-form functions of GMT and
path states (lagged GMT, smoothed GMT, cumulative exceedance above a threshold), chooses the form by
skill on a held-out scenario (e.g. the overshoot scenario SSP5-3.4-OS), and exports:

- `coefficients.csv`, `fits_summary.csv`, `validation_report.csv`;
- `surrogate_model_<MODEL>.gms`: standalone GAMS equation-mode models with the recursive path states;
- optional uncertainty exports (`--uq per_model mean_cov quantile`): per-model ensembles, a
  multi-model mean and covariance, quantile surrogates.

`python -m tyler.surrogate.gams_smoke` compiles and solves generated models with GAMS and checks
values and GMT derivatives against Python.
