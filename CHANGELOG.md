# Changelog

## 1.0.0

First public release, accompanying the TYLER paper.

- Analogue emulation of country-level indicators along any GMT pathway (absolute GMT or warming
  above 1850-1900), deterministic (`EmulatorConfig()`) and probabilistic (`EmulatorConfig.ensemble()`).
- Closed-form surrogates with GAMS export and uncertainty variants (`tyler fit-surrogate`).
- `tyler fetch-data` for the archived country indicator dataset; a small sample dataset ships with
  the package.
- Command line: `fetch-data`, `ingest`, `emulate`, `fit-surrogate`, `precompute-splines`, `doctor`.
