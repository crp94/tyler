# TYLER sample data

A small subset of the TYLER country indicator dataset (area-weighted), shipped with the package so
the examples and tests run offline:

- climate models: CAN_ESM5, GFDL_ESM4, MRI_ESM2, UK_ESM1
- countries (ISO3): AUS, BRA, CHN, DEU, EGY, ESP, IDN, IND, ITA, NGA, USA, ZAF
- indicators: TM5_ltm10, TM5_m10_m5, TM5_m5_0, TM5_0_5, TM5_5_10, TM5_10_15, TM5_15_20, TM5_20_25, TM5_25_30, TM5_gt30, TX30, TX35, TM, HW, spei_6_dur_x, RX1, RR
- scenarios: historical (1850-2014) and every SSP of each model (2015-2100)

`store/` is an indicator store (open with `tyler.IndicatorStore.open(tyler.paths.sample_store_dir(), "country")`); `gmt/` holds the global-mean temperature library of the same models.
The full dataset (10 models, 257 countries, 51 indicators) is downloaded with `tyler fetch-data`.
Licence: CC BY 4.0, like the full dataset.
