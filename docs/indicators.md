# Indicators

The TYLER country dataset holds 51 annual indicators per country, climate model, scenario and year
(set `isimip3b_country51`). The paper uses the 39 non-redundant ones (set `isimip3b_country39`,
column *Paper*) and highlights 7 core indicators (bold). Select a set with
`IndicatorStore.open(..., indicator_set="isimip3b_country39")` or `--indicator-set`.

Indicators marked *per-model* are calibrated within each climate model (thresholds or
distribution fits relative to the model's own reference period); compare them within a model.

| Key | Description | Units | Paper | Notes |
|---|---|---|---|---|
| `TM5_ltm10` | Days with daily mean temperature below -10 °C | days/yr | yes | bin of TM5 |
| `TM5_m10_m5` | Days with daily mean temperature from -10 to -5 °C | days/yr | yes | bin of TM5 |
| `TM5_m5_0` | Days with daily mean temperature from -5 to 0 °C | days/yr | yes | bin of TM5 |
| `TM5_0_5` | Days with daily mean temperature from 0 to 5 °C | days/yr | yes | bin of TM5 |
| `TM5_5_10` | Days with daily mean temperature from 5 to 10 °C | days/yr | yes | bin of TM5 |
| `TM5_10_15` | Days with daily mean temperature from 10 to 15 °C | days/yr | yes | bin of TM5 |
| `TM5_15_20` | Days with daily mean temperature from 15 to 20 °C | days/yr | yes | bin of TM5 |
| `TM5_20_25` | Days with daily mean temperature from 20 to 25 °C | days/yr | yes | bin of TM5 |
| `TM5_25_30` | Days with daily mean temperature from 25 to 30 °C | days/yr | yes | bin of TM5 |
| **`TM5_gt30`** | Days with daily mean temperature of 30 °C or more | days/yr | yes | bin of TM5 |
| `PRb_0_1` | Days with precipitation below 1 mm | days/yr | yes | bin of PRb |
| `PRb_1_10` | Days with precipitation from 1 to 10 mm | days/yr | yes | bin of PRb |
| `PRb_10_20` | Days with precipitation from 10 to 20 mm | days/yr | yes | bin of PRb |
| `PRb_20_50` | Days with precipitation from 20 to 50 mm | days/yr | yes | bin of PRb |
| `PRb_gt50` | Days with precipitation of 50 mm or more | days/yr | yes | bin of PRb |
| **`spei_6_dur_x`** | Months in extreme drought (SPEI-6 ≤ -2) | months/yr | yes | per-model |
| **`TX30`** | Days with maximum temperature above 30 °C | days/yr | yes |  |
| `TX35` | Days with maximum temperature above 35 °C | days/yr | yes |  |
| `TX40` | Days with maximum temperature above 40 °C | days/yr | yes |  |
| `TX27_5` | Days with maximum temperature above 27.5 °C | days/yr | yes |  |
| **`RX1`** | Maximum 1-day precipitation (Rx1day) | mm | yes |  |
| `P_above_20` | Days with precipitation above 20 mm (R20mm) | days/yr |  |  |
| `P_above_50` | Days with precipitation above 50 mm (R50mm) | days/yr |  |  |
| `CWD` | Longest run of consecutive wet days | days/yr | yes |  |
| **`TM`** | Annual mean temperature | degC | yes |  |
| `TN` | Annual mean of daily minimum temperature | degC | yes |  |
| `TX` | Annual mean of daily maximum temperature | degC | yes |  |
| `TXX` | Hottest day (annual maximum of Tmax, TXx) | degC | yes |  |
| `TNN` | Coldest night (annual minimum of Tmin, TNn) | degC | yes |  |
| `DTR` | Mean daily temperature range | degC |  |  |
| `TN0` | Frost days (minimum temperature below 0 °C) | days/yr | yes |  |
| `TX5` | Days with maximum temperature below 5 °C | days/yr | yes |  |
| `TXMID` | Days with maximum temperature from 5 to 30 °C | days/yr | yes |  |
| `TVAR` | Day-to-day temperature variability | degC | yes |  |
| `SIGMA2` | Variance of daily temperature over the year | degC^2 | yes |  |
| `T_POLY1` | Annual sum of daily temperature (polynomial term 1) | degC day |  |  |
| `T_POLY2` | Annual sum of squared daily temperature (polynomial term 2) | degC^2 day |  |  |
| `T_POLY3` | Annual sum of cubed daily temperature (polynomial term 3) | degC^3 day |  |  |
| `T_POLY4` | Annual sum of daily temperature to the fourth power (polynomial term 4) | degC^4 day |  |  |
| **`RR`** | Annual total precipitation | mm/yr | yes |  |
| `RX` | Maximum 5-day precipitation (Rx5day) | mm | yes |  |
| `WD` | Wet days (precipitation above 1 mm) | days/yr | yes |  |
| `W` | Wet days (precipitation of 1 mm or more, masked field) | days/yr |  |  |
| `PWT` | Total precipitation on wet days | mm/yr |  |  |
| `PWA` | Mean precipitation per wet day | mm/day | yes |  |
| `PEXT` | Precipitation on extreme days (1981-2010 threshold) | mm | yes | per-model |
| `PEXT_rob_ref` | Precipitation on extreme days (1965-1994 threshold) | mm |  | per-model |
| **`HW`** | Heatwave degree-days (runs of 5+ days) | degC day | yes | per-model |
| `HW3` | Heatwave degree-days (runs of 3+ days) | degC day | yes | per-model |
| `HW_rob_ref` | Heatwave degree-days, 5+ days (1965-1994 threshold) | degC day |  | per-model |
| `HW3_rob_ref` | Heatwave degree-days, 3+ days (1965-1994 threshold) | degC day |  | per-model |

Definitions follow the data README of the archived dataset (`README.md` in the data record).
