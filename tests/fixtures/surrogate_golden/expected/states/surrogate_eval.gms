$onText
Surrogate evaluation template.

Load coefficients.csv into 4-D parameters (coef / knot / scale) and evaluate
the indicator as a single linear combination of basis terms. Inactive
(form-excluded) terms default to zero, so the same expression works for
every one of the 256 candidate forms.

Inputs at runtime (provide as scalars or per-time-step parameters):
  T_input          : current-year GMT                        (all forms)
  T_bar_input      : 30-yr trailing mean of GMT              (Tier C: A/B/AK/KA/DEP/TP/RD)
  T_lag1..3_input  : GMT at year t-1 .. t-3                  (Tier B: L/D/LP/DS/X/XD/ACC)
  T_lag5_input     : GMT at year t-5                         (Tier B: LAGP/DH5)
  T_lag10_input    : GMT at year t-10                        (Tier B: LAGP/DH10)
  T_win5/10_input  : mean GMT over years t-5..t-1 / t-10..t-1 (Tier C: LW5/LW10)
  EWMA_xx_input    : EWMA states, lam in {.30,.50,.80,.90,.95,.99} (Tier C: EW*)
  RUNMAX_input     : running max of GMT along the trajectory (Tier C: MSF/DD/TD/RMK)
  RUNMAXL1_input   : running max at year t-1                 (Tier C: MSD1)
  CExx_input       : cumulative exceedance states at theta_q25/50/75/90 (Tier C: CE*)
  CDD_input        : cumulative drawdown sum(RUNMAX - T)     (Tier C: CDD/CDH)
  CUP_input        : cumulative positive increments sum(max(0, dT)) (Tier C: CUP)
  TVOL80/95_input  : gradient-volatility EWMAs, lam in {.80,.95} (Tier C: VOL*)
  LMAX95/99_input  : leaky running max, mu in {.95,.99}      (Tier C: LM*)
  TSP_input        : years since the last running-max peak   (Tier C: TSP)
  DDM90_input      : discounted drawdown memory (rho = 0.9)  (Tier C: DDM)

Tier-B lag inputs in a time-indexed model. Before the first period use the
shipped history (initial_history.csv); only if it is shorter than K pad with
the OLDEST available value (the trajectory's first value T('t1') in a cold
start) -- the Python convention, NOT the current T(t):
  T_lagK(t) = T(t-K)$(ord(t) > K) + T('t1')$(ord(t) <= K);   * cold start

Tier-C state recursions (one line each; initialise at the first period):
  EWMA_xx(t)  = lam*EWMA_xx(t-1) + (1-lam)*T(t);   * lam in {.30,.50,.80,.90,.95,.99}
  RUNMAX(t)   = max(RUNMAX(t-1), T(t));
  RUNMAXL1(t) = RUNMAX(t-1);
  T_win5(t)   = (sum(tt$(ord(tt) >= ord(t)-5  and ord(tt) < ord(t)), T(tt)) + T(t)$(ord(t) = 1))
                / max(1, min(ord(t)-1, 5));      * 0/0 at the first period -> T(t1)
  T_win10(t)  = (sum(tt$(ord(tt) >= ord(t)-10 and ord(tt) < ord(t)), T(tt)) + T(t)$(ord(t) = 1))
                / max(1, min(ord(t)-1, 10));
  (with shipped history the sums run over history + model periods; ord() then
   counts the history periods too)
  CExx(t)     = CExx(t-1) + max(0, T(t) - knot(...,'CE_qxx'));  * xx in {25,50,75,90}
  CDD(t)      = CDD(t-1) + (RUNMAX(t) - T(t));
  CUP(t)      = CUP(t-1) + max(0, T(t) - T(t-1));
  TVOLxx(t)   = lam*TVOLxx(t-1) + (1-lam)*sqr(T(t) - T(t-1));   * lam in {.80,.95}
  LMAXxx(t)   = max(T(t), mu*LMAXxx(t-1) + (1-mu)*T(t));        * mu in {.95,.99}
  TSP(t)      = (TSP(t-1) + 1)$(T(t) < RUNMAX(t));
  DDM90(t)    = 0.9*DDM90(t-1) + (RUNMAX(t) - T(t));
$offText

Sets
    iso3                "ISO-3 country codes"
    indicator           "climate-extreme indicator labels"
    climate_model       "climate model id (matches surrogate fit)"
    term / 'intercept', 'T', 'T^2', 'T^3', 'T^4', 'T^5', 'Tc', 'Tc^2', 'Tc^3', 'Tc^4', 'Tc^5', 'cheb_1', 'cheb_2', 'cheb_3', 'cheb_4', 'cheb_5', 'cheb_6', 'cheb_7', 'logT', 'T*logT', 'exp_pos', 'exp_neg', 'exp_pos_w', 'rbf_1', 'rbf_2', 'rbf_3', 'rbf_4', 'rbf_5', 'rbf_6', 'rbf_7', 'rbf_8', 'rbf_9', 'lor_1', 'lor_2', 'lor_3', 'lor_4', 'lor_5', 'lor_6', 'lor_7', 'agl_1', 'agl_2', 'agl_3', 'agr_1', 'agr_2', 'agr_3', 'sig_1', 'sig_2', 'sig_3', 'sig_4', 'sig_5', 'sig_6', 'sig_7', 'sigw_1', 'sigw_2', 'sigw_3', 'sigw_4', 'sigw_5', 'sp_1', 'sp_2', 'sp_3', 'sp_4', 'sp_5', 'sp_6', 'sp_7', 'isp_1', 'isp_2', 'isp_3', 'isp_4', 'isp_5', 'isp_6', 'four_sin1', 'four_cos1', 'four_sin2', 'four_cos2', 'four_sin3', 'four_cos3', 'gomp_1', 'gomp_2', 'gomp_3', 'gomp_4', 'gomp_5', 'prb_1', 'prb_2', 'prb_3', 'prb_4', 'prb_5', 'rick_1', 'rick_2', 'rick_3', 'rick_4', 'rick_5', 'sqh_1', 'sqh_2', 'sqh_3', 'sqh_4', 'sqh_5', 'mm_1', 'mm_2', 'mm_3', 'mm_4', 'mm_5', 'ht_1', 'ht_2', 'ht_3', 'ht_4', 'ht_5', 'bcab_1', 'bcab_2', 'bcab_3', 'bcab_4', 'bcab_5', 'box_1', 'box_2', 'box_3', 'box_4', 'T_bar', 'T_bar^2', 'T*T_bar', 'T*T_bar^2', 'T^2*T_bar', 'T^3*T_bar', 'T^4*T_bar', 'dep_pos', 'dep_neg', 'T*dep_pos', 'T*dep_neg', 'T_above_k1', 'T_above_k2', 'T_above_k3', 'T_above_k4', 'T_above_k5', 'T_above_k6', 'T_above_k7', 'T_above_k8', 'T_above_k9', 'T_above_k10', 'T_above_k11', 'T_above_k12', 'T_above_k1^2', 'T_above_k2^2', 'T_above_k3^2', 'T_above_k4^2', 'T_above_k5^2', 'T_above_k6^2', 'T_above_k7^2', 'T_above_k8^2', 'T_above_k1^3', 'T_above_k2^3', 'T_above_k3^3', 'T_above_k4^3', 'T_above_k5^3', 'T_above_k6^3', 'T_above_k7^3', 'T_above_k8^3', 'T_above_k9^3', 'T_above_k10^3', 'T_above_k1*T_bar', 'T_above_k2*T_bar', 'T_above_k3*T_bar', 'T_above_k1*dT', 'T_above_k1*dT_pos', 'T_above_k1*dT_neg', 'T_lag1', 'T_lag2', 'T_lag3', 'T_lag5', 'T_lag10', 'dT', 'dT_lag1', 'd2T', 'dT_pos', 'dT_neg', 'dT3_pos', 'dT3_neg', 'dT5_pos', 'dT5_neg', 'dT10_pos', 'dT10_neg', 'T*T_lag1', 'T_lag1^2', 'T*dT', 'dT^2', 'sigT*dT', 'sigT*dT_neg', 'dT*T_bar', 'EWMA_30', 'EWMA_50', 'EWMA_80', 'EWMA_90', 'EWMA_95', 'EWMA_99', 'dep30_pos', 'dep30_neg', 'dep50_pos', 'dep50_neg', 'dep80_pos', 'dep80_neg', 'dep90_pos', 'dep90_neg', 'dep95_pos', 'dep95_neg', 'dep99_pos', 'dep99_neg', 'T*EWMA_80', 'T_win5', 'T_win10', 'win5_pos', 'win5_neg', 'win10_pos', 'win10_neg', 'DDOWN', 'T*DDOWN', 'dDDOWN', 'DDOWN^2', 'DDOWN*dT', 'D_above_d1', 'D_above_d2', 'D_above_d3', 'D_above_d4', 'CE_q25', 'CE_q50', 'CE_q75', 'CE_q90', 'T*CE_q50', 'TP_11', 'TP_12', 'TP_21', 'TP_22', 'TD_11', 'TD_12', 'TD_21', 'TD_22', 'CDD', 'T*CDD', 'CDD_above_c1', 'CDD_above_c2', 'CUP', 'T*CUP', 'TVOL_80', 'TVOL_95', 'sqrtV_80', 'T*TVOL_80', 'LDD_95', 'LDD_99', 'T*LDD_95', 'M_above_m1', 'M_above_m2', 'M_above_m3', 'TSP', 'DDM_90', 'dep_pos*DDOWN', 'SDDOWN', 'T*SDDOWN', 'SD_above_d1', 'SD_above_d2' /
    knot_linear(term)   "linear hinges max(0, T - k)"
    knot_squared(term)  "squared hinges max(0, T - k)^2"
    knot_cubed(term)    "cubed hinges max(0, T - k)^3 (RCS storage basis)"
    knot_tbar(term)     "hinge x adaptation max(0, T - k) * T_bar"
    centered(term)      "centered powers (T - c)^d"
    rbf(term)           "Gaussian bumps exp(-(T-c)^2 / (2 s^2))"
    lork(term)          "Lorentzian bumps 1/(1 + ((T-c)/s)^2)"
    aglk(term)          "left half-Gaussians exp(-max(0, c-T)^2/(2 s^2))"
    agrk(term)          "right half-Gaussians exp(-max(0, T-c)^2/(2 s^2))"
    sigk(term)          "logistic steps 1/(1 + exp(-(T-c)/s))"
    sigw(term)          "multi-scale logistic ladder (same formula, per-term s)"
    spk(term)           "softplus hinges s * log(1 + exp((T-c)/s))"
    ispk(term)          "monotone ramps min(1, max(0, (T-c)/s))"
    four_sin(term)      "Fourier sine features sin(pi (T-a)/s)"
    four_cos(term)      "Fourier cosine features cos(pi (T-a)/s)"
    gompk(term)         "Gompertz saturations exp(-exp(-(T-c)/s))"
    prbk(term)          "probit steps errorf((T-c)/s)"
    rickk(term)         "Ricker wavelets (1-z^2) exp(-z^2/2), z=(T-c)/s"
    sqhk(term)          "sqrt hinges sqrt(max(0, T-k))"
    mmk(term)           "Michaelis-Menten x/(1+x), x=max(0,(T-c)/s)"
    htk(term)           "heavy-tail saturations x/(1+x^2), x=max(0,(T-c)/s)"
    bcabk(term)         "bent cables (quadratic joint between two lines)"
    boxk(term)          "smooth boxcars sig((T-a)/s)(1-sig((T-b)/s)), s=(b-a)/4"
    ddk(term)           "drawdown hinges max(0, RUNMAX - T - d)"
    rmka(term)          "ratchet hinges max(0, RUNMAX - k)"
    cddk(term)          "cumulative-drawdown hinges max(0, CDD - c)"
    tpk(term)           "tensor hinges max(0, T-k) * max(0, T_bar-m)"
    tdk(term)           "tensor hinges max(0, T-k) * max(0, DDOWN-d)"
    ;
knot_linear(term)  = yes$(sameas(term,'T_above_k1') or sameas(term,'T_above_k2') or sameas(term,'T_above_k3')
                   or sameas(term,'T_above_k4') or sameas(term,'T_above_k5') or sameas(term,'T_above_k6')
                   or sameas(term,'T_above_k7') or sameas(term,'T_above_k8') or sameas(term,'T_above_k9')
                   or sameas(term,'T_above_k10') or sameas(term,'T_above_k11') or sameas(term,'T_above_k12'));
knot_squared(term) = yes$(sameas(term,'T_above_k1^2') or sameas(term,'T_above_k2^2') or sameas(term,'T_above_k3^2')
                   or sameas(term,'T_above_k4^2') or sameas(term,'T_above_k5^2') or sameas(term,'T_above_k6^2')
                   or sameas(term,'T_above_k7^2') or sameas(term,'T_above_k8^2'));
knot_cubed(term)   = yes$(sameas(term,'T_above_k1^3') or sameas(term,'T_above_k2^3') or sameas(term,'T_above_k3^3')
                   or sameas(term,'T_above_k4^3') or sameas(term,'T_above_k5^3') or sameas(term,'T_above_k6^3')
                   or sameas(term,'T_above_k7^3') or sameas(term,'T_above_k8^3') or sameas(term,'T_above_k9^3')
                   or sameas(term,'T_above_k10^3'));
knot_tbar(term)    = yes$(sameas(term,'T_above_k1*T_bar') or sameas(term,'T_above_k2*T_bar')
                       or sameas(term,'T_above_k3*T_bar'));
rbf(term)      = yes$(sameas(term,'rbf_1') or sameas(term,'rbf_2') or sameas(term,'rbf_3')
                   or sameas(term,'rbf_4') or sameas(term,'rbf_5') or sameas(term,'rbf_6')
                   or sameas(term,'rbf_7') or sameas(term,'rbf_8') or sameas(term,'rbf_9'));
lork(term)     = yes$(sameas(term,'lor_1') or sameas(term,'lor_2') or sameas(term,'lor_3')
                   or sameas(term,'lor_4') or sameas(term,'lor_5') or sameas(term,'lor_6')
                   or sameas(term,'lor_7'));
aglk(term)     = yes$(sameas(term,'agl_1') or sameas(term,'agl_2') or sameas(term,'agl_3'));
agrk(term)     = yes$(sameas(term,'agr_1') or sameas(term,'agr_2') or sameas(term,'agr_3'));
sigk(term)     = yes$(sameas(term,'sig_1') or sameas(term,'sig_2') or sameas(term,'sig_3')
                   or sameas(term,'sig_4') or sameas(term,'sig_5') or sameas(term,'sig_6')
                   or sameas(term,'sig_7'));
sigw(term)     = yes$(sameas(term,'sigw_1') or sameas(term,'sigw_2') or sameas(term,'sigw_3')
                   or sameas(term,'sigw_4') or sameas(term,'sigw_5'));
spk(term)      = yes$(sameas(term,'sp_1') or sameas(term,'sp_2') or sameas(term,'sp_3')
                   or sameas(term,'sp_4') or sameas(term,'sp_5') or sameas(term,'sp_6')
                   or sameas(term,'sp_7'));
ispk(term)     = yes$(sameas(term,'isp_1') or sameas(term,'isp_2') or sameas(term,'isp_3')
                   or sameas(term,'isp_4') or sameas(term,'isp_5') or sameas(term,'isp_6'));
four_sin(term) = yes$(sameas(term,'four_sin1') or sameas(term,'four_sin2') or sameas(term,'four_sin3'));
four_cos(term) = yes$(sameas(term,'four_cos1') or sameas(term,'four_cos2') or sameas(term,'four_cos3'));
gompk(term)    = yes$(sameas(term,'gomp_1') or sameas(term,'gomp_2') or sameas(term,'gomp_3')
                   or sameas(term,'gomp_4') or sameas(term,'gomp_5'));
prbk(term)     = yes$(sameas(term,'prb_1') or sameas(term,'prb_2') or sameas(term,'prb_3')
                   or sameas(term,'prb_4') or sameas(term,'prb_5'));
rickk(term)    = yes$(sameas(term,'rick_1') or sameas(term,'rick_2') or sameas(term,'rick_3')
                   or sameas(term,'rick_4') or sameas(term,'rick_5'));
sqhk(term)     = yes$(sameas(term,'sqh_1') or sameas(term,'sqh_2') or sameas(term,'sqh_3')
                   or sameas(term,'sqh_4') or sameas(term,'sqh_5'));
mmk(term)      = yes$(sameas(term,'mm_1') or sameas(term,'mm_2') or sameas(term,'mm_3')
                   or sameas(term,'mm_4') or sameas(term,'mm_5'));
htk(term)      = yes$(sameas(term,'ht_1') or sameas(term,'ht_2') or sameas(term,'ht_3')
                   or sameas(term,'ht_4') or sameas(term,'ht_5'));
bcabk(term)    = yes$(sameas(term,'bcab_1') or sameas(term,'bcab_2') or sameas(term,'bcab_3')
                   or sameas(term,'bcab_4') or sameas(term,'bcab_5'));
boxk(term)     = yes$(sameas(term,'box_1') or sameas(term,'box_2') or sameas(term,'box_3')
                   or sameas(term,'box_4'));
ddk(term)      = yes$(sameas(term,'D_above_d1') or sameas(term,'D_above_d2') or sameas(term,'D_above_d3')
                   or sameas(term,'D_above_d4'));
rmka(term)     = yes$(sameas(term,'M_above_m1') or sameas(term,'M_above_m2') or sameas(term,'M_above_m3'));
cddk(term)     = yes$(sameas(term,'CDD_above_c1') or sameas(term,'CDD_above_c2'));
tpk(term)      = yes$(sameas(term,'TP_11') or sameas(term,'TP_12') or sameas(term,'TP_21')
                   or sameas(term,'TP_22'));
tdk(term)      = yes$(sameas(term,'TD_11') or sameas(term,'TD_12') or sameas(term,'TD_21')
                   or sameas(term,'TD_22'));

Set smooth_term(term) "smooth-tier terms (C^1, no max/min/abs/hinge kinks)" / 'T', 'T^2', 'T^3', 'T^4', 'T^5', 'Tc', 'Tc^2', 'Tc^3', 'Tc^4', 'Tc^5', 'cheb_1', 'cheb_2', 'cheb_3', 'cheb_4', 'cheb_5', 'cheb_6', 'cheb_7', 'logT', 'T*logT', 'exp_pos', 'exp_neg', 'exp_pos_w', 'rbf_1', 'rbf_2', 'rbf_3', 'rbf_4', 'rbf_5', 'rbf_6', 'rbf_7', 'rbf_8', 'rbf_9', 'lor_1', 'lor_2', 'lor_3', 'lor_4', 'lor_5', 'lor_6', 'lor_7', 'sig_1', 'sig_2', 'sig_3', 'sig_4', 'sig_5', 'sig_6', 'sig_7', 'sigw_1', 'sigw_2', 'sigw_3', 'sigw_4', 'sigw_5', 'sp_1', 'sp_2', 'sp_3', 'sp_4', 'sp_5', 'sp_6', 'sp_7', 'four_sin1', 'four_cos1', 'four_sin2', 'four_cos2', 'four_sin3', 'four_cos3', 'gomp_1', 'gomp_2', 'gomp_3', 'gomp_4', 'gomp_5', 'prb_1', 'prb_2', 'prb_3', 'prb_4', 'prb_5', 'rick_1', 'rick_2', 'rick_3', 'rick_4', 'rick_5', 'box_1', 'box_2', 'box_3', 'box_4', 'T_bar', 'T_bar^2', 'T*T_bar', 'T*T_bar^2', 'T^2*T_bar', 'T^3*T_bar', 'T^4*T_bar', 'T_lag1', 'T_lag2', 'T_lag3', 'T_lag5', 'T_lag10', 'dT', 'dT_lag1', 'd2T', 'T*T_lag1', 'T_lag1^2', 'T*dT', 'dT^2', 'sigT*dT', 'dT*T_bar', 'EWMA_30', 'EWMA_50', 'EWMA_80', 'EWMA_90', 'EWMA_95', 'EWMA_99', 'T*EWMA_80', 'T_win5', 'T_win10', 'TVOL_80', 'TVOL_95', 'T*TVOL_80' /;

Parameters
    coef(iso3, indicator, climate_model, term)
    smooth_tier(iso3, indicator, climate_model)  "1 = chosen form is smooth tier (coefficients.csv smooth_tier)"
    knot(iso3, indicator, climate_model, term)   "primary frozen constant (knot/center/threshold)"
    scale(iso3, indicator, climate_model, term)  "secondary frozen constant (scale/width/2nd knot)"
    t_min(iso3, indicator, climate_model)
    t_max(iso3, indicator, climate_model)
    ;

* Load from coefficients.csv via csv2gdx / gdxxrw (per your toolchain).
* coef defaults to 0 -> inactive terms drop out automatically.

* Placeholder inputs: ABSOLUTE degC (the fits are in absolute GMT, 10-25 degC;
* an anomaly such as 3.0 aborts below). Replace with your model's values.
Scalar T_input        / 16.0 /;
Scalar T_bar_input    / 15.5 /;
Scalar T_lag1_input   / 15.95 /;
Scalar T_lag2_input   / 15.9 /;
Scalar T_lag3_input   / 15.85 /;
Scalar T_lag5_input   / 15.75 /;
Scalar T_lag10_input  / 15.5 /;
Scalar T_win5_input   / 15.9 /;
Scalar T_win10_input  / 15.75 /;
Scalar EWMA_30_input  / 15.97 /;
Scalar EWMA_50_input  / 15.95 /;
Scalar EWMA_80_input  / 15.8 /;
Scalar EWMA_90_input  / 15.7 /;
Scalar EWMA_95_input  / 15.6 /;
Scalar EWMA_99_input  / 15.5 /;
Scalar RUNMAX_input   / 16.0 /;
Scalar RUNMAXL1_input / 15.95 /;
Scalar CE25_input     / 20.0 /;
Scalar CE50_input     / 12.0 /;
Scalar CE75_input     / 4.0 /;
Scalar CE90_input     / 1.5 /;
Scalar CDD_input      / 6.0 /;
Scalar CUP_input      / 4.5 /;
Scalar TVOL80_input   / 0.04 /;
Scalar TVOL95_input   / 0.02 /;
Scalar LMAX95_input   / 16.0 /;
Scalar LMAX99_input   / 16.05 /;
Scalar TSP_input      / 12 /;
Scalar DDM90_input    / 1.4 /;
$if not set strict_extrap $set strict_extrap 0
Scalar strict_extrap  "1 = abort when T_input leaves [t_min, t_max], 0 = warn (gams --strict_extrap=1)" / %strict_extrap% /;

Parameter y_hat(iso3, indicator, climate_model);

alias(iso3, i); alias(indicator, j); alias(climate_model, m);

* --- safe scale ---------------------------------------------------------------
* `coef` defaulting to 0 is enough to drop an inactive term from a SUM, but the
* expression below still EVALUATES every family for every record, and `scale`
* sits in a denominator throughout (RBF widths, logistic slopes, Chebyshev
* spans, softplus/bent-cable/boxcar edges, exp rates). An inactive term's
* `scale` also defaults to 0, so every exported record used to hit a
* division by zero -- GAMS raises or yields UNDF, and the whole evaluation is
* lost even though the offending terms carry a zero coefficient.
*
* `scl` is `scale` with a default of 1 for absent terms: those terms then
* evaluate to a finite number which the zero coefficient multiplies away.
* Active terms are untouched (a fitted scale is never 0 -- see
* tyler.surrogate.export.write_coefficients_csv).
Parameter scl(iso3, indicator, climate_model, term) "scale, defaulting to 1";
scl(i, j, m, term) = 1;
scl(i, j, m, term)$(scale(i, j, m, term) <> 0) = scale(i, j, m, term);

* --- guards (v1.2) ---------------------------------------------------------------
* (1) absolute-degC guard: every temperature-like input must lie in 10-25 degC.
abort$(min(T_input, T_bar_input, T_lag1_input, T_lag2_input, T_lag3_input, T_lag5_input,
           T_lag10_input, T_win5_input, T_win10_input, EWMA_30_input, EWMA_50_input,
           EWMA_80_input, EWMA_90_input, EWMA_95_input, EWMA_99_input, RUNMAX_input,
           RUNMAXL1_input, LMAX95_input, LMAX99_input) < 10
       or max(T_input, T_bar_input, T_lag1_input, T_lag2_input, T_lag3_input, T_lag5_input,
           T_lag10_input, T_win5_input, T_win10_input, EWMA_30_input, EWMA_50_input,
           EWMA_80_input, EWMA_90_input, EWMA_95_input, EWMA_99_input, RUNMAX_input,
           RUNMAXL1_input, LMAX95_input, LMAX99_input) > 25)
      "temperature inputs must be ABSOLUTE degC (10-25); anomaly or wrong unit?";
* (2) extrapolation flag: T_input outside the group's training range [t_min, t_max].
Parameter extrap(iso3, indicator, climate_model) "1 if T_input is outside the training range";
extrap(i, j, m)$(t_max(i, j, m) > t_min(i, j, m)) = 1$(T_input < t_min(i, j, m) or T_input > t_max(i, j, m));
Scalar n_extrap "number of groups evaluated outside their training range";
n_extrap = sum((i, j, m), extrap(i, j, m));
abort$(strict_extrap and n_extrap > 0) "T_input outside the training range of a fitted group";
display n_extrap;
* (3) SDD forms (non-causal centred-window state) cannot be evaluated here.
abort$(sum((i, j, m), abs(coef(i, j, m, 'SDDOWN')) + abs(coef(i, j, m, 'T*SDDOWN'))
                     + abs(coef(i, j, m, 'SD_above_d1')) + abs(coef(i, j, m, 'SD_above_d2'))) > 0)
      "coefficients contain SDD forms (gams_exportable = 0): not supported";

y_hat(i, j, m) =
        coef(i, j, m, 'intercept')
* --- polynomial in T ---------------------------------------------------------
      + coef(i, j, m, 'T')           * T_input
      + coef(i, j, m, 'T^2')         * power(T_input, 2)
      + coef(i, j, m, 'T^3')         * power(T_input, 3)
      + coef(i, j, m, 'T^4')         * power(T_input, 4)
      + coef(i, j, m, 'T^5')         * power(T_input, 5)
      + coef(i, j, m, 'Tc')          * (T_input - knot(i, j, m, 'Tc'))
      + coef(i, j, m, 'Tc^2')        * power(T_input - knot(i, j, m, 'Tc^2'), 2)
      + coef(i, j, m, 'Tc^3')        * power(T_input - knot(i, j, m, 'Tc^3'), 3)
      + coef(i, j, m, 'Tc^4')        * power(T_input - knot(i, j, m, 'Tc^4'), 4)
      + coef(i, j, m, 'Tc^5')        * power(T_input - knot(i, j, m, 'Tc^5'), 5)
      + coef(i, j, m, 'cheb_1')      * ((2*(T_input - knot(i, j, m, 'cheb_1'))/scl(i, j, m, 'cheb_1') - 1))
      + coef(i, j, m, 'cheb_2')      * (2*sqr((2*(T_input - knot(i, j, m, 'cheb_2'))/scl(i, j, m, 'cheb_2') - 1)) - 1)
      + coef(i, j, m, 'cheb_3')      * (4*power((2*(T_input - knot(i, j, m, 'cheb_3'))/scl(i, j, m, 'cheb_3') - 1),3) - 3*(2*(T_input - knot(i, j, m, 'cheb_3'))/scl(i, j, m, 'cheb_3') - 1))
      + coef(i, j, m, 'cheb_4')      * (8*power((2*(T_input - knot(i, j, m, 'cheb_4'))/scl(i, j, m, 'cheb_4') - 1),4) - 8*sqr((2*(T_input - knot(i, j, m, 'cheb_4'))/scl(i, j, m, 'cheb_4') - 1)) + 1)
      + coef(i, j, m, 'cheb_5')      * (16*power((2*(T_input - knot(i, j, m, 'cheb_5'))/scl(i, j, m, 'cheb_5') - 1),5) - 20*power((2*(T_input - knot(i, j, m, 'cheb_5'))/scl(i, j, m, 'cheb_5') - 1),3) + 5*(2*(T_input - knot(i, j, m, 'cheb_5'))/scl(i, j, m, 'cheb_5') - 1))
      + coef(i, j, m, 'cheb_6')      * (32*power((2*(T_input - knot(i, j, m, 'cheb_6'))/scl(i, j, m, 'cheb_6') - 1),6) - 48*power((2*(T_input - knot(i, j, m, 'cheb_6'))/scl(i, j, m, 'cheb_6') - 1),4) + 18*sqr((2*(T_input - knot(i, j, m, 'cheb_6'))/scl(i, j, m, 'cheb_6') - 1)) - 1)
      + coef(i, j, m, 'cheb_7')      * (64*power((2*(T_input - knot(i, j, m, 'cheb_7'))/scl(i, j, m, 'cheb_7') - 1),7) - 112*power((2*(T_input - knot(i, j, m, 'cheb_7'))/scl(i, j, m, 'cheb_7') - 1),5) + 56*power((2*(T_input - knot(i, j, m, 'cheb_7'))/scl(i, j, m, 'cheb_7') - 1),3) - 7*(2*(T_input - knot(i, j, m, 'cheb_7'))/scl(i, j, m, 'cheb_7') - 1))
* --- memoryless flexible bases ----------------------------------------------
      + coef(i, j, m, 'logT')        * log(max(T_input, 1e-3))
      + coef(i, j, m, 'T*logT')      * T_input * log(max(T_input, 1e-3))
      + coef(i, j, m, 'exp_pos')     * exp( (T_input - knot(i, j, m, 'exp_pos'))   / scl(i, j, m, 'exp_pos'))
      + coef(i, j, m, 'exp_neg')     * exp(-(T_input - knot(i, j, m, 'exp_neg'))   / scl(i, j, m, 'exp_neg'))
      + coef(i, j, m, 'exp_pos_w')   * exp( (T_input - knot(i, j, m, 'exp_pos_w')) / scl(i, j, m, 'exp_pos_w'))
      + sum(rbf,      coef(i, j, m, rbf)
                      * exp(-sqr(T_input - knot(i, j, m, rbf)) / (2 * sqr(scl(i, j, m, rbf)))))
      + sum(lork,     coef(i, j, m, lork)
                      / (1 + sqr((T_input - knot(i, j, m, lork)) / scl(i, j, m, lork))))
      + sum(aglk,     coef(i, j, m, aglk)
                      * exp(-sqr(max(0, knot(i, j, m, aglk) - T_input) / scl(i, j, m, aglk)) / 2))
      + sum(agrk,     coef(i, j, m, agrk)
                      * exp(-sqr(max(0, T_input - knot(i, j, m, agrk)) / scl(i, j, m, agrk)) / 2))
      + sum(sigk,     coef(i, j, m, sigk)
                      / (1 + exp(-(T_input - knot(i, j, m, sigk)) / scl(i, j, m, sigk))))
      + sum(sigw,     coef(i, j, m, sigw)
                      / (1 + exp(-(T_input - knot(i, j, m, sigw)) / scl(i, j, m, sigw))))
      + sum(spk,      coef(i, j, m, spk) * scl(i, j, m, spk)
                      * log(1 + exp((T_input - knot(i, j, m, spk)) / scl(i, j, m, spk))))
      + sum(ispk,     coef(i, j, m, ispk)
                      * min(1, max(0, (T_input - knot(i, j, m, ispk)) / scl(i, j, m, ispk))))
      + sum(four_sin, coef(i, j, m, four_sin)
                      * sin(pi * (T_input - knot(i, j, m, four_sin)) / scl(i, j, m, four_sin)))
      + sum(four_cos, coef(i, j, m, four_cos)
                      * cos(pi * (T_input - knot(i, j, m, four_cos)) / scl(i, j, m, four_cos)))
      + sum(gompk,    coef(i, j, m, gompk)
                      * exp(-exp(min(-(T_input - knot(i, j, m, gompk)) / scl(i, j, m, gompk), 50))))
      + sum(prbk,     coef(i, j, m, prbk)
                      * errorf((T_input - knot(i, j, m, prbk)) / scl(i, j, m, prbk)))
      + sum(rickk,    coef(i, j, m, rickk)
                      * (1 - sqr((T_input - knot(i, j, m, rickk)) / scl(i, j, m, rickk)))
                      * exp(-sqr((T_input - knot(i, j, m, rickk)) / scl(i, j, m, rickk)) / 2))
      + sum(sqhk,     coef(i, j, m, sqhk)
                      * sqrt(max(0, T_input - knot(i, j, m, sqhk))))
      + sum(mmk,      coef(i, j, m, mmk)
                      * max(0, (T_input - knot(i, j, m, mmk)) / scl(i, j, m, mmk))
                      / (1 + max(0, (T_input - knot(i, j, m, mmk)) / scl(i, j, m, mmk))))
      + sum(htk,      coef(i, j, m, htk)
                      * max(0, (T_input - knot(i, j, m, htk)) / scl(i, j, m, htk))
                      / (1 + sqr(max(0, (T_input - knot(i, j, m, htk)) / scl(i, j, m, htk)))))
      + sum(bcabk,    coef(i, j, m, bcabk)
                      * (sqr(max(0, min(T_input - knot(i, j, m, bcabk) + scl(i, j, m, bcabk),
                                        2 * scl(i, j, m, bcabk)))) / (4 * scl(i, j, m, bcabk))
                         + max(0, T_input - knot(i, j, m, bcabk) - scl(i, j, m, bcabk))))
      + sum(boxk,     coef(i, j, m, boxk)
                      / (1 + exp(-(T_input - knot(i, j, m, boxk))
                                 / ((scl(i, j, m, boxk) - knot(i, j, m, boxk)) / 4)))
                      * (1 - 1 / (1 + exp(-(T_input - scl(i, j, m, boxk))
                                          / ((scl(i, j, m, boxk) - knot(i, j, m, boxk)) / 4)))))
* --- adaptation (T_bar state) -------------------------------------------------
      + coef(i, j, m, 'T_bar')       * T_bar_input
      + coef(i, j, m, 'T_bar^2')     * power(T_bar_input, 2)
      + coef(i, j, m, 'T*T_bar')     * T_input * T_bar_input
      + coef(i, j, m, 'T*T_bar^2')   * T_input * power(T_bar_input, 2)
      + coef(i, j, m, 'T^2*T_bar')   * power(T_input, 2) * T_bar_input
      + coef(i, j, m, 'T^3*T_bar')   * power(T_input, 3) * T_bar_input
      + coef(i, j, m, 'T^4*T_bar')   * power(T_input, 4) * T_bar_input
      + coef(i, j, m, 'dep_pos')     * max(0, T_input - T_bar_input)
      + coef(i, j, m, 'dep_neg')     * max(0, T_bar_input - T_input)
      + coef(i, j, m, 'T*dep_pos')   * T_input * max(0, T_input - T_bar_input)
      + coef(i, j, m, 'T*dep_neg')   * T_input * max(0, T_bar_input - T_input)
* --- hinges in T ---------------------------------------------------------------
      + sum(knot_linear,  coef(i, j, m, knot_linear)
                          * max(0, T_input - knot(i, j, m, knot_linear)))
      + sum(knot_squared, coef(i, j, m, knot_squared)
                          * power(max(0, T_input - knot(i, j, m, knot_squared)), 2))
      + sum(knot_cubed,   coef(i, j, m, knot_cubed)
                          * power(max(0, T_input - knot(i, j, m, knot_cubed)), 3))
      + sum(knot_tbar,    coef(i, j, m, knot_tbar)
                          * max(0, T_input - knot(i, j, m, knot_tbar)) * T_bar_input)
      + coef(i, j, m, 'T_above_k1*dT')
                          * max(0, T_input - knot(i, j, m, 'T_above_k1*dT'))
                          * (T_input - T_lag1_input)
      + coef(i, j, m, 'T_above_k1*dT_pos')
                          * max(0, T_input - knot(i, j, m, 'T_above_k1*dT_pos'))
                          * max(0, T_input - T_lag1_input)
      + coef(i, j, m, 'T_above_k1*dT_neg')
                          * max(0, T_input - knot(i, j, m, 'T_above_k1*dT_neg'))
                          * max(0, T_lag1_input - T_input)
* --- lags (Tier B) ---------------------------------------------------------------
      + coef(i, j, m, 'T_lag1')      * T_lag1_input
      + coef(i, j, m, 'T_lag2')      * T_lag2_input
      + coef(i, j, m, 'T_lag3')      * T_lag3_input
      + coef(i, j, m, 'T_lag5')      * T_lag5_input
      + coef(i, j, m, 'T_lag10')     * T_lag10_input
      + coef(i, j, m, 'dT')          * (T_input - T_lag1_input)
      + coef(i, j, m, 'dT_lag1')     * (T_lag1_input - T_lag2_input)
      + coef(i, j, m, 'd2T')         * (T_input - 2*T_lag1_input + T_lag2_input)
      + coef(i, j, m, 'dT_pos')      * max(0, T_input - T_lag1_input)
      + coef(i, j, m, 'dT_neg')      * max(0, T_lag1_input - T_input)
      + coef(i, j, m, 'dT3_pos')     * max(0, T_input - T_lag3_input)
      + coef(i, j, m, 'dT3_neg')     * max(0, T_lag3_input - T_input)
      + coef(i, j, m, 'dT5_pos')     * max(0, T_input - T_lag5_input)
      + coef(i, j, m, 'dT5_neg')     * max(0, T_lag5_input - T_input)
      + coef(i, j, m, 'dT10_pos')    * max(0, T_input - T_lag10_input)
      + coef(i, j, m, 'dT10_neg')    * max(0, T_lag10_input - T_input)
      + coef(i, j, m, 'T*T_lag1')    * T_input * T_lag1_input
      + coef(i, j, m, 'T_lag1^2')    * power(T_lag1_input, 2)
      + coef(i, j, m, 'T*dT')        * T_input * (T_input - T_lag1_input)
      + coef(i, j, m, 'dT^2')        * sqr(T_input - T_lag1_input)
      + coef(i, j, m, 'sigT*dT')     * (T_input - T_lag1_input)
                                     / (1 + exp(-(T_input - knot(i, j, m, 'sigT*dT'))
                                                / scl(i, j, m, 'sigT*dT')))
      + coef(i, j, m, 'sigT*dT_neg') * max(0, T_lag1_input - T_input)
                                     / (1 + exp(-(T_input - knot(i, j, m, 'sigT*dT_neg'))
                                                / scl(i, j, m, 'sigT*dT_neg')))
      + coef(i, j, m, 'dT*T_bar')    * (T_input - T_lag1_input) * T_bar_input
* --- memory states (Tier C) --------------------------------------------------------
      + coef(i, j, m, 'EWMA_30')     * EWMA_30_input
      + coef(i, j, m, 'dep30_pos')   * max(0, T_input - EWMA_30_input)
      + coef(i, j, m, 'dep30_neg')   * max(0, EWMA_30_input - T_input)
      + coef(i, j, m, 'EWMA_50')     * EWMA_50_input
      + coef(i, j, m, 'dep50_pos')   * max(0, T_input - EWMA_50_input)
      + coef(i, j, m, 'dep50_neg')   * max(0, EWMA_50_input - T_input)
      + coef(i, j, m, 'EWMA_80')     * EWMA_80_input
      + coef(i, j, m, 'dep80_pos')   * max(0, T_input - EWMA_80_input)
      + coef(i, j, m, 'dep80_neg')   * max(0, EWMA_80_input - T_input)
      + coef(i, j, m, 'EWMA_90')     * EWMA_90_input
      + coef(i, j, m, 'dep90_pos')   * max(0, T_input - EWMA_90_input)
      + coef(i, j, m, 'dep90_neg')   * max(0, EWMA_90_input - T_input)
      + coef(i, j, m, 'EWMA_95')     * EWMA_95_input
      + coef(i, j, m, 'dep95_pos')   * max(0, T_input - EWMA_95_input)
      + coef(i, j, m, 'dep95_neg')   * max(0, EWMA_95_input - T_input)
      + coef(i, j, m, 'EWMA_99')     * EWMA_99_input
      + coef(i, j, m, 'dep99_pos')   * max(0, T_input - EWMA_99_input)
      + coef(i, j, m, 'dep99_neg')   * max(0, EWMA_99_input - T_input)
      + coef(i, j, m, 'T*EWMA_80')   * T_input * EWMA_80_input
      + coef(i, j, m, 'T_win5')      * T_win5_input
      + coef(i, j, m, 'win5_pos')    * max(0, T_input - T_win5_input)
      + coef(i, j, m, 'win5_neg')    * max(0, T_win5_input - T_input)
      + coef(i, j, m, 'T_win10')     * T_win10_input
      + coef(i, j, m, 'win10_pos')   * max(0, T_input - T_win10_input)
      + coef(i, j, m, 'win10_neg')   * max(0, T_win10_input - T_input)
      + coef(i, j, m, 'DDOWN')       * (RUNMAX_input - T_input)
      + coef(i, j, m, 'T*DDOWN')     * T_input * (RUNMAX_input - T_input)
      + coef(i, j, m, 'DDOWN^2')     * sqr(RUNMAX_input - T_input)
      + coef(i, j, m, 'dDDOWN')      * ((RUNMAX_input - T_input) - (RUNMAXL1_input - T_lag1_input))
      + coef(i, j, m, 'DDOWN*dT')    * (RUNMAX_input - T_input) * (T_input - T_lag1_input)
      + sum(ddk, coef(i, j, m, ddk)
                 * max(0, RUNMAX_input - T_input - knot(i, j, m, ddk)))
      + coef(i, j, m, 'CE_q25')      * CE25_input
      + coef(i, j, m, 'CE_q50')      * CE50_input
      + coef(i, j, m, 'CE_q75')      * CE75_input
      + coef(i, j, m, 'CE_q90')      * CE90_input
      + coef(i, j, m, 'T*CE_q50')    * T_input * CE50_input
      + coef(i, j, m, 'CDD')         * CDD_input
      + coef(i, j, m, 'T*CDD')       * T_input * CDD_input
      + sum(cddk, coef(i, j, m, cddk)
                  * max(0, CDD_input - knot(i, j, m, cddk)))
      + coef(i, j, m, 'CUP')         * CUP_input
      + coef(i, j, m, 'T*CUP')       * T_input * CUP_input
      + coef(i, j, m, 'TVOL_80')     * TVOL80_input
      + coef(i, j, m, 'TVOL_95')     * TVOL95_input
      + coef(i, j, m, 'sqrtV_80')    * sqrt(TVOL80_input)
      + coef(i, j, m, 'T*TVOL_80')   * T_input * TVOL80_input
      + coef(i, j, m, 'LDD_95')      * (LMAX95_input - T_input)
      + coef(i, j, m, 'LDD_99')      * (LMAX99_input - T_input)
      + coef(i, j, m, 'T*LDD_95')    * T_input * (LMAX95_input - T_input)
      + sum(rmka, coef(i, j, m, rmka)
                  * max(0, RUNMAX_input - knot(i, j, m, rmka)))
      + coef(i, j, m, 'TSP')         * TSP_input
      + coef(i, j, m, 'DDM_90')      * DDM90_input
      + coef(i, j, m, 'dep_pos*DDOWN')
                                     * max(0, T_input - T_bar_input)
                                     * (RUNMAX_input - T_input)
* --- tensor hinges -------------------------------------------------------------------
      + sum(tpk, coef(i, j, m, tpk)
                 * max(0, T_input - knot(i, j, m, tpk))
                 * max(0, T_bar_input - scl(i, j, m, tpk)))
      + sum(tdk, coef(i, j, m, tdk)
                 * max(0, T_input - knot(i, j, m, tdk))
                 * max(0, RUNMAX_input - T_input - scl(i, j, m, tdk)));
