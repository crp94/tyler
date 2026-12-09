$onText
TYLER surrogate -- GAMS equation-mode model (generated; do not edit).
climate model MIRO_C6; first model period 2030; 71 periods;
30 shipped GMT history periods (path ssp=ssp245); absolute degC.

Variables X(te) = GMT, s_<state>(te) = recursive state, y_<fit>(te) = indicator.
Fix X over the model periods to evaluate (solve ... using cns), or leave it
free/bounded inside an optimisation. Include <stem>_checks.inc AFTER the solve.
$offText

Scalar nh "shipped history periods" / 30 /;
Scalar start_year "first model period" / 2030 /;

Set te "history then model periods" / e1*e101 /;
Alias (te, te2);
Set f "fits" /
    f1 "AAA TM MIRO_C6 EWL80"
    f2 "BBB TM MIRO_C6 EWL80"
    f3 "AAA RX MIRO_C6 DEP1"
    f4 "BBB RX MIRO_C6 CE1"
/;
Set tm "terms" / 'CE_q50', 'EWMA_80', 'T', 'dep_neg', 'dep_pos', 'intercept' /;

Parameter coef(f, tm) "coefficients" /
    f1.'intercept' -7.528628335927124
    f1.'T' 1.70368730146572
    f1.'EWMA_80' -0.5226013506980149
    f2.'intercept' -3.414455633190814
    f2.'T' 1.6354415279024261
    f2.'EWMA_80' -0.4619348491405639
    f3.'intercept' 4.251921388231882
    f3.'T' 1.5500416973488027
    f3.'dep_pos' 1.4792359900029224
    f3.'dep_neg' 11.678288490857108
    f4.'intercept' 7.843667751913273
    f4.'T' 1.391666411789138
    f4.'CE_q50' 0.03487767904762297
/;
Parameter knot(f, tm) "primary frozen constants" /
    f4.'CE_q50' 14.338
/;
Parameter scl(f, tm) "secondary frozen constants";
Parameter tlo(f) "training T minimum" /
    f1 13.2568
    f2 13.2568
    f3 13.2568
    f4 13.2568
/;
Parameter thi(f) "training T maximum" /
    f1 16.8532
    f2 16.8532
    f3 16.8532
    f4 16.8532
/;
Parameter smooth_flag(f) "1 = smooth tier (equations below), 0 = Parameters only" /
    f1 1.0
    f2 1.0
    f3 0.0
    f4 0.0
/;
Parameter Thist(te) "shipped GMT history, oldest first (e1 = start_year - nh)" /
    e1 13.8739
    e2 13.9278
    e3 13.8822
    e4 13.9765
    e5 13.7987
    e6 13.9205
    e7 13.9645
    e8 13.9502
    e9 13.9927
    e10 13.9929
    e11 14.1017
    e12 14.0189
    e13 14.0174
    e14 13.9151
    e15 13.8913
    e16 14.0612
    e17 13.9847
    e18 13.873
    e19 13.9985
    e20 14.092
    e21 14.1041
    e22 13.837
    e23 13.8001
    e24 13.9796
    e25 14.1535
    e26 13.9764
    e27 14.1147
    e28 14.2024
    e29 14.1524
    e30 14.0107
/;
Parameter yr(te) "calendar year";
yr(te) = start_year - nh + ord(te) - 1;

Variables
    X(te) "GMT, absolute degC"
    s_EWMA_80(te) "state EWMA_80"
    y_f1(te) "indicator of fit f1"
    y_f2(te) "indicator of fit f2"
    ;

X.fx(te)$(ord(te) <= nh) = Thist(te);
X.lo(te)$(ord(te) > nh) = 10.0;
X.up(te)$(ord(te) > nh) = 25.0;
X.l(te)$(ord(te) > nh) = 14.0107;
s_EWMA_80.fx(te)$(ord(te) = nh) = 14.05924486279602;

Equations
    eq_s_EWMA_80(te)
    eq_y_f1(te)
    eq_y_f2(te)
    ;

eq_s_EWMA_80(te)$(ord(te) > 30).. s_EWMA_80(te) =e= 0.8*s_EWMA_80(te-1) + (1-0.8)*X(te);
eq_y_f1(te)$(ord(te) > nh).. y_f1(te) =e= coef('f1','intercept')
        + coef('f1','T')*X(te)
        + coef('f1','EWMA_80')*s_EWMA_80(te);
eq_y_f2(te)$(ord(te) > nh).. y_f2(te) =e= coef('f2','intercept')
        + coef('f2','T')*X(te)
        + coef('f2','EWMA_80')*s_EWMA_80(te);

Model surrogate_embed "surrogate state and output equations" /
    eq_s_EWMA_80,
    eq_y_f1,
    eq_y_f2
/;

* f3 (AAA RX DEP1): non-smooth tier (kinked terms ['dep_neg', 'dep_pos']) -- Parameters only, no equations; evaluate with surrogate_eval.gms.
* f4 (BBB RX CE1): non-smooth tier (kinked terms ['CE_q50']) -- Parameters only, no equations; evaluate with surrogate_eval.gms.
