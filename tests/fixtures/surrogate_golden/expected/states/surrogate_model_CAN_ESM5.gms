$onText
TYLER surrogate -- GAMS equation-mode model (generated; do not edit).
climate model CAN_ESM5; first model period 2030; 71 periods;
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
    f1 "AAA TM CAN_ESM5 EWL80"
    f2 "BBB TM CAN_ESM5 EWL80"
    f3 "AAA RX CAN_ESM5 A1"
    f4 "BBB RX CAN_ESM5 CE1"
/;
Set tm "terms" / 'CE_q50', 'EWMA_80', 'T', 'T*T_bar', 'T_bar', 'intercept' /;

Parameter coef(f, tm) "coefficients" /
    f1.'intercept' -7.314390289117641
    f1.'T' 1.9127258419220448
    f1.'EWMA_80' -0.7871265837575963
    f2.'intercept' -3.7098870081292343
    f2.'T' 1.523493022411716
    f2.'EWMA_80' -0.3683814429542973
    f3.'intercept' 11.996799336003132
    f3.'T' 2.5364259719848476
    f3.'T_bar' -2.2376460089534422
    f3.'T*T_bar' 0.04582101789947225
    f4.'intercept' 1.3753015916086753
    f4.'T' 1.8062388713885043
    f4.'CE_q50' 0.01894123341725897
/;
Parameter knot(f, tm) "primary frozen constants" /
    f4.'CE_q50' 15.5592
/;
Parameter scl(f, tm) "secondary frozen constants";
Parameter tlo(f) "training T minimum" /
    f1 13.9983
    f2 13.9983
    f3 13.9983
    f4 13.9983
/;
Parameter thi(f) "training T maximum" /
    f1 19.212
    f2 19.212
    f3 19.212
    f4 19.212
/;
Parameter smooth_flag(f) "1 = smooth tier (equations below), 0 = Parameters only" /
    f1 1.0
    f2 1.0
    f3 1.0
    f4 0.0
/;
Parameter Thist(te) "shipped GMT history, oldest first (e1 = start_year - nh)" /
    e1 14.7025
    e2 14.8196
    e3 14.8461
    e4 14.7701
    e5 14.7343
    e6 14.9438
    e7 14.957
    e8 15.0583
    e9 15.1417
    e10 14.9565
    e11 14.9691
    e12 14.9903
    e13 15.0182
    e14 15.0399
    e15 15.0328
    e16 15.048
    e17 15.0394
    e18 14.993
    e19 14.8182
    e20 14.9433
    e21 15.0937
    e22 15.1858
    e23 15.0963
    e24 15.3073
    e25 15.3941
    e26 15.2493
    e27 15.1909
    e28 15.2696
    e29 15.2075
    e30 15.2275
/;
Parameter yr(te) "calendar year";
yr(te) = start_year - nh + ord(te) - 1;

Variables
    X(te) "GMT, absolute degC"
    s_EWMA_80(te) "state EWMA_80"
    s_T_bar(te) "state T_bar"
    y_f1(te) "indicator of fit f1"
    y_f2(te) "indicator of fit f2"
    y_f3(te) "indicator of fit f3"
    ;

X.fx(te)$(ord(te) <= nh) = Thist(te);
X.lo(te)$(ord(te) > nh) = 10.0;
X.up(te)$(ord(te) > nh) = 25.0;
X.l(te)$(ord(te) > nh) = 15.2275;
s_EWMA_80.fx(te)$(ord(te) = nh) = 15.20378771511716;

Equations
    eq_s_EWMA_80(te)
    eq_s_T_bar(te)
    eq_y_f1(te)
    eq_y_f2(te)
    eq_y_f3(te)
    ;

eq_s_EWMA_80(te)$(ord(te) > 30).. s_EWMA_80(te) =e= 0.8*s_EWMA_80(te-1) + (1-0.8)*X(te);
eq_s_T_bar(te)$(ord(te) > nh).. s_T_bar(te) =e= sum(te2$(ord(te2) > ord(te)-30 and ord(te2) <= ord(te)), X(te2)) / min(ord(te), 30);
eq_y_f1(te)$(ord(te) > nh).. y_f1(te) =e= coef('f1','intercept')
        + coef('f1','T')*X(te)
        + coef('f1','EWMA_80')*s_EWMA_80(te);
eq_y_f2(te)$(ord(te) > nh).. y_f2(te) =e= coef('f2','intercept')
        + coef('f2','T')*X(te)
        + coef('f2','EWMA_80')*s_EWMA_80(te);
eq_y_f3(te)$(ord(te) > nh).. y_f3(te) =e= coef('f3','intercept')
        + coef('f3','T')*X(te)
        + coef('f3','T_bar')*s_T_bar(te)
        + coef('f3','T*T_bar')*X(te)*s_T_bar(te);

Model surrogate_embed "surrogate state and output equations" /
    eq_s_EWMA_80,
    eq_s_T_bar,
    eq_y_f1,
    eq_y_f2,
    eq_y_f3
/;

* f4 (BBB RX CE1): non-smooth tier (kinked terms ['CE_q50']) -- Parameters only, no equations; evaluate with surrogate_eval.gms.
