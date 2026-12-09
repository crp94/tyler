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
    f1 "AAA TM MIRO_C6 P1"
    f2 "BBB TM MIRO_C6 P1"
    f3 "AAA WD MIRO_C6 LOG1"
    f4 "BBB WD MIRO_C6 P3"
    f5 "AAA RX MIRO_C6 SP3"
    f6 "BBB RX MIRO_C6 CE1"
/;
Set tm "terms" / 'CE_q50', 'T', 'T^2', 'T^3', 'intercept', 'logT', 'sp_1', 'sp_2', 'sp_3' /;

Parameter coef(f, tm) "coefficients" /
    f1.'intercept' -7.755260781214249
    f1.'T' 1.197964082340543
    f2.'intercept' -3.810132121477821
    f2.'T' 1.2022025936725942
    f3.'intercept' -4983.94833266244
    f3.'T' -197.69979601320344
    f3.'logT' 2989.4494622753787
    f4.'intercept' -979.3450463154619
    f4.'T' 148.9379410751497
    f4.'T^2' -4.467319896707661
    f4.'T^3' -0.01884113112721178
    f5.'intercept' 13.299420089167992
    f5.'T' 0.905634095539479
    f5.'sp_1' 0.8065916216632841
    f5.'sp_2' 0.6421077862272152
    f5.'sp_3' -0.2380049604335012
    f6.'intercept' 6.989286348809994
    f6.'T' 1.4587462941735747
    f6.'CE_q50' 0.031072659121856073
/;
Parameter knot(f, tm) "primary frozen constants" /
    f5.'sp_1' 14.049675
    f5.'sp_2' 14.386800000000001
    f5.'sp_3' 14.856300000000001
    f6.'CE_q50' 14.386800000000001
/;
Parameter scl(f, tm) "secondary frozen constants" /
    f5.'sp_1' 0.4033125000000002
    f5.'sp_2' 0.4033125000000002
    f5.'sp_3' 0.4033125000000002
/;
Parameter tlo(f) "training T minimum" /
    f1 13.2568
    f2 13.2568
    f3 13.2568
    f4 13.2568
    f5 13.2568
    f6 13.2568
/;
Parameter thi(f) "training T maximum" /
    f1 16.8532
    f2 16.8532
    f3 16.8532
    f4 16.8532
    f5 16.8532
    f6 16.8532
/;
Parameter smooth_flag(f) "1 = smooth tier (equations below), 0 = Parameters only" /
    f1 1.0
    f2 1.0
    f3 1.0
    f4 1.0
    f5 1.0
    f6 0.0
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
    y_f1(te) "indicator of fit f1"
    y_f2(te) "indicator of fit f2"
    y_f3(te) "indicator of fit f3"
    y_f4(te) "indicator of fit f4"
    y_f5(te) "indicator of fit f5"
    ;

X.fx(te)$(ord(te) <= nh) = Thist(te);
X.lo(te)$(ord(te) > nh) = 10.0;
X.up(te)$(ord(te) > nh) = 25.0;
X.l(te)$(ord(te) > nh) = 14.0107;

Equations
    eq_y_f1(te)
    eq_y_f2(te)
    eq_y_f3(te)
    eq_y_f4(te)
    eq_y_f5(te)
    ;

eq_y_f1(te)$(ord(te) > nh).. y_f1(te) =e= coef('f1','intercept')
        + coef('f1','T')*X(te);
eq_y_f2(te)$(ord(te) > nh).. y_f2(te) =e= coef('f2','intercept')
        + coef('f2','T')*X(te);
eq_y_f3(te)$(ord(te) > nh).. y_f3(te) =e= coef('f3','intercept')
        + coef('f3','T')*X(te)
        + coef('f3','logT')*log(X(te));
eq_y_f4(te)$(ord(te) > nh).. y_f4(te) =e= coef('f4','intercept')
        + coef('f4','T')*X(te)
        + coef('f4','T^2')*power(X(te),2)
        + coef('f4','T^3')*power(X(te),3);
eq_y_f5(te)$(ord(te) > nh).. y_f5(te) =e= coef('f5','intercept')
        + coef('f5','T')*X(te)
        + coef('f5','sp_1')*(scl('f5','sp_1')*log(1+exp(((X(te)-knot('f5','sp_1'))/scl('f5','sp_1')))))
        + coef('f5','sp_2')*(scl('f5','sp_2')*log(1+exp(((X(te)-knot('f5','sp_2'))/scl('f5','sp_2')))))
        + coef('f5','sp_3')*(scl('f5','sp_3')*log(1+exp(((X(te)-knot('f5','sp_3'))/scl('f5','sp_3')))));

Model surrogate_embed "surrogate state and output equations" /
    eq_y_f1,
    eq_y_f2,
    eq_y_f3,
    eq_y_f4,
    eq_y_f5
/;

* f6 (BBB RX CE1): non-smooth tier (kinked terms ['CE_q50']) -- Parameters only, no equations; evaluate with surrogate_eval.gms.
