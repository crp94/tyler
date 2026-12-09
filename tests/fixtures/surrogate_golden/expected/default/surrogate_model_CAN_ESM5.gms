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
    f1 "AAA TM CAN_ESM5 P1"
    f2 "BBB TM CAN_ESM5 P1"
    f3 "AAA WD CAN_ESM5 P2"
    f4 "BBB WD CAN_ESM5 P5"
    f5 "AAA RX CAN_ESM5 CDD1"
    f6 "BBB RX CAN_ESM5 P1"
/;
Set tm "terms" / 'CDD', 'T', 'T^2', 'T^3', 'T^4', 'T^5', 'intercept' /;

Parameter coef(f, tm) "coefficients" /
    f1.'intercept' -8.049540807094216
    f1.'T' 1.1764823109551852
    f2.'intercept' -3.769881696714279
    f2.'T' 1.1588139628589906
    f3.'intercept' -1337.9139635808913
    f3.'T' 189.32301044583443
    f3.'T^2' -6.037414528856222
    f4.'intercept' -486.63488265339015
    f4.'T' 58.08753329280674
    f4.'T^2' 0.11743610239289311
    f4.'T^3' -0.03293394210503341
    f4.'T^4' -0.0017985033143361369
    f4.'T^5' -3.291421952813668e-05
    f5.'intercept' -4.543205901139107
    f5.'T' 2.1714225376338705
    f5.'CDD' -0.04699386065379624
    f6.'intercept' -2.11470842677204
    f6.'T' 2.036933563045906
/;
Parameter knot(f, tm) "primary frozen constants";
Parameter scl(f, tm) "secondary frozen constants";
Parameter tlo(f) "training T minimum" /
    f1 13.9983
    f2 13.9983
    f3 13.9983
    f4 13.9983
    f5 13.9983
    f6 13.9983
/;
Parameter thi(f) "training T maximum" /
    f1 19.212
    f2 19.212
    f3 19.212
    f4 19.212
    f5 19.212
    f6 19.212
/;
Parameter smooth_flag(f) "1 = smooth tier (equations below), 0 = Parameters only" /
    f1 1.0
    f2 1.0
    f3 1.0
    f4 1.0
    f5 0.0
    f6 1.0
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
    y_f1(te) "indicator of fit f1"
    y_f2(te) "indicator of fit f2"
    y_f3(te) "indicator of fit f3"
    y_f4(te) "indicator of fit f4"
    y_f6(te) "indicator of fit f6"
    ;

X.fx(te)$(ord(te) <= nh) = Thist(te);
X.lo(te)$(ord(te) > nh) = 10.0;
X.up(te)$(ord(te) > nh) = 25.0;
X.l(te)$(ord(te) > nh) = 15.2275;

Equations
    eq_y_f1(te)
    eq_y_f2(te)
    eq_y_f3(te)
    eq_y_f4(te)
    eq_y_f6(te)
    ;

eq_y_f1(te)$(ord(te) > nh).. y_f1(te) =e= coef('f1','intercept')
        + coef('f1','T')*X(te);
eq_y_f2(te)$(ord(te) > nh).. y_f2(te) =e= coef('f2','intercept')
        + coef('f2','T')*X(te);
eq_y_f3(te)$(ord(te) > nh).. y_f3(te) =e= coef('f3','intercept')
        + coef('f3','T')*X(te)
        + coef('f3','T^2')*power(X(te),2);
eq_y_f4(te)$(ord(te) > nh).. y_f4(te) =e= coef('f4','intercept')
        + coef('f4','T')*X(te)
        + coef('f4','T^2')*power(X(te),2)
        + coef('f4','T^3')*power(X(te),3)
        + coef('f4','T^4')*power(X(te),4)
        + coef('f4','T^5')*power(X(te),5);
eq_y_f6(te)$(ord(te) > nh).. y_f6(te) =e= coef('f6','intercept')
        + coef('f6','T')*X(te);

Model surrogate_embed "surrogate state and output equations" /
    eq_y_f1,
    eq_y_f2,
    eq_y_f3,
    eq_y_f4,
    eq_y_f6
/;

* f5 (AAA RX CDD1): non-smooth tier (kinked terms ['CDD']) -- Parameters only, no equations; evaluate with surrogate_eval.gms.
