$onText
Post-solve guards for the equation-mode surrogate (include after solve).
$offText
$if not set strict_extrap $set strict_extrap 0
Scalar strict_extrap "1 = abort on extrapolation, 0 = warn" / %strict_extrap% /;
Parameter extrap(f, te) "1 if X is outside the training range of fit f";
abort$(smin(te$(ord(te) > nh), X.l(te)) < 10 or smax(te$(ord(te) > nh), X.l(te)) > 25) "GMT outside absolute degC range 10-25: anomaly input or wrong unit?";
extrap(f, te)$(ord(te) > nh and thi(f) > tlo(f)) = 1$(X.l(te) < tlo(f) or X.l(te) > thi(f));
Scalar n_extrap "number of (fit, period) pairs outside [t_min, t_max]";
n_extrap = sum((f, te), extrap(f, te));
abort$(strict_extrap and n_extrap > 0) "GMT outside the training range of a fit";
display n_extrap, extrap;
