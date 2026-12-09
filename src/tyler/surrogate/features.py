"""Feature library for GMT -> indicator surrogates.

Single source of truth for the term vocabulary shared between fitting,
serialisation, and GAMS-side evaluation. Adding a new term means:
  1. add it to one of the term groups + ``ALL_TERMS``,
  2. extend ``_basis_column`` accordingly,
  3. add its input requirements to ``_TERM_INPUTS`` (if any),
  4. add a form to ``FORMS`` that uses it,
  5. extend ``fit._partial_derivative_wrt_t`` (guarded by the derivative
     crosscheck test in ``tests/test_surrogate.py``),
  6. extend the GAMS template in :mod:`tyler.surrogate.export`.

The library defines **259 candidate functional forms** across 121 families
(254 basis terms; 84 forms are ``smooth_tier``). These numbers are computed
by :func:`library_summary` and pinned by a test -- quote that function, not
this docstring. (The paper's "128 forms / 49 families" describes the
wave-2 library and is stale.)
Every form is *linear in its coefficients*: y = intercept + sum_i beta_i *
basis_i(T, history). All nonlinear constants (knots, centers, scales,
frequencies, thresholds) are FROZEN from training-T statistics (quantiles /
mean / std) before the ridge fit and stored per-term in the coefficient
table (``knot`` and ``scale`` columns), so GAMS evaluates any form as a
single linear combination of precomputed basis terms.

Historical note: the original library held 28 forms across 10 families
(P, A, B, K, PK, S, AK, L, D, LP); legacy docs claimed 25 (stale). The
first extension wave (2026-07) took it to 79 with path-aware and
flexible-basis families; the second wave to 128 (deeper knot ladders of
the proven families, Lorentzian / asymmetric-Gaussian / multi-scale
logistic / Chebyshev / monotone-ramp memoryless bases, and a deeper
drawdown / cumulative-exceedance / EWMA / window-mean state vocabulary).
The third wave (2026-07) doubled it to 256 with genuinely new basis
shapes and recursion states rather than more level-in-T curvature:
Gompertz / probit / Ricker / smooth-boxcar / sqrt-hinge /
Michaelis-Menten / heavy-tail-saturation / bent-cable memoryless bases,
rate-centric lag forms (squared gradient, sigmoid- and hinge-gated
direction-split rates, rate x adaptation), and new path states
(cumulative drawdown, discounted drawdown memory, cumulative up-moves,
EWMA volatility of the gradient, leaky running max, time-since-peak,
runmax ratchet hinges). v1.2 (2026-10) added three smoothed-drawdown
forms (SMSF1, SMSF2, SDX1; 256 -> 259) without changing the semantics of
any existing form ID.

v1.3 adds an OPT-IN extension (``library="extended"``; ``FORMS`` and the
default pool are unchanged): 28 forms / 19 families, all smooth tier
(:data:`EXT_FORMS`, :data:`LINK_FORMS`, ``library_summary("extended_only")``)
-- softplus departures / rates, the soft running max ``SMAX`` and smooth
drawdown ``SDN``, EWMA-smoothed gradients ``RATE_80/90`` with level
interactions, anomaly terms ``Ta``, and logistic / cloglog / log link forms
fitted by bounded NLS. New state columns ``SMAX``, ``RATE_80``, ``RATE_90``
are smooth causal recursions with GAMS state equations.

Input columns
-------------
All basis columns are functions of an ``inputs`` dict with these keys:

``T``             current-year GMT (always required)
``T_bar``         30-yr trailing mean of GMT (A/B/AK/KA/DEP/TP, RD forms)
``T_lag1..3``     lagged GMT (L/D/LP/DS/X/XD/ACC/DH3 families)
``T_lag5``        GMT five years back (LAGP, DH5)
``T_lag10``       GMT ten years back (LAGP, DH10)
``T_win5``        mean GMT over years t-5..t-1 (LW5)
``T_win10``       mean GMT over years t-10..t-1 (LW10)
``EWMA_30..99``   exponentially weighted means, lambda in
                  {0.30, 0.50, 0.80, 0.90, 0.95, 0.99} (EW* families)
``T_runmax``      running maximum of T along the trajectory (MSF/DD/TD)
``T_runmax_lag1`` running maximum at the previous year (MSD1 drawdown rate)
``CE_q25..q90``   cumulative exceedance sum(max(0, T_s - theta_q)) at
                  training-T quantile thresholds (CE families)
``CDD``           cumulative drawdown sum(T_runmax - T) ("recovery debt",
                  CDD/CDH families)
``CUP``           cumulative positive year-over-year increments
                  sum(max(0, dT)) (CUP family)
``TVOL_80/95``    EWMA volatility of the gradient,
                  V_t = lam V_{t-1} + (1-lam)(dT_t)^2, lam in {.80,.95}
``LMAX_95/99``    leaky running max M_t = max(T_t, mu M_{t-1}+(1-mu) T_t),
                  mu in {.95,.99} (LM* families)
``TSP``           years since the last running-max peak (TSP family)
``DDM_90``        discounted drawdown memory D_t = .9 D_{t-1} + drawdown_t
``SDD``           21-yr-smoothed drawdown (tyler.io.gts.smoothed_drawdown;
                  non-causal centred window) (SMSF/SDX families)

The state columns (EWMA_*, T_runmax, CDD, CUP, TVOL_*, LMAX_*, TSP,
DDM_90, SDD) are parameter-free recursions; the CE_* columns embed a
*training-frozen* threshold theta (stored as the term's knot) and are built
per fit group by :mod:`tyler.surrogate.fit`. **All of them** (CE included)
follow one convention, implemented once in
:func:`build_path_state_features`: the recursion runs over the model's
historical GMT from 1850 spliced onto the scenario (v1.2; previously CE
started at the first fitting row -- 1950 for hist, 2015 for SSPs -- and
the surrogate emulation method started everything at its input's
first year). In GAMS each state variable is one recursive
assignment (see the export module docstring).

Form metadata
-------------
``FORM_META[form]`` tags every form with:

``family``        short family code (form name with trailing digits stripped)
``family_class``  one of ``memoryless_poly`` (pure polynomial in current T),
                  ``memoryless_flex`` (current-T only, non-polynomial basis),
                  ``lag`` (uses lagged T, no cross terms), ``memory_state``
                  (uses running-state inputs, no cross terms), and
                  ``interaction`` (contains a cross-product of T or a hinge
                  of T with a state/lag variable).
``smooth_tier``   True iff every term is C^1 in T and states with no
                  max/min/hinge/conditional (see ``SMOOTH_TERMS``).
``gams_tier``     ``A`` = pure closed form in T_t (single SUM, the original
                  convention); ``B`` = additionally needs lagged temperatures
                  T(t-k) (GAMS: ord(t) guards); ``C`` = needs at least one
                  recursive state equation in GAMS (running mean / EWMA /
                  running max / cumulative exceedance) — still one line each.

Numerical hygiene
-----------------
Exponential / logistic / softplus / Gaussian arguments are always of the
form (T - center)/scale with center and scale from training-T statistics,
so nothing overflows on the training range and extrapolation a few scales
beyond it stays finite. ``logT`` guards positivity with a floor of 1e-3.
Softplus uses ``log1p(exp(.))`` via ``np.logaddexp`` and the logistic uses
the sign-split stable form.
"""

from __future__ import annotations

import re
from typing import Callable, Iterable, NamedTuple

import numpy as np
from scipy.special import ndtr as _normal_cdf  # GAMS: errorf(x)

from ..io.gts import DRAWDOWN_SMOOTH_WINDOW, GTS_FIRST_YEAR, smoothed_drawdown

# ---------------------------------------------------------------------------
# Term vocabulary
# ---------------------------------------------------------------------------

#: Floor applied inside log terms so synthetic anomaly-like T (near 0) stays
#: finite. Real GTS temperatures are ~13-20 degC, far from the floor.
LOG_FLOOR = 1e-3

POLY_DEGREE: dict[str, int] = {
    "T": 1,
    "T^2": 2,
    "T^3": 3,
    "T^4": 4,
    "T^5": 5,
}

#: Centered powers (T - c)^d with c = training-mean T (stored as the knot).
CENTERED_DEGREE: dict[str, int] = {
    "Tc": 1,
    "Tc^2": 2,
    "Tc^3": 3,
    "Tc^4": 4,
    "Tc^5": 5,
}

LOG_TERMS: tuple[str, ...] = ("logT", "T*logT")

#: Chebyshev polynomials T_k(x) of x = 2 (T - a)/b - 1 with a = training
#: min-T (knot) and b = training range (scale). Evaluated by the recurrence
#: (a plain polynomial, valid for |x| > 1 too) — better conditioned than
#: raw high-degree powers.
CHEB_DEGREE: dict[str, int] = {f"cheb_{k}": k for k in range(1, 8)}

#: exp(+/-(T - c)/s); c = training mean (knot), s = training std (scale);
#: ``exp_pos_w`` uses the doubled scale 2s for a slower-growing branch.
EXP_TERMS: tuple[str, ...] = ("exp_pos", "exp_neg", "exp_pos_w")

#: Gaussian bumps exp(-(T - c_j)^2 / (2 s^2)); centers at training-T
#: quantiles (knot), s = center spacing (scale).
RBF_TERMS: tuple[str, ...] = tuple(f"rbf_{j}" for j in range(1, 10))

#: Lorentzian (Cauchy) bumps 1 / (1 + ((T - c_j)/s)^2): heavier-tailed
#: RBF alternates; same quantile centers / spacing scale.
LOR_TERMS: tuple[str, ...] = tuple(f"lor_{j}" for j in range(1, 8))

#: Asymmetric half-Gaussians: ``agl_j`` = exp(-max(0, c_j - T)^2/(2 s^2))
#: (Gaussian rise below the center, flat 1 above); ``agr_j`` is the mirror
#: (flat 1 below, Gaussian decay above). C1-continuous at the center.
AGL_TERMS: tuple[str, ...] = tuple(f"agl_{j}" for j in range(1, 4))
AGR_TERMS: tuple[str, ...] = tuple(f"agr_{j}" for j in range(1, 4))

#: Logistic steps 1 / (1 + exp(-(T - c_j)/s)); quantile centers, s = spacing.
SIG_TERMS: tuple[str, ...] = tuple(f"sig_{j}" for j in range(1, 8))

#: Multi-scale logistic ladder: quantile centers with geometrically
#: narrowing widths s_j = std / 2^(j-1) (wide -> sharp transitions).
SIGW_TERMS: tuple[str, ...] = tuple(f"sigw_{j}" for j in range(1, 6))

#: Softplus smooth hinges s * log(1 + exp((T - c_j)/s)) ~ max(0, T - c_j).
SP_TERMS: tuple[str, ...] = tuple(f"sp_{j}" for j in range(1, 8))

#: I-spline-style monotone ramp saturations
#: isp_j = min(1, max(0, (T - c_j)/w)): 0 below the center c_j (knot),
#: linear ramp of width w (scale), saturating at 1 — a monotone-
#: nondecreasing basis, natural for the gated TM/HW/WD indicators.
ISP_TERMS: tuple[str, ...] = tuple(f"isp_{j}" for j in range(1, 7))

#: Fourier features sin/cos(pi (T - a) / s_j) with a = training min-T (knot)
#: and s_j = training range / j (scale) — i.e. sin/cos(j pi (T-a)/range).
FOURIER_TERMS: tuple[str, ...] = (
    "four_sin1", "four_cos1", "four_sin2", "four_cos2", "four_sin3", "four_cos3",
)

#: Gompertz saturations exp(-exp(-(T - c_j)/s)): asymmetric sigmoids with a
#: slow left approach and fast right saturation; quantile centers (knot),
#: s = center spacing (scale).
GOMP_TERMS: tuple[str, ...] = tuple(f"gomp_{j}" for j in range(1, 6))

#: Probit (standard-normal CDF) steps Phi((T - c_j)/s): shorter-tailed
#: siblings of the logistic sig_j ladder; GAMS evaluates them via
#: ``errorf``. Quantile centers (knot), s = spacing (scale).
PROBIT_TERMS: tuple[str, ...] = tuple(f"prb_{j}" for j in range(1, 6))

#: Ricker wavelets (1 - z^2) exp(-z^2/2), z = (T - c_j)/s: localized bumps
#: with a sign change (positive core, negative side lobes) — an RBF
#: alternate that can carve local structure without a global trend.
RICKER_TERMS: tuple[str, ...] = tuple(f"rick_{j}" for j in range(1, 6))

#: Square-root hinges sqrt(max(0, T - k_j)): concave threshold responses
#: (steep onset, decelerating growth); quantile knots, no scale.
SQRTH_TERMS: tuple[str, ...] = tuple(f"sqh_{j}" for j in range(1, 6))

#: Michaelis-Menten saturations x/(1 + x), x = max(0, (T - c_j)/s):
#: hyperbolic saturation of the scaled positive part.
MM_TERMS: tuple[str, ...] = tuple(f"mm_{j}" for j in range(1, 6))

#: Heavy-tailed saturating bumps x/(1 + x^2), x = max(0, (T - c_j)/s):
#: rise to a peak at x = 1 then decay ~1/x — a one-sided bump with a
#: heavy tail.
HT_TERMS: tuple[str, ...] = tuple(f"ht_{j}" for j in range(1, 6))

#: Bent-cable smoothed hinges: 0 below c - w, quadratic transition
#: (T - c + w)^2 / (4w) on [c - w, c + w], linear T - c above; C1 at both
#: joins. knot = c (quantile center), scale = w = spacing/2.
BCAB_TERMS: tuple[str, ...] = tuple(f"bcab_{j}" for j in range(1, 6))

#: Smooth boxcars sig((T - a)/s) * (1 - sig((T - b)/s)) evaluated as ONE
#: precomputed column per term. Two-slot packing: knot = a (left edge),
#: scale = b (right edge), and the transition width is the FIXED convention
#: s = (b - a)/4 — so the two stored constants fully determine the basis.
#: Edges a_j < b_j partition the training range at quantiles.
BOX_TERMS: tuple[str, ...] = tuple(f"box_{j}" for j in range(1, 5))

ADAPTATION_TERMS: tuple[str, ...] = (
    "T_bar",
    "T_bar^2",
    "T*T_bar",
    "T*T_bar^2",
    "T^2*T_bar",
    "T^3*T_bar",
    "T^4*T_bar",
)

#: Departure-from-trailing-mean hinges: on an overshoot's up-leg T > T_bar
#: (dep_pos active), on the down-leg T < T_bar (dep_neg active) — an
#: explicit up/down-leg switch.
DEPARTURE_TERMS: tuple[str, ...] = ("dep_pos", "dep_neg", "T*dep_pos", "T*dep_neg")

LINEAR_KNOT_TERMS: tuple[str, ...] = tuple(f"T_above_k{i}" for i in range(1, 13))
SQUARED_KNOT_TERMS: tuple[str, ...] = tuple(f"T_above_k{i}^2" for i in range(1, 9))
#: Cubed hinges max(0, T - k)^3 — the storage basis for the restricted
#: (natural) cubic splines; see ``rcs_fit_design``.
CUBED_KNOT_TERMS: tuple[str, ...] = tuple(f"T_above_k{i}^3" for i in range(1, 11))
#: Hinge x adaptation interactions max(0, T - k) * T_bar (KA family).
TBAR_KNOT_TERMS: tuple[str, ...] = tuple(f"T_above_k{i}*T_bar" for i in range(1, 4))
#: Hinge x year-over-year gradient max(0, T - k) * (T - T_lag1) (XD2) and
#: its direction-split variants (KDP1 warming / KDN1 post-peak cooling
#: rate at high level).
DT_KNOT_TERMS: tuple[str, ...] = (
    "T_above_k1*dT", "T_above_k1*dT_pos", "T_above_k1*dT_neg",
)

#: Every term whose knot lives on the T axis at training-T quantiles.
KNOT_TERMS: tuple[str, ...] = (
    LINEAR_KNOT_TERMS + SQUARED_KNOT_TERMS + CUBED_KNOT_TERMS
    + TBAR_KNOT_TERMS + DT_KNOT_TERMS
)

LAG_TERMS: tuple[str, ...] = (
    "T_lag1",
    "T_lag2",
    "T_lag3",
    "T_lag5",
    "T_lag10",
    "dT",        # T - T_lag1
    "dT_lag1",   # T_lag1 - T_lag2
    "d2T",       # T - 2 T_lag1 + T_lag2 (acceleration)
    "dT_pos",    # max(0, T - T_lag1)  — warming years
    "dT_neg",    # max(0, T_lag1 - T)  — cooling years
    "dT3_pos",   # max(0, T - T_lag3)
    "dT3_neg",
    "dT5_pos",   # max(0, T - T_lag5)
    "dT5_neg",
    "dT10_pos",  # max(0, T - T_lag10)
    "dT10_neg",
    "T*T_lag1",
    "T_lag1^2",
    "T*dT",      # T * (T - T_lag1)
    "dT^2",      # (T - T_lag1)^2 — squared year-over-year gradient
)

#: Sigmoid-gated rates g(T) * dT with g = logistic((T - c)/s), c = training
#: median (knot), s = training std (scale) — "rate matters only when hot" —
#: plus the rate x adaptation product dT * T_bar (no frozen constants).
GATED_RATE_TERMS: tuple[str, ...] = ("sigT*dT", "sigT*dT_neg", "dT*T_bar")

#: EWMA state levels (lambda encoded in the name; see ``EWMA_LAMBDAS``).
EWMA_LEVEL_TERMS: tuple[str, ...] = (
    "EWMA_30", "EWMA_50", "EWMA_80", "EWMA_90", "EWMA_95", "EWMA_99",
)
#: Departures from the EWMA state, hinge-split like the DEP family.
EWMA_DEP_TERMS: tuple[str, ...] = (
    "dep30_pos", "dep30_neg",
    "dep50_pos", "dep50_neg",
    "dep80_pos", "dep80_neg",
    "dep90_pos", "dep90_neg",
    "dep95_pos", "dep95_neg",
    "dep99_pos", "dep99_neg",
)
#: EWMA x level interaction (EWX1).
EWMA_X_TERMS: tuple[str, ...] = ("T*EWMA_80",)

#: Trailing window-mean states (mean over t-w..t-1, excluding the current
#: year) and their departure hinges — a boxcar sibling of the EWMA family.
WINDOW_LEVEL_TERMS: tuple[str, ...] = ("T_win5", "T_win10")
WINDOW_DEP_TERMS: tuple[str, ...] = (
    "win5_pos", "win5_neg", "win10_pos", "win10_neg",
)

#: Drawdown D_t = runmax(T) - T_t: ~0 on the way up, > 0 after the peak —
#: the most explicit up-leg/down-leg switch in the library. ``dDDOWN`` is
#: the drawdown rate D_t - D_{t-1}; ``DDOWN^2`` the squared depth;
#: ``DDOWN*dT`` couples depth with the year-over-year gradient.
DRAWDOWN_TERMS: tuple[str, ...] = ("DDOWN", "T*DDOWN", "dDDOWN", "DDOWN^2", "DDOWN*dT")
#: Hinges max(0, D_t - delta_j); delta_j frozen at training drawdown
#: quantiles (stored as the term's knot).
DRAWDOWN_KNOT_TERMS: tuple[str, ...] = (
    "D_above_d1", "D_above_d2", "D_above_d3", "D_above_d4",
)

#: Cumulative exceedance (degree-years) sum_{s<=t} max(0, T_s - theta);
#: theta frozen at training-T quantiles (knot). The term IS the input
#: column of the same name; theta is stored so GAMS can run the recursion.
CE_TERMS: tuple[str, ...] = ("CE_q25", "CE_q50", "CE_q75", "CE_q90")
#: Training-T quantile defining each CE threshold.
CE_QUANTILES: dict[str, float] = {
    "CE_q25": 0.25, "CE_q50": 0.50, "CE_q75": 0.75, "CE_q90": 0.90,
}
#: CE x level interaction (CEX1 / CE2X).
CE_X_TERMS: tuple[str, ...] = ("T*CE_q50",)

#: Tensor hinges max(0, T - k_i) * max(0, T_bar - m_j) on a 2x2 grid;
#: k_i = training-T terciles (knot), m_j = training-T_bar terciles (scale).
TP_TERMS: tuple[str, ...] = ("TP_11", "TP_12", "TP_21", "TP_22")

#: Tensor hinges max(0, T - k_i) * max(0, DDOWN - d_j) on a 2x2 grid;
#: k_i = training-T terciles (knot), d_j = training drawdown quantiles
#: (scale) — "hot AND post-peak" switches.
TD_TERMS: tuple[str, ...] = ("TD_11", "TD_12", "TD_21", "TD_22")

#: Cumulative drawdown ("recovery debt") CDD_t = sum_{s<=t} (runmax - T)_s:
#: 0 on a monotone up-leg, integrates the post-peak deficit afterwards.
CDD_TERMS: tuple[str, ...] = ("CDD", "T*CDD")
#: Hinges max(0, CDD - c_j); c_j frozen at quantiles of the positive
#: training CDD values (stored as the term's knot).
CDD_KNOT_TERMS: tuple[str, ...] = ("CDD_above_c1", "CDD_above_c2")

#: Cumulative up-moves CUP_t = sum_{s<=t} max(0, dT_s): total upward
#: travel of the trajectory (a ratchet on warming increments).
CUP_TERMS: tuple[str, ...] = ("CUP", "T*CUP")

#: Gradient-volatility states V_t = lam V_{t-1} + (1-lam)(dT_t)^2 (levels,
#: a std-scale sqrt transform, and a level interaction) — targets the
#: interannual-variability indicators directly.
VOL_TERMS: tuple[str, ...] = ("TVOL_80", "TVOL_95", "sqrtV_80", "T*TVOL_80")

#: Leaky-running-max drawdowns LDD_mu = LMAX_mu - T: like DDOWN but the
#: reference peak decays (mu per year) instead of ratcheting forever.
LMAX_TERMS: tuple[str, ...] = ("LDD_95", "LDD_99", "T*LDD_95")

#: Ratchet hinges max(0, T_runmax - k_j) on the running max itself: switch
#: on once the trajectory has EVER exceeded k_j and stay on (knots at
#: quantiles of the training running max).
RUNMAX_KNOT_TERMS: tuple[str, ...] = ("M_above_m1", "M_above_m2", "M_above_m3")

#: Time since the last running-max peak (years) and the discounted
#: drawdown memory D_t = 0.9 D_{t-1} + drawdown_t (a forgetting CDD).
DEBT_TERMS: tuple[str, ...] = ("TSP", "DDM_90")

#: Departure x drawdown interaction max(0, T - T_bar) * DDOWN: active only
#: on the early down-leg (still above the trailing mean, already off-peak).
DEP_DD_TERMS: tuple[str, ...] = ("dep_pos*DDOWN",)

#: Smoothed drawdown (v1.2). ``SDDOWN`` = :func:`tyler.io.gts.smoothed_drawdown`
#: of the 1850-spliced GMT path: running max of the 21-yr *centred* rolling
#: mean minus that rolling mean (the TYLER v1.1 matcher convention, imported,
#: not re-implemented). The raw-annual ``DDOWN`` is noise-driven -- positive
#: in 24-90% of the years of monotone warming scenarios -- whereas
#: ``SDDOWN`` is ~0 on any monotone path and positive only on a genuine
#: post-peak cooling leg. The raw ``DDOWN`` terms/forms are kept unchanged
#: for back-compatibility. NOTE: the centred window is *non-causal* (uses
#: T up to t+10), so SDD forms cannot be written as GAMS recursions; they
#: are excluded from the initial-state and equation-mode exports and need
#: the SDD path precomputed exogenously.
SDD_TERMS: tuple[str, ...] = ("SDDOWN", "T*SDDOWN")
#: Hinges max(0, SDDOWN - delta_j), deltas at positive-SDD quantiles (knot).
SDD_KNOT_TERMS: tuple[str, ...] = ("SD_above_d1", "SD_above_d2")

ALL_TERMS: tuple[str, ...] = (
    "intercept",
    *POLY_DEGREE.keys(),
    *CENTERED_DEGREE.keys(),
    *CHEB_DEGREE.keys(),
    *LOG_TERMS,
    *EXP_TERMS,
    *RBF_TERMS,
    *LOR_TERMS,
    *AGL_TERMS,
    *AGR_TERMS,
    *SIG_TERMS,
    *SIGW_TERMS,
    *SP_TERMS,
    *ISP_TERMS,
    *FOURIER_TERMS,
    *GOMP_TERMS,
    *PROBIT_TERMS,
    *RICKER_TERMS,
    *SQRTH_TERMS,
    *MM_TERMS,
    *HT_TERMS,
    *BCAB_TERMS,
    *BOX_TERMS,
    *ADAPTATION_TERMS,
    *DEPARTURE_TERMS,
    *KNOT_TERMS,
    *LAG_TERMS,
    *GATED_RATE_TERMS,
    *EWMA_LEVEL_TERMS,
    *EWMA_DEP_TERMS,
    *EWMA_X_TERMS,
    *WINDOW_LEVEL_TERMS,
    *WINDOW_DEP_TERMS,
    *DRAWDOWN_TERMS,
    *DRAWDOWN_KNOT_TERMS,
    *CE_TERMS,
    *CE_X_TERMS,
    *TP_TERMS,
    *TD_TERMS,
    *CDD_TERMS,
    *CDD_KNOT_TERMS,
    *CUP_TERMS,
    *VOL_TERMS,
    *LMAX_TERMS,
    *RUNMAX_KNOT_TERMS,
    *DEBT_TERMS,
    *DEP_DD_TERMS,
    *SDD_TERMS,
    *SDD_KNOT_TERMS,
)

#: Input columns (beyond T) the fitter knows how to pull from a row-frame.
OPTIONAL_INPUT_COLUMNS: tuple[str, ...] = (
    "T_bar",
    "T_lag1",
    "T_lag2",
    "T_lag3",
    "T_lag5",
    "T_lag10",
    "T_win5",
    "T_win10",
    "EWMA_30",
    "EWMA_50",
    "EWMA_80",
    "EWMA_90",
    "EWMA_95",
    "EWMA_99",
    "T_runmax",
    "T_runmax_lag1",
    "CE_q25",
    "CE_q50",
    "CE_q75",
    "CE_q90",
    "CDD",
    "CUP",
    "TVOL_80",
    "TVOL_95",
    "LMAX_95",
    "LMAX_99",
    "TSP",
    "DDM_90",
    "SDD",
    # v1.3 extended states (read only by extended-library forms)
    "SMAX",
    "RATE_80",
    "RATE_90",
)

#: Extra input columns each term needs (terms not listed need only T).
_TERM_INPUTS: dict[str, tuple[str, ...]] = {
    **{t: ("T_bar",) for t in ADAPTATION_TERMS},
    **{t: ("T_bar",) for t in DEPARTURE_TERMS},
    **{t: ("T_bar",) for t in TBAR_KNOT_TERMS},
    **{t: ("T_bar",) for t in TP_TERMS},
    "T_lag1": ("T_lag1",),
    "T_lag2": ("T_lag2",),
    "T_lag3": ("T_lag3",),
    "T_lag5": ("T_lag5",),
    "T_lag10": ("T_lag10",),
    "dT": ("T_lag1",),
    "dT_lag1": ("T_lag1", "T_lag2"),
    "d2T": ("T_lag1", "T_lag2"),
    "dT_pos": ("T_lag1",),
    "dT_neg": ("T_lag1",),
    "dT3_pos": ("T_lag3",),
    "dT3_neg": ("T_lag3",),
    "dT5_pos": ("T_lag5",),
    "dT5_neg": ("T_lag5",),
    "dT10_pos": ("T_lag10",),
    "dT10_neg": ("T_lag10",),
    "T*T_lag1": ("T_lag1",),
    "T_lag1^2": ("T_lag1",),
    "T*dT": ("T_lag1",),
    "dT^2": ("T_lag1",),
    "T_above_k1*dT": ("T_lag1",),
    "T_above_k1*dT_pos": ("T_lag1",),
    "T_above_k1*dT_neg": ("T_lag1",),
    "sigT*dT": ("T_lag1",),
    "sigT*dT_neg": ("T_lag1",),
    "dT*T_bar": ("T_bar", "T_lag1"),
    **{t: (t,) for t in EWMA_LEVEL_TERMS},
    **{t: ("EWMA_" + t[3:5],) for t in EWMA_DEP_TERMS},
    "T*EWMA_80": ("EWMA_80",),
    **{t: (t,) for t in WINDOW_LEVEL_TERMS},
    "win5_pos": ("T_win5",),
    "win5_neg": ("T_win5",),
    "win10_pos": ("T_win10",),
    "win10_neg": ("T_win10",),
    "DDOWN": ("T_runmax",),
    "T*DDOWN": ("T_runmax",),
    "DDOWN^2": ("T_runmax",),
    "dDDOWN": ("T_runmax", "T_runmax_lag1", "T_lag1"),
    "DDOWN*dT": ("T_runmax", "T_lag1"),
    **{t: ("T_runmax",) for t in DRAWDOWN_KNOT_TERMS},
    **{t: (t,) for t in CE_TERMS},
    "T*CE_q50": ("CE_q50",),
    **{t: ("T_runmax",) for t in TD_TERMS},
    "CDD": ("CDD",),
    "T*CDD": ("CDD",),
    **{t: ("CDD",) for t in CDD_KNOT_TERMS},
    "CUP": ("CUP",),
    "T*CUP": ("CUP",),
    "TVOL_80": ("TVOL_80",),
    "TVOL_95": ("TVOL_95",),
    "sqrtV_80": ("TVOL_80",),
    "T*TVOL_80": ("TVOL_80",),
    "LDD_95": ("LMAX_95",),
    "LDD_99": ("LMAX_99",),
    "T*LDD_95": ("LMAX_95",),
    **{t: ("T_runmax",) for t in RUNMAX_KNOT_TERMS},
    "TSP": ("TSP",),
    "DDM_90": ("DDM_90",),
    "dep_pos*DDOWN": ("T_bar", "T_runmax"),
    "SDDOWN": ("SDD",),
    "T*SDDOWN": ("SDD",),
    **{t: ("SDD",) for t in SDD_KNOT_TERMS},
}

# Backwards-compatible lag-dependency view (largest T_lag<k> index needed).
_LAG_DEPENDENCIES: dict[str, int] = {
    term: max(int(c.split("g")[-1]) for c in cols if c.startswith("T_lag"))
    for term, cols in _TERM_INPUTS.items()
    if any(c.startswith("T_lag") for c in cols)
}

# ---------------------------------------------------------------------------
# Candidate forms
# ---------------------------------------------------------------------------

FORMS: dict[str, tuple[str, ...]] = {
    # ---- Pure polynomial in T (memoryless) --------------------------------
    "P1": ("T",),
    "P2": ("T", "T^2"),
    "P3": ("T", "T^2", "T^3"),
    "P4": ("T", "T^2", "T^3", "T^4"),
    "P5": ("T", "T^2", "T^3", "T^4", "T^5"),
    # Centered polynomials (T - mean(T_train))^d — same span as P4/P5 but
    # better conditioned columns.
    "PC4": ("Tc", "Tc^2", "Tc^3", "Tc^4"),
    "PC5": ("Tc", "Tc^2", "Tc^3", "Tc^4", "Tc^5"),
    # Chebyshev bases on the training interval — well-conditioned degree 5-7
    # (cheb_1 is affine in T, so no separate raw-T term).
    "CH5": ("cheb_1", "cheb_2", "cheb_3", "cheb_4", "cheb_5"),
    "CH6": ("cheb_1", "cheb_2", "cheb_3", "cheb_4", "cheb_5", "cheb_6"),
    "CH7": ("cheb_1", "cheb_2", "cheb_3", "cheb_4", "cheb_5", "cheb_6", "cheb_7"),
    # ---- Memoryless flexible bases (still functions of current T only) ----
    # log family: y = a + bT + c log T (+ d T log T)
    "LOG1": ("T", "logT"),
    "LOG2": ("T", "logT", "T*logT"),
    # exponential family: y = a + bT + c e^{(T-c0)/s} + d e^{-(T-c0)/s} (+ wide branch)
    "EXP2": ("T", "exp_pos", "exp_neg"),
    "EXP3": ("T", "exp_pos", "exp_neg", "exp_pos_w"),
    # Gaussian radial bumps at 3/5/7 quantile centers
    "RBF3": ("T", "rbf_1", "rbf_2", "rbf_3"),
    "RBF5": ("T", "rbf_1", "rbf_2", "rbf_3", "rbf_4", "rbf_5"),
    "RBF7": ("T", "rbf_1", "rbf_2", "rbf_3", "rbf_4", "rbf_5", "rbf_6", "rbf_7"),
    "RBF9": (
        "T", "rbf_1", "rbf_2", "rbf_3", "rbf_4", "rbf_5", "rbf_6", "rbf_7",
        "rbf_8", "rbf_9",
    ),
    # Lorentzian (heavy-tailed) bumps at quantile centers
    "LOR3": ("T", "lor_1", "lor_2", "lor_3"),
    "LOR5": ("T", "lor_1", "lor_2", "lor_3", "lor_4", "lor_5"),
    "LOR7": ("T", "lor_1", "lor_2", "lor_3", "lor_4", "lor_5", "lor_6", "lor_7"),
    # Asymmetric half-Gaussian pairs (left + right sides per center)
    "AG2": ("T", "agl_1", "agr_1", "agl_2", "agr_2"),
    "AG3": ("T", "agl_1", "agr_1", "agl_2", "agr_2", "agl_3", "agr_3"),
    "AGR3": ("T", "agr_1", "agr_2", "agr_3"),
    # logistic smooth thresholds at quantile centers
    "SIG3": ("T", "sig_1", "sig_2", "sig_3"),
    "SIG5": ("T", "sig_1", "sig_2", "sig_3", "sig_4", "sig_5"),
    "SIG7": ("T", "sig_1", "sig_2", "sig_3", "sig_4", "sig_5", "sig_6", "sig_7"),
    # multi-scale logistic ladders (geometrically narrowing widths)
    "SIGL3": ("T", "sigw_1", "sigw_2", "sigw_3"),
    "SIGL5": ("T", "sigw_1", "sigw_2", "sigw_3", "sigw_4", "sigw_5"),
    # softplus smooth hinges at quantile centers
    "SP3": ("T", "sp_1", "sp_2", "sp_3"),
    "SP5": ("T", "sp_1", "sp_2", "sp_3", "sp_4", "sp_5"),
    "SP7": ("T", "sp_1", "sp_2", "sp_3", "sp_4", "sp_5", "sp_6", "sp_7"),
    # monotone ramp saturations (I-spline style)
    "ISP4": ("T", "isp_1", "isp_2", "isp_3", "isp_4"),
    "ISP6": ("T", "isp_1", "isp_2", "isp_3", "isp_4", "isp_5", "isp_6"),
    # Fourier features on the training-T interval
    "FOUR2": ("T", "four_sin1", "four_cos1", "four_sin2", "four_cos2"),
    "FOUR3": (
        "T", "four_sin1", "four_cos1", "four_sin2", "four_cos2",
        "four_sin3", "four_cos3",
    ),
    # ---- Polynomial + adaptation (30-yr running mean) interaction ----------
    "A1": ("T", "T_bar", "T*T_bar"),
    "A2": ("T", "T^2", "T_bar", "T*T_bar"),
    "A3": ("T", "T^2", "T^3", "T_bar", "T*T_bar", "T^2*T_bar"),
    "A4": ("T", "T^2", "T^3", "T^4", "T_bar", "T*T_bar", "T^2*T_bar", "T^3*T_bar"),
    "A5": ("T", "T^2", "T^3", "T^4", "T^5", "T_bar", "T*T_bar"),
    # Bivariate polynomial surface in (T, T_bar)
    "B2": ("T", "T^2", "T_bar", "T_bar^2", "T*T_bar"),
    "B3": (
        "T", "T^2", "T^3",
        "T_bar", "T_bar^2",
        "T*T_bar", "T^2*T_bar", "T*T_bar^2",
    ),
    # ---- Piecewise-linear with data-driven quantile knots -------------------
    "K1": ("T", "T_above_k1"),
    "K2": ("T", "T_above_k1", "T_above_k2"),
    "K3": ("T", "T_above_k1", "T_above_k2", "T_above_k3"),
    "K4": ("T", "T_above_k1", "T_above_k2", "T_above_k3", "T_above_k4"),
    "K5": ("T", "T_above_k1", "T_above_k2", "T_above_k3", "T_above_k4", "T_above_k5"),
    "K6": (
        "T", "T_above_k1", "T_above_k2", "T_above_k3", "T_above_k4",
        "T_above_k5", "T_above_k6",
    ),
    "K7": (
        "T", "T_above_k1", "T_above_k2", "T_above_k3", "T_above_k4",
        "T_above_k5", "T_above_k6", "T_above_k7",
    ),
    "K8": (
        "T", "T_above_k1", "T_above_k2", "T_above_k3", "T_above_k4",
        "T_above_k5", "T_above_k6", "T_above_k7", "T_above_k8",
    ),
    "K10": ("T",) + tuple(f"T_above_k{i}" for i in range(1, 11)),
    "K12": ("T",) + tuple(f"T_above_k{i}" for i in range(1, 13)),
    # Polynomial + piecewise hybrid
    "PK21": ("T", "T^2", "T_above_k1"),
    "PK22": ("T", "T^2", "T_above_k1", "T_above_k2"),
    "PK31": ("T", "T^2", "T^3", "T_above_k1"),
    # Smooth piecewise: squared hinges -> derivative-continuous at the knot
    "S1": ("T", "T_above_k1^2"),
    "S2": ("T", "T_above_k1^2", "T_above_k2^2"),
    "S3": ("T", "T_above_k1^2", "T_above_k2^2", "T_above_k3^2"),
    "S4": ("T",) + tuple(f"T_above_k{i}^2" for i in range(1, 5)),
    "S5": ("T",) + tuple(f"T_above_k{i}^2" for i in range(1, 6)),
    "S6": ("T",) + tuple(f"T_above_k{i}^2" for i in range(1, 7)),
    "S8": ("T",) + tuple(f"T_above_k{i}^2" for i in range(1, 9)),
    # Quadratic splines: global quadratic + squared hinges
    "QS3": ("T", "T^2", "T_above_k1^2", "T_above_k2^2", "T_above_k3^2"),
    "QS4": ("T", "T^2", "T_above_k1^2", "T_above_k2^2", "T_above_k3^2", "T_above_k4^2"),
    "QS5": ("T", "T^2") + tuple(f"T_above_k{i}^2" for i in range(1, 6)),
    "QS6": ("T", "T^2") + tuple(f"T_above_k{i}^2" for i in range(1, 7)),
    # Restricted (natural) cubic splines, Harrell construction: fit in the
    # constrained basis (linear tails beyond the boundary knots), stored as
    # K cubed-hinge coefficients obeying sum(c)=0 and sum(c*k)=0.
    "RCS3": ("T", "T_above_k1^3", "T_above_k2^3", "T_above_k3^3"),
    "RCS4": ("T", "T_above_k1^3", "T_above_k2^3", "T_above_k3^3", "T_above_k4^3"),
    "RCS5": (
        "T", "T_above_k1^3", "T_above_k2^3", "T_above_k3^3", "T_above_k4^3",
        "T_above_k5^3",
    ),
    "RCS6": (
        "T", "T_above_k1^3", "T_above_k2^3", "T_above_k3^3", "T_above_k4^3",
        "T_above_k5^3", "T_above_k6^3",
    ),
    "RCS7": (
        "T", "T_above_k1^3", "T_above_k2^3", "T_above_k3^3", "T_above_k4^3",
        "T_above_k5^3", "T_above_k6^3", "T_above_k7^3",
    ),
    "RCS8": ("T",) + tuple(f"T_above_k{i}^3" for i in range(1, 9)),
    "RCS9": ("T",) + tuple(f"T_above_k{i}^3" for i in range(1, 10)),
    "RCS10": ("T",) + tuple(f"T_above_k{i}^3" for i in range(1, 11)),
    # ---- Adaptation + piecewise ---------------------------------------------
    "AK2": ("T", "T^2", "T_bar", "T*T_bar", "T_above_k1"),
    # Hinge x adaptation interactions (extends AK2)
    "KA2": ("T", "T_above_k1", "T_above_k2", "T_above_k1*T_bar", "T_above_k2*T_bar"),
    "KA3": (
        "T", "T_above_k1", "T_above_k2", "T_above_k3",
        "T_above_k1*T_bar", "T_above_k2*T_bar", "T_above_k3*T_bar",
    ),
    # ---- Lagged GMT (autoregressive) ---------------------------------------
    "L1": ("T", "T_lag1"),
    "L2": ("T", "T_lag1", "T_lag2"),
    "L3": ("T", "T_lag1", "T_lag2", "T_lag3"),
    # Multi-horizon lag levels
    "LAGP": ("T", "T_lag1", "T_lag5", "T_lag10"),
    # Orthogonal contrast forms (level + year-over-year change)
    "D1": ("T", "dT"),
    "D2": ("T", "T_lag1", "dT"),
    # Direction-split year-over-year change: warming vs cooling years
    "DS1": ("T", "dT_pos", "dT_neg"),
    "DS2": ("T", "T^2", "dT_pos", "dT_neg"),
    # Multi-horizon deltas, direction-split
    "DH3": ("T", "dT3_pos", "dT3_neg"),
    "DH5": ("T", "dT5_pos", "dT5_neg"),
    "DH10": ("T", "dT10_pos", "dT10_neg"),
    # Level + gradient + acceleration
    "ACC1": ("T", "dT", "d2T"),
    # Polynomial + lag mixture
    "LP2": ("T", "T^2", "T_lag1"),
    "LP3": ("T", "T^2", "T^3", "T_lag1"),
    # Lag interactions
    "X1": ("T", "T_lag1", "T*T_lag1"),
    "X2": ("T", "T^2", "T_lag1", "T_lag1^2", "T*T_lag1"),
    # Gradient interactions
    "XD1": ("T", "dT", "T*dT"),
    "XD2": ("T", "T_above_k1", "dT", "T_above_k1*dT"),
    # ---- Departure-from-trailing-mean hinges (hysteresis switch) -----------
    "DEP1": ("T", "dep_pos", "dep_neg"),
    "DEP2": ("T", "T^2", "dep_pos", "dep_neg", "T*dep_pos", "T*dep_neg"),
    # RCS in T + the DEP hinge pair (path-aware kitchen sinks)
    "RD3": (
        "T", "T_above_k1^3", "T_above_k2^3", "T_above_k3^3", "dep_pos", "dep_neg",
    ),
    "RD4": (
        "T", "T_above_k1^3", "T_above_k2^3", "T_above_k3^3", "T_above_k4^3",
        "dep_pos", "dep_neg",
    ),
    # EWMA memory states at six memory lengths (generalised DEP family)
    "EW30": ("T", "EWMA_30", "dep30_pos", "dep30_neg"),
    "EW50": ("T", "EWMA_50", "dep50_pos", "dep50_neg"),
    "EW80": ("T", "EWMA_80", "dep80_pos", "dep80_neg"),
    "EW90": ("T", "EWMA_90", "dep90_pos", "dep90_neg"),
    "EW95": ("T", "EWMA_95", "dep95_pos", "dep95_neg"),
    "EW99": ("T", "EWMA_99", "dep99_pos", "dep99_neg"),
    # EWMA x level interaction
    "EWX1": ("T", "EWMA_80", "T*EWMA_80"),
    # Trailing window-mean states (boxcar DEP siblings)
    "LW5": ("T", "T_win5", "win5_pos", "win5_neg"),
    "LW10": ("T", "T_win10", "win10_pos", "win10_neg"),
    # Running-max drawdown (post-peak switch)
    "MSF1": ("T", "DDOWN"),
    "MSF2": ("T", "DDOWN", "D_above_d1", "D_above_d2"),
    "MSF3": ("T", "DDOWN", "D_above_d1", "D_above_d2", "D_above_d3", "D_above_d4"),
    "MSF4": ("T", "DDOWN", "DDOWN^2", "D_above_d3", "D_above_d4"),
    # Drawdown rate (level + depth + speed of decline)
    "MSD1": ("T", "DDOWN", "dDDOWN"),
    # Drawdown + direction-split gradient
    "MDS1": ("T", "DDOWN", "dT_pos", "dT_neg"),
    # Cumulative exceedance (integrated heat load / degree-years)
    "CE1": ("T", "CE_q50"),
    "CE2": ("T", "CE_q50", "CE_q75"),
    "CE3": ("T", "CE_q25", "CE_q50", "CE_q75"),
    "CEH": ("T", "CE_q50", "CE_q90"),
    # CE x level interactions
    "CEX1": ("T", "CE_q50", "T*CE_q50"),
    "CE2X": ("T", "CE_q50", "CE_q75", "T*CE_q50"),
    # CE + departure hinges
    "CED1": ("T", "CE_q50", "dep_pos", "dep_neg"),
    # Tensor hinges in (T, T_bar)
    "TP1": ("T", "T_bar", "TP_11", "TP_12", "TP_21", "TP_22"),
    # Tensor hinges in (T, drawdown): hot AND post-peak switches
    "TD1": ("T", "DDOWN", "TD_11", "TD_12", "TD_21", "TD_22"),
    "TDL1": ("T", "DDOWN", "TD_11", "TD_22"),
    # Drawdown x level / x gradient interactions
    "DD1": ("T", "DDOWN", "T*DDOWN"),
    "DD2": ("T", "DDOWN", "DDOWN^2", "T*DDOWN"),
    "DDX1": ("T", "DDOWN", "DDOWN*dT"),
    # ==== Wave 3 (128 -> 256): new shapes and new states =====================
    # ---- Gompertz saturation ladders (asymmetric sigmoids) ------------------
    "GOM1": ("T", "gomp_1"),
    "GOM2": ("T", "gomp_1", "gomp_2"),
    "GOM3": ("T", "gomp_1", "gomp_2", "gomp_3"),
    "GOM4": ("T", "gomp_1", "gomp_2", "gomp_3", "gomp_4"),
    "GOM5": ("T", "gomp_1", "gomp_2", "gomp_3", "gomp_4", "gomp_5"),
    # ---- Probit (normal-CDF) step ladders ------------------------------------
    "PRB1": ("T", "prb_1"),
    "PRB2": ("T", "prb_1", "prb_2"),
    "PRB3": ("T", "prb_1", "prb_2", "prb_3"),
    "PRB4": ("T", "prb_1", "prb_2", "prb_3", "prb_4"),
    "PRB5": ("T", "prb_1", "prb_2", "prb_3", "prb_4", "prb_5"),
    # ---- Ricker wavelet ladders (sign-changing local bumps) ------------------
    "RIC1": ("T", "rick_1"),
    "RIC2": ("T", "rick_1", "rick_2"),
    "RIC3": ("T", "rick_1", "rick_2", "rick_3"),
    "RIC4": ("T", "rick_1", "rick_2", "rick_3", "rick_4"),
    "RIC5": ("T", "rick_1", "rick_2", "rick_3", "rick_4", "rick_5"),
    # ---- sqrt-hinge ladders (concave thresholds) -----------------------------
    "SQH1": ("T", "sqh_1"),
    "SQH2": ("T", "sqh_1", "sqh_2"),
    "SQH3": ("T", "sqh_1", "sqh_2", "sqh_3"),
    "SQH4": ("T", "sqh_1", "sqh_2", "sqh_3", "sqh_4"),
    "SQH5": ("T", "sqh_1", "sqh_2", "sqh_3", "sqh_4", "sqh_5"),
    # ---- Michaelis-Menten saturation ladders ---------------------------------
    "MM1": ("T", "mm_1"),
    "MM2": ("T", "mm_1", "mm_2"),
    "MM3": ("T", "mm_1", "mm_2", "mm_3"),
    "MM4": ("T", "mm_1", "mm_2", "mm_3", "mm_4"),
    "MM5": ("T", "mm_1", "mm_2", "mm_3", "mm_4", "mm_5"),
    # ---- heavy-tailed saturating bump ladders --------------------------------
    "HT1": ("T", "ht_1"),
    "HT2": ("T", "ht_1", "ht_2"),
    "HT3": ("T", "ht_1", "ht_2", "ht_3"),
    "HT4": ("T", "ht_1", "ht_2", "ht_3", "ht_4"),
    "HT5": ("T", "ht_1", "ht_2", "ht_3", "ht_4", "ht_5"),
    # ---- bent-cable ladders (two linear regimes, quadratic joins) ------------
    "BC1": ("T", "bcab_1"),
    "BC2": ("T", "bcab_1", "bcab_2"),
    "BC3": ("T", "bcab_1", "bcab_2", "bcab_3"),
    "BC4": ("T", "bcab_1", "bcab_2", "bcab_3", "bcab_4"),
    "BC5": ("T", "bcab_1", "bcab_2", "bcab_3", "bcab_4", "bcab_5"),
    # ---- smooth boxcar ladders (band indicators over the training range) -----
    "BOX1": ("T", "box_1"),
    "BOX2": ("T", "box_1", "box_2"),
    "BOX3": ("T", "box_1", "box_2", "box_3"),
    "BOX4": ("T", "box_1", "box_2", "box_3", "box_4"),
    # ---- rate-centric lag forms ----------------------------------------------
    "DQ1": ("T", "dT", "dT^2"),
    "DQ2": ("T", "dT_pos", "dT_neg", "dT^2"),
    # multi-horizon direction-split rate mixes
    "RH1": ("T", "dT_pos", "dT_neg", "dT5_pos", "dT5_neg"),
    "RH2": ("T", "dT_pos", "dT_neg", "dT10_pos", "dT10_neg"),
    "RH3": ("T", "dT_pos", "dT_neg", "dT3_pos", "dT3_neg"),
    # sigmoid-gated rates ("rate matters only when hot")
    "SGD1": ("T", "dT", "sigT*dT"),
    "SGDN1": ("T", "dT_neg", "sigT*dT_neg"),
    # hinge-gated direction-split rates
    "KDP1": ("T", "dT_pos", "T_above_k1*dT_pos"),
    "KDN1": ("T", "dT_neg", "T_above_k1*dT_neg"),
    # rate x adaptation
    "RTB1": ("T", "dT", "dT*T_bar"),
    "RTB2": ("T", "T_bar", "dT", "dT*T_bar"),
    # ---- new-basis x drawdown combos (saturation + post-peak switch) ---------
    "GOMD1": ("T", "gomp_1", "DDOWN"),
    "PRBD1": ("T", "prb_1", "DDOWN"),
    "RICD1": ("T", "rick_1", "DDOWN"),
    "SQHD1": ("T", "sqh_1", "DDOWN"),
    "MMD1": ("T", "mm_1", "DDOWN"),
    "HTD1": ("T", "ht_1", "DDOWN"),
    "BCD1": ("T", "bcab_1", "DDOWN"),
    "BOXD1": ("T", "box_1", "DDOWN"),
    # ---- new-basis x direction-split rate combos -----------------------------
    "GOMR1": ("T", "gomp_1", "dT_pos", "dT_neg"),
    "PRBR1": ("T", "prb_1", "dT_pos", "dT_neg"),
    "RICR1": ("T", "rick_1", "dT_pos", "dT_neg"),
    "SQHR1": ("T", "sqh_1", "dT_pos", "dT_neg"),
    "MMR1": ("T", "mm_1", "dT_pos", "dT_neg"),
    "HTR1": ("T", "ht_1", "dT_pos", "dT_neg"),
    "BCR1": ("T", "bcab_1", "dT_pos", "dT_neg"),
    "BOXR1": ("T", "box_1", "dT_pos", "dT_neg"),
    # ---- new-basis x departure-hinge combos ----------------------------------
    "GOMDP1": ("T", "gomp_1", "dep_pos", "dep_neg"),
    "PRBDP1": ("T", "prb_1", "dep_pos", "dep_neg"),
    "RICDP1": ("T", "rick_1", "dep_pos", "dep_neg"),
    "SQHDP1": ("T", "sqh_1", "dep_pos", "dep_neg"),
    "MMDP1": ("T", "mm_1", "dep_pos", "dep_neg"),
    "HTDP1": ("T", "ht_1", "dep_pos", "dep_neg"),
    "BCDP1": ("T", "bcab_1", "dep_pos", "dep_neg"),
    "BOXDP1": ("T", "box_1", "dep_pos", "dep_neg"),
    # ---- cumulative drawdown ("recovery debt") -------------------------------
    "CDD1": ("T", "CDD"),
    "CDD2": ("T", "DDOWN", "CDD"),
    "CDDX1": ("T", "CDD", "T*CDD"),
    "CDDN1": ("T", "CDD", "dT_neg"),
    "CDDR1": ("T", "CDD", "dT_pos", "dT_neg"),
    "CDH1": ("T", "CDD_above_c1"),
    "CDH2": ("T", "CDD_above_c1", "CDD_above_c2"),
    # ---- discounted drawdown memory (forgetting recovery debt) ---------------
    "DDM1": ("T", "DDM_90"),
    "DDM2": ("T", "DDOWN", "DDM_90"),
    # ---- cumulative up-moves (warming-increment ratchet) ---------------------
    "CUP1": ("T", "CUP"),
    "CUP2": ("T", "CUP", "dT"),
    "CUPX1": ("T", "CUP", "T*CUP"),
    # ---- gradient-volatility states (targets TVAR-like indicators) -----------
    "VOL80": ("T", "TVOL_80"),
    "VOL95": ("T", "TVOL_95"),
    "VOL2": ("T", "TVOL_80", "TVOL_95"),
    "VOLS1": ("T", "sqrtV_80"),
    "VOLS2": ("T", "sqrtV_80", "dT_pos", "dT_neg"),
    "VOLX1": ("T", "TVOL_80", "T*TVOL_80"),
    "VOLD1": ("T", "TVOL_80", "dT_pos", "dT_neg"),
    "VOLDD1": ("T", "TVOL_80", "DDOWN"),
    # ---- leaky running max (decaying peak reference) -------------------------
    "LM95": ("T", "LDD_95"),
    "LM99": ("T", "LDD_99"),
    "LMB1": ("T", "LDD_95", "LDD_99"),
    "LMX1": ("T", "LDD_95", "T*LDD_95"),
    "LMD1": ("T", "DDOWN", "LDD_95"),
    "LMN1": ("T", "LDD_95", "dT_neg"),
    "LMR1": ("T", "LDD_95", "dT_pos", "dT_neg"),
    # ---- runmax ratchet hinges ("ever exceeded k") ---------------------------
    "RMK1": ("T", "M_above_m1"),
    "RMK2": ("T", "M_above_m1", "M_above_m2"),
    "RMK3": ("T", "M_above_m1", "M_above_m2", "M_above_m3"),
    # ---- time since peak / departure x drawdown ------------------------------
    "TSP1": ("T", "TSP"),
    "TSP2": ("T", "DDOWN", "TSP"),
    "DPD1": ("T", "DDOWN", "dep_pos*DDOWN"),
    # ---- small parsimony rungs of proven state families ----------------------
    "EWH30": ("T", "dep30_pos", "dep30_neg"),
    "EWH50": ("T", "dep50_pos", "dep50_neg"),
    "EWH80": ("T", "dep80_pos", "dep80_neg"),
    "EWH90": ("T", "dep90_pos", "dep90_neg"),
    "EWH95": ("T", "dep95_pos", "dep95_neg"),
    "EWH99": ("T", "dep99_pos", "dep99_neg"),
    "EWL30": ("T", "EWMA_30"),
    "EWL50": ("T", "EWMA_50"),
    "EWL80": ("T", "EWMA_80"),
    "EWL90": ("T", "EWMA_90"),
    "EWL95": ("T", "EWMA_95"),
    "EWL99": ("T", "EWMA_99"),
    "MSH1": ("T", "D_above_d1"),
    "MSH2": ("T", "D_above_d1", "D_above_d3"),
    "CEL1": ("T", "CE_q25"),
    "CEL2": ("T", "CE_q90"),
    "LWH5": ("T", "win5_pos", "win5_neg"),
    "LWH10": ("T", "win10_pos", "win10_neg"),
    "DDR1": ("T", "dDDOWN"),
    "TDS1": ("T", "TD_22"),
    "TPS1": ("T", "TP_22"),
    # ==== v1.2: smoothed-drawdown variants (noise-robust post-peak switch) ====
    # Same roles as MSF1 / MSF2 / DD1 but on the 21-yr-smoothed drawdown.
    "SMSF1": ("T", "SDDOWN"),
    "SMSF2": ("T", "SDDOWN", "SD_above_d1", "SD_above_d2"),
    "SDX1": ("T", "SDDOWN", "T*SDDOWN"),
}

#: Forms fitted with the Harrell natural-spline constraint: two boundary
#: linearity conditions tie the cubed-hinge coefficients together, so the
#: number of *free* parameters is two fewer than the stored coefficients.
RCS_FORMS: frozenset[str] = frozenset(
    {"RCS3", "RCS4", "RCS5", "RCS6", "RCS7", "RCS8", "RCS9", "RCS10", "RD3", "RD4"}
)

# ---------------------------------------------------------------------------
# Extended library (v1.3) -- OPT-IN, never part of the default pool
# ---------------------------------------------------------------------------
#
# ``FORMS`` above is the frozen default library (259 forms): ``forms=None``
# still means exactly these, so default fits are unchanged byte for byte.
# The extension below is reached with ``library="extended"`` (or by naming
# its forms in an allowlist). Every extended family is SMOOTH TIER by
# construction (C^1 in T and in every state, no max/min/hinge/clip), so each
# one has a GAMS equation-mode (NLP) expression:
#
# * smooth replacements of kinked terms: softplus departures from T_bar /
#   EWMA_80 (``spdep*``) instead of the ``dep_*`` hinges, softplus
#   direction-split rates (``spdT_*``) instead of ``dT_pos/neg``, and a
#   smooth drawdown ``SDN = SMAX - T`` on the soft running max ``SMAX`` (a
#   causal softplus recursion) instead of ``DDOWN`` (running max) and the
#   non-causal ``SDD``;
# * causal rate x level interactions on the EWMA-smoothed gradient
#   ``RATE_lam`` (R_t = lam R_{t-1} + (1-lam)(T_t - T_{t-1}));
# * anomaly-in / anomaly-out forms (``Ta = T - T_ref``; every basis column is
#   0 at Ta = 0, so ``y - intercept`` depends on the anomaly only and the
#   form is invariant to the absolute-GMT baseline);
# * nonlinear-in-parameter LINK forms (:data:`LINK_FORMS`): bounded counts
#   ``lb + (ub - lb) h(eta)`` with the logistic / complementary-log-log
#   inverse link h and the registry bounds (``IndicatorSpec.lower/upper``),
#   and log-link ``lb + exp(eta)`` for positive skewed indicators; ``eta`` is
#   a linear predictor in the smooth vocabulary. They are fitted by bounded
#   nonlinear least squares (:mod:`tyler.surrogate.fit`), with fit status.

#: Scale (degC) of the soft running max SMAX_t = SMAX_{t-1} + s softplus((T_t
#: - SMAX_{t-1})/s): within ~s log 2 of max(SMAX_{t-1}, T_t) per step.
SMAX_SCALE: float = 0.1
#: EWMA factors of the smoothed-gradient states RATE_lam.
RATE_LAMBDAS: dict[str, float] = {"RATE_80": 0.80, "RATE_90": 0.90}
#: Extended (v1.3) state input columns (smooth causal recursions).
EXT_STATE_COLUMNS: tuple[str, ...] = ("SMAX", *RATE_LAMBDAS)

#: Softplus departures from T_bar / EWMA_80 (smooth ``dep_*``; knot unused,
#: scale = frozen softness s).
SDEP_TERMS: tuple[str, ...] = ("spdep_pos", "spdep_neg")
SDEPE_TERMS: tuple[str, ...] = ("spdep80_pos", "spdep80_neg")
#: Softplus direction-split yearly rates (smooth ``dT_pos/neg``).
SDT_TERMS: tuple[str, ...] = ("spdT_pos", "spdT_neg")
#: Smooth drawdown SDN = SMAX - T and its level / depth interactions.
SDN_TERMS: tuple[str, ...] = ("SDN", "T*SDN", "SDN^2")
#: EWMA-smoothed gradient states and their level interactions.
RATE_TERMS: tuple[str, ...] = (
    "RATE_80", "RATE_90", "T*RATE_80", "T*RATE_90", "T_bar*RATE_80",
)
#: Anomaly terms, Ta = T - T_ref (T_ref frozen, stored as the knot).
ANOM_TERMS: tuple[str, ...] = ("Ta", "Ta^2", "Ta^3", "Ta*RATE_80")
EXT_TERMS: tuple[str, ...] = (
    *SDEP_TERMS, *SDEPE_TERMS, *SDT_TERMS, *SDN_TERMS, *RATE_TERMS, *ANOM_TERMS,
)
_EXT_TERM_SET: frozenset[str] = frozenset(EXT_TERMS)

_EXT_TERM_INPUTS: dict[str, tuple[str, ...]] = {
    "spdep_pos": ("T_bar",), "spdep_neg": ("T_bar",),
    "spdep80_pos": ("EWMA_80",), "spdep80_neg": ("EWMA_80",),
    "spdT_pos": ("T_lag1",), "spdT_neg": ("T_lag1",),
    "SDN": ("SMAX",), "T*SDN": ("SMAX",), "SDN^2": ("SMAX",),
    "RATE_80": ("RATE_80",), "RATE_90": ("RATE_90",),
    "T*RATE_80": ("RATE_80",), "T*RATE_90": ("RATE_90",),
    "T_bar*RATE_80": ("T_bar", "RATE_80"),
    "Ta*RATE_80": ("RATE_80",),
}

#: Identity-link extended forms (ridge, like the default library).
EXT_FORMS: dict[str, tuple[str, ...]] = {
    # smooth departure hinges (DEP1 / DEP2 / EWH80 analogues)
    "SDEP1": ("T", "spdep_pos", "spdep_neg"),
    "SDEP2": ("T", "T^2", "spdep_pos", "spdep_neg"),
    "SEW80": ("T", "spdep80_pos", "spdep80_neg"),
    # smooth direction-split rates (DS1 / DS2 analogues)
    "SDS1": ("T", "spdT_pos", "spdT_neg"),
    "SDS2": ("T", "T^2", "spdT_pos", "spdT_neg"),
    # smooth drawdown on the soft running max (MSF1 / MSF4 / DD1 analogues;
    # causal replacements of the non-causal SMSF/SDX forms)
    "SMD1": ("T", "SDN"),
    "SMD2": ("T", "SDN", "SDN^2"),
    "SMDX1": ("T", "SDN", "T*SDN"),
    "SMDE1": ("T", "EWMA_80", "SDN"),
    # causal rate x level interactions
    "RL80": ("T", "RATE_80", "T*RATE_80"),
    "RL90": ("T", "RATE_90", "T*RATE_90"),
    "RLQ80": ("T", "T^2", "RATE_80", "T*RATE_80"),
    "RLB80": ("T", "T_bar", "RATE_80", "T_bar*RATE_80"),
    "RLS80": ("T", "RATE_80", "SDN"),
    # anomaly in / anomaly out (baseline-invariant)
    "AN1": ("Ta",),
    "AN2": ("Ta", "Ta^2"),
    "AN3": ("Ta", "Ta^2", "Ta^3"),
    "ANR1": ("Ta", "Ta^2", "RATE_80", "Ta*RATE_80"),
}

#: Inverse links of the nonlinear-in-parameter forms.
LINKS: tuple[str, ...] = ("identity", "logistic", "cloglog", "log")
#: Link forms: name -> (link, linear-predictor terms).
LINK_FORMS: dict[str, tuple[str, tuple[str, ...]]] = {
    # bounded counts: lb + (ub - lb) / (1 + exp(-eta))
    "LGT1": ("logistic", ("T",)),
    "LGT2": ("logistic", ("T", "T^2")),
    "LGTB1": ("logistic", ("T", "T_bar")),
    "LGTR1": ("logistic", ("T", "RATE_80")),
    # bounded counts: lb + (ub - lb) (1 - exp(-exp(eta)))
    "CLL1": ("cloglog", ("T",)),
    "CLL2": ("cloglog", ("T", "T^2")),
    # positive skewed: lb + exp(eta)
    "LL1": ("log", ("T",)),
    "LL2": ("log", ("T", "T^2")),
    "LLB1": ("log", ("T", "T_bar")),
    "LLR1": ("log", ("T", "RATE_80")),
}
#: ``form -> link`` for every form (default-library forms are identity).
FORM_LINKS: dict[str, str] = {
    **{f: "identity" for f in FORMS},
    **{f: "identity" for f in EXT_FORMS},
    **{f: link for f, (link, _) in LINK_FORMS.items()},
}
#: Names of the opt-in extended forms, library order.
EXTENDED_FORMS: tuple[str, ...] = (*EXT_FORMS, *LINK_FORMS)
#: Term tuples of EVERY form (default + extended); lookups go through this.
ALL_FORMS: dict[str, tuple[str, ...]] = {
    **FORMS,
    **EXT_FORMS,
    **{f: terms for f, (_, terms) in LINK_FORMS.items()},
}
def form_terms(form: str) -> tuple[str, ...]:
    """Term tuple of any form (default or extended). ``FORMS`` is consulted
    first so a form registered on the default dict at runtime is found."""
    terms = FORMS.get(form)
    return terms if terms is not None else ALL_FORMS[form]


#: Library names accepted by :func:`library_forms`.
LIBRARIES: tuple[str, ...] = ("default", "extended", "extended_only", "smooth")


def library_forms(library: str = "default") -> tuple[str, ...]:
    """Form names of a library: ``default`` (the frozen 259), ``extended``
    (default + v1.3 extension), ``extended_only`` or ``smooth`` (the
    smooth-tier forms of ``default``: C^1 in T and every state, so a
    gradient-based GAMS solver can use them; :func:`smooth_forms`)."""
    if library == "default":
        return tuple(FORMS)
    if library == "extended":
        return (*FORMS, *EXTENDED_FORMS)
    if library == "extended_only":
        return EXTENDED_FORMS
    if library == "smooth":
        return smooth_forms("default")
    raise ValueError(f"library must be one of {LIBRARIES}, got {library!r}")

#: Cross-product terms (T or a hinge of T, times a state/lag variable) —
#: used to classify forms into the ``interaction`` family class.
_INTERACTION_TERMS: frozenset[str] = frozenset(
    {
        "T*T_bar", "T*T_bar^2", "T^2*T_bar", "T^3*T_bar", "T^4*T_bar",
        "T*dep_pos", "T*dep_neg", "T*T_lag1", "T*dT", "T*DDOWN",
        "DDOWN*dT", "T*CE_q50", "T*EWMA_80",
        "sigT*dT", "sigT*dT_neg", "dT*T_bar",
        "T*CDD", "T*CUP", "T*TVOL_80", "T*LDD_95", "dep_pos*DDOWN",
        "T*SDDOWN",
        *TBAR_KNOT_TERMS, *DT_KNOT_TERMS, *TP_TERMS, *TD_TERMS,
    }
)
_STATE_INPUTS: frozenset[str] = frozenset(
    {
        "T_bar", "T_runmax", "T_runmax_lag1", "T_win5", "T_win10",
        "CDD", "CUP", "TVOL_80", "TVOL_95", "LMAX_95", "LMAX_99",
        "TSP", "DDM_90", "SDD",
        *EWMA_LEVEL_TERMS, *CE_TERMS,
    }
)
_LAG_INPUTS: frozenset[str] = frozenset(
    {"T_lag1", "T_lag2", "T_lag3", "T_lag5", "T_lag10"}
)

FAMILY_CLASSES: tuple[str, ...] = (
    "memoryless_poly", "memoryless_flex", "lag", "memory_state", "interaction",
)
GAMS_TIERS: tuple[str, ...] = ("A", "B", "C")


#: Terms that are C^1 (indeed C^inf) in T and in every state they read, and
#: are written without max/min/abs/hinges/conditionals -- i.e. usable inside a
#: GAMS *equation* (NLP) with endogenous temperature. ``logT``/``T*logT`` are
#: included: their 1e-3 floor is never active for absolute GMT (the export
#: equation mode bounds T >= 1 instead). ``TVOL_*`` is a smooth recursion
#: (V = lam V + (1-lam) dT^2); ``sqrtV_80`` is not (sqrt is not C^1 at 0).
#: Everything built on running maxima, exceedances, hinges, ramps, clips,
#: sqrt-hinges or saturations of a positive part is excluded.
SMOOTH_TERMS: frozenset[str] = frozenset(
    {
        *POLY_DEGREE, *CENTERED_DEGREE, *CHEB_DEGREE, *LOG_TERMS, *EXP_TERMS,
        *RBF_TERMS, *LOR_TERMS, *SIG_TERMS, *SIGW_TERMS, *SP_TERMS,
        *FOURIER_TERMS, *GOMP_TERMS, *PROBIT_TERMS, *RICKER_TERMS, *BOX_TERMS,
        *ADAPTATION_TERMS,
        "T_lag1", "T_lag2", "T_lag3", "T_lag5", "T_lag10",
        "dT", "dT_lag1", "d2T", "T*T_lag1", "T_lag1^2", "T*dT", "dT^2",
        "sigT*dT", "dT*T_bar",
        *EWMA_LEVEL_TERMS, *EWMA_X_TERMS, *WINDOW_LEVEL_TERMS,
        "TVOL_80", "TVOL_95", "T*TVOL_80",
    }
)


class FormMeta(NamedTuple):
    family: str
    family_class: str
    gams_tier: str
    #: True only if every term is in :data:`SMOOTH_TERMS` (C^1 in T and all
    #: states, no max/min/hinges/conditionals) -- the forms admissible in the
    #: GAMS equation-mode export (:func:`tyler.surrogate.export.write_gams_model`).
    smooth_tier: bool = False
    #: Inverse link of the form (``identity`` for every linear form; see
    #: :data:`LINK_FORMS`).
    link: str = "identity"
    #: ``default`` (the frozen 259-form pool) or ``extended`` (v1.3, opt-in).
    library: str = "default"
    #: Extended-library family tag (``smooth_hinge``, ``smooth_drawdown``,
    #: ``rate_level``, ``anomaly``, ``bounded_count``, ``log_link``); "" for
    #: the default library.
    tag: str = ""


def required_inputs(form: str) -> frozenset[str]:
    """Input columns (including ``T``) that the form's terms need."""
    needed = {"T"}
    for term in form_terms(form):
        needed.update(_TERM_INPUTS.get(term, ()))
        needed.update(_EXT_TERM_INPUTS.get(term, ()))
    return frozenset(needed)


def _classify(form: str) -> FormMeta:
    terms = set(FORMS[form])
    req = required_inputs(form)
    if terms & _INTERACTION_TERMS:
        cls = "interaction"
    elif req & _STATE_INPUTS:
        cls = "memory_state"
    elif req & _LAG_INPUTS:
        cls = "lag"
    elif terms <= set(POLY_DEGREE) | set(CENTERED_DEGREE) | set(CHEB_DEGREE):
        cls = "memoryless_poly"
    else:
        cls = "memoryless_flex"
    if req & _STATE_INPUTS:
        tier = "C"
    elif req & _LAG_INPUTS:
        tier = "B"
    else:
        tier = "A"
    return FormMeta(
        family=re.sub(r"\d+$", "", form),
        family_class=cls,
        gams_tier=tier,
        smooth_tier=all(term in SMOOTH_TERMS for term in FORMS[form]),
    )


FORM_META: dict[str, FormMeta] = {form: _classify(form) for form in FORMS}

#: Smooth (C^inf) extended terms; every extended family is built from these
#: plus :data:`SMOOTH_TERMS`.
EXT_SMOOTH_TERMS: frozenset[str] = frozenset(EXT_TERMS)
_EXT_INTERACTION_TERMS: frozenset[str] = frozenset(
    {"T*SDN", "T*RATE_80", "T*RATE_90", "T_bar*RATE_80", "Ta*RATE_80"}
)
_EXT_TAGS: dict[str, str] = {
    "SDEP": "smooth_hinge", "SEW": "smooth_hinge", "SDS": "smooth_hinge",
    "SMD": "smooth_drawdown", "SMDX": "smooth_drawdown", "SMDE": "smooth_drawdown",
    "RL": "rate_level", "RLQ": "rate_level", "RLB": "rate_level", "RLS": "rate_level",
    "AN": "anomaly", "ANR": "anomaly",
    "LGT": "bounded_count", "LGTB": "bounded_count", "LGTR": "bounded_count",
    "CLL": "bounded_count",
    "LL": "log_link", "LLB": "log_link", "LLR": "log_link",
}


def _classify_ext(form: str) -> FormMeta:
    """:class:`FormMeta` of an extended form (same class / tier rules as
    :func:`_classify`, with the extended states and interaction terms)."""
    terms = set(form_terms(form))
    req = required_inputs(form)
    states = _STATE_INPUTS | set(EXT_STATE_COLUMNS)
    if terms & (_INTERACTION_TERMS | _EXT_INTERACTION_TERMS):
        cls = "interaction"
    elif req & states:
        cls = "memory_state"
    elif req & _LAG_INPUTS:
        cls = "lag"
    elif terms <= set(POLY_DEGREE) | {"Ta", "Ta^2", "Ta^3"}:
        cls = "memoryless_poly"
    else:
        cls = "memoryless_flex"
    tier = "C" if req & states else ("B" if req & _LAG_INPUTS else "A")
    family = re.sub(r"\d+$", "", form)
    return FormMeta(
        family=family,
        family_class=cls,
        gams_tier=tier,
        smooth_tier=all(t in SMOOTH_TERMS or t in EXT_SMOOTH_TERMS for t in terms),
        link=FORM_LINKS[form],
        library="extended",
        tag=_EXT_TAGS.get(family, ""),
    )


FORM_META.update({form: _classify_ext(form) for form in EXTENDED_FORMS})

#: Forms whose basis reads a non-causal (centred-window) state; they cannot be
#: run as a recursion from shipped initial states (see ``SDD_TERMS``).
NONCAUSAL_INPUTS: frozenset[str] = frozenset({"SDD"})


def smooth_forms(library: str = "default") -> tuple[str, ...]:
    """Forms tagged ``smooth_tier`` (equation-mode admissible), library order."""
    return tuple(f for f in library_forms(library) if FORM_META[f].smooth_tier)


def library_summary(library: str = "default") -> dict:
    """Counts of the candidate library, for docs and the paper.

    Returns ``{"n_forms", "n_families", "n_terms", "by_class", "by_tier",
    "n_smooth", "smooth_by_tier"}``; the per-class / per-tier entries are
    ``{label: count}`` dicts (forms, not families). Docs should quote these
    numbers rather than hard-coding them.
    """
    from collections import Counter

    names = library_forms(library)
    metas = [FORM_META[f] for f in names]
    terms = {t for f in names for t in ALL_FORMS[f]}
    return {
        "n_forms": len(names),
        "n_families": len({m.family for m in metas}),
        # default: the whole default vocabulary; otherwise the terms used
        "n_terms": len(ALL_TERMS) - 1 if library == "default" else len(terms),
        "by_class": dict(Counter(m.family_class for m in metas)),
        "by_tier": dict(Counter(m.gams_tier for m in metas)),
        "families_by_class": {
            cls: len({m.family for m in metas if m.family_class == cls})
            for cls in FAMILY_CLASSES
        },
        "n_smooth": sum(m.smooth_tier for m in metas),
        "smooth_by_tier": dict(Counter(m.gams_tier for m in metas if m.smooth_tier)),
        "by_link": dict(Counter(m.link for m in metas)),
        "by_tag": dict(Counter(m.tag for m in metas if m.tag)),
    }


def n_params(form: str) -> int:
    """Number of *free* parameters (intercept included).

    For RCS-constrained forms the stored coefficient rows exceed this by 2:
    the K cubed-hinge coefficients obey the two natural-spline boundary
    constraints, so K cubes carry only K-2 degrees of freedom.
    """
    base = 1 + len(form_terms(form))
    return base - 2 if form in RCS_FORMS else base


def needs_t_bar(form: str) -> bool:
    return "T_bar" in required_inputs(form)


def max_lag_required(form: str) -> int:
    """Largest lag index referenced by any term in the form (0 if none)."""
    needed = 0
    for term in form_terms(form):
        if term in _LAG_DEPENDENCIES:
            needed = max(needed, _LAG_DEPENDENCIES[term])
    return needed


def _knot_index(term: str) -> int:
    """Knot index 1..12 — works for all ``T_above_k<i>...`` variants
    (parses the full digit run, so two-digit indices work)."""
    return int(re.match(r"\d+", term.split("k")[-1]).group())


def n_knots(form: str) -> int:
    """Distinct T-axis knots referenced (variants of the same index share)."""
    indices = {_knot_index(t) for t in form_terms(form) if t in KNOT_TERMS}
    return max(indices) if indices else 0


def default_knots(t: np.ndarray, n: int) -> list[float]:
    """Knots at equally-spaced interior quantiles of T."""
    if n == 0:
        return []
    qs = np.linspace(0.0, 1.0, n + 2)[1:-1]
    return [float(q) for q in np.quantile(t, qs)]


# ---------------------------------------------------------------------------
# Path-state recursions (Tier C inputs; GAMS one-liners in export docstring)
# ---------------------------------------------------------------------------

def running_mean(values: np.ndarray, window: int = 30) -> np.ndarray:
    """Trailing running mean with min_periods=1 (no NaN at the start)."""
    if values.ndim != 1:
        raise ValueError("running_mean expects a 1D array")
    out = np.empty_like(values, dtype=float)
    csum = np.cumsum(values, dtype=float)
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        if lo == 0:
            out[i] = csum[i] / (i + 1)
        else:
            out[i] = (csum[i] - csum[lo - 1]) / (i - lo + 1)
    return out


def ewma(values: np.ndarray, lam: float) -> np.ndarray:
    """EWMA_t = lam * EWMA_{t-1} + (1 - lam) * T_t, initialised at T_0."""
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    if len(values) == 0:
        return out
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = lam * out[i - 1] + (1.0 - lam) * values[i]
    return out


def running_max(values: np.ndarray) -> np.ndarray:
    """M_t = max(M_{t-1}, T_t), initialised at T_0."""
    return np.maximum.accumulate(np.asarray(values, dtype=float))


def cumulative_exceedance(values: np.ndarray, theta: float) -> np.ndarray:
    """CE_t = CE_{t-1} + max(0, T_t - theta), initialised at max(0, T_0 - theta).

    Accumulates from the first year of the evaluated trajectory (no
    historical carry-in) — the same convention the GAMS recursion uses.
    """
    return np.cumsum(np.maximum(0.0, np.asarray(values, dtype=float) - theta))


#: EWMA smoothing factors, keyed by input-column name.
EWMA_LAMBDAS: dict[str, float] = {
    "EWMA_30": 0.30,
    "EWMA_50": 0.50,
    "EWMA_80": 0.80,
    "EWMA_90": 0.90,
    "EWMA_95": 0.95,
    "EWMA_99": 0.99,
}

#: Gradient-volatility smoothing factors, keyed by input-column name.
VOL_LAMBDAS: dict[str, float] = {"TVOL_80": 0.80, "TVOL_95": 0.95}

#: Leaky-running-max decay factors, keyed by input-column name.
LMAX_MUS: dict[str, float] = {"LMAX_95": 0.95, "LMAX_99": 0.99}

#: Discount factor of the drawdown-memory state ``DDM_90``.
DDM_RHO: float = 0.90


def volatility_state(values: np.ndarray, lam: float) -> np.ndarray:
    """V_t = lam V_{t-1} + (1 - lam) (dT_t)^2, initialised at 0 (dT_0 = 0)."""
    values = np.asarray(values, dtype=float)
    out = np.zeros_like(values)
    for i in range(1, len(values)):
        d = values[i] - values[i - 1]
        out[i] = lam * out[i - 1] + (1.0 - lam) * d * d
    return out


def leaky_running_max(values: np.ndarray, mu: float) -> np.ndarray:
    """M_t = max(T_t, mu M_{t-1} + (1 - mu) T_t), initialised at T_0.

    A running max whose reference decays toward the current T at rate
    (1 - mu) per year instead of ratcheting forever like ``running_max``.
    """
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    if len(values) == 0:
        return out
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = max(values[i], mu * out[i - 1] + (1.0 - mu) * values[i])
    return out


def time_since_peak(values: np.ndarray) -> np.ndarray:
    """Years since the running max was last attained (0 at each new peak)."""
    values = np.asarray(values, dtype=float)
    runmax = running_max(values)
    out = np.zeros_like(values)
    for i in range(1, len(values)):
        out[i] = 0.0 if values[i] >= runmax[i] - 1e-12 else out[i - 1] + 1.0
    return out


def discounted_drawdown(values: np.ndarray, rho: float = DDM_RHO) -> np.ndarray:
    """D_t = rho D_{t-1} + (runmax - T)_t, initialised at drawdown_0 (= 0)."""
    values = np.asarray(values, dtype=float)
    dd = running_max(values) - values
    out = np.empty_like(values)
    if len(values) == 0:
        return out
    out[0] = dd[0]
    for i in range(1, len(values)):
        out[i] = rho * out[i - 1] + dd[i]
    return out


def soft_running_max(values: np.ndarray, s: float = SMAX_SCALE) -> np.ndarray:
    """Smooth (C^inf) causal running max, initialised at T_0:

    ``M_t = M_{t-1} + s * softplus((T_t - M_{t-1}) / s)``.

    ``M_t >= max(M_{t-1}, T_t)`` and exceeds it by at most ``s log 2`` (at a
    tie); far below the reference (``T << M``) it is flat. It replaces the
    kinked ``running_max`` in the smooth drawdown ``SDN = M - T`` (v1.3).
    """
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    if values.size == 0:
        return out
    out[0] = values[0]
    for i in range(1, values.size):
        prev = out[i - 1]
        out[i] = prev + s * np.logaddexp(0.0, (values[i] - prev) / s)
    return out


def rate_state(values: np.ndarray, lam: float) -> np.ndarray:
    """EWMA-smoothed gradient R_t = lam R_{t-1} + (1 - lam)(T_t - T_{t-1}),
    initialised at 0 (dT_0 = 0, as ``volatility_state``)."""
    values = np.asarray(values, dtype=float)
    out = np.zeros_like(values)
    for i in range(1, values.size):
        out[i] = lam * out[i - 1] + (1.0 - lam) * (values[i] - values[i - 1])
    return out


def _shift_one(values: np.ndarray) -> np.ndarray:
    """Series shifted back one step, first-value padded."""
    values = np.asarray(values, dtype=float)
    if len(values) <= 1:
        return values.copy()
    return np.concatenate(([values[0]], values[:-1]))


def path_state_columns(values: np.ndarray) -> dict[str, np.ndarray]:
    """Parameter-free state series for one (model, scenario) trajectory.

    ``T_win5``/``T_win10`` are the trailing means over the *previous* 5/10
    years (excluding the current one), i.e. the trailing-inclusive running
    mean shifted back one step. ``T_runmax_lag1`` is the running max at the
    previous year (for the drawdown-rate term ``dDDOWN``).

    Wave-3 states: ``CDD`` cumulative drawdown, ``CUP`` cumulative positive
    increments, ``TVOL_80/95`` gradient-volatility EWMAs, ``LMAX_95/99``
    leaky running maxima, ``TSP`` years since the last peak, and ``DDM_90``
    the discounted drawdown memory. All are parameter-free one-line
    recursions (GAMS equivalents in the export module docstring).

    v1.2: ``SDD`` is the 21-yr-smoothed drawdown
    (:func:`smoothed_drawdown_state`) -- parameter-free but *non-causal*.
    Callers should normally use :func:`build_path_state_features`, which
    applies the 1850-history convention.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {name: values.copy() for name in path_state_columns(np.zeros(1))}
    runmax = running_max(values)
    diffs = np.diff(values, prepend=values[:1])
    return {
        **{name: ewma(values, lam) for name, lam in EWMA_LAMBDAS.items()},
        "T_runmax": runmax,
        "T_runmax_lag1": _shift_one(runmax),
        "T_win5": _shift_one(running_mean(values, window=5)),
        "T_win10": _shift_one(running_mean(values, window=10)),
        "CDD": np.cumsum(runmax - values),
        "CUP": np.cumsum(np.maximum(0.0, diffs)),
        **{name: volatility_state(values, lam) for name, lam in VOL_LAMBDAS.items()},
        **{name: leaky_running_max(values, mu) for name, mu in LMAX_MUS.items()},
        "TSP": time_since_peak(values),
        "DDM_90": discounted_drawdown(values),
        "SDD": smoothed_drawdown_state(values),
        # v1.3 extended states (smooth causal recursions; opt-in forms only)
        "SMAX": soft_running_max(values),
        **{name: rate_state(values, lam) for name, lam in RATE_LAMBDAS.items()},
    }


def smoothed_drawdown_state(values: np.ndarray) -> np.ndarray:
    """``SDD`` input column: :func:`tyler.io.gts.smoothed_drawdown` (21-yr
    centred rolling mean, edge-shrunk; running max from the series' first
    year). Empty input -> empty output (the gts helper rejects it)."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values.copy()
    return smoothed_drawdown(values, DRAWDOWN_SMOOTH_WINDOW)


#: Lags materialised by :func:`build_path_state_features` (``T_lag<k>``).
STATE_LAGS: tuple[int, ...] = (1, 2, 3, 5, 10)


def _lag_first_padded(values: np.ndarray, k: int) -> np.ndarray:
    """Series lagged by ``k`` steps, padded with the series' FIRST value
    (the Python convention; the GAMS export mirrors it)."""
    values = np.asarray(values, dtype=float)
    if k == 0 or values.size == 0:
        return values.copy()
    if k >= values.size:
        return np.full_like(values, values[0])
    return np.concatenate((np.full(k, values[0]), values[:-k]))


def splice_history(
    gmt_years: np.ndarray,
    gmt_values: np.ndarray,
    history: tuple[np.ndarray, np.ndarray] | None = None,
    spinup: str = "none",
    spinup_start: int = GTS_FIRST_YEAR,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Prepend a GMT history to a trajectory; return ``(years, values, n_prefix)``.

    ``history`` is ``(years, values)`` (e.g. a model's 1850-2014 historical
    GMT). Only history years strictly before ``gmt_years[0]`` are used; a gap
    between the last history year and the trajectory start (e.g. history
    ending 2014, trajectory starting 2040) is bridged by **linear
    interpolation** between the two end points. Without a usable history,
    ``spinup="hold"`` prepends the trajectory's first value held constant from
    ``spinup_start`` (1850, the GTS start, so states have the same depth as in
    training); ``spinup="none"`` prepends nothing (states start at the
    trajectory's first year -- the pre-v1.2 deployment convention).

    ``n_prefix`` is the number of prepended years; the trajectory occupies
    ``[n_prefix:]`` of the returned arrays. Years must be consecutive.
    """
    years = np.asarray(gmt_years, dtype=np.int64)
    values = np.asarray(gmt_values, dtype=float)
    if years.size == 0:
        return years, values, 0
    if years.size > 1 and not np.all(np.diff(years) == 1):
        raise ValueError("gmt_years must be consecutive")
    start = int(years[0])
    prefix_years = np.zeros(0, dtype=np.int64)
    prefix_vals = np.zeros(0)
    if history is not None:
        h_years = np.asarray(history[0], dtype=np.int64)
        h_vals = np.asarray(history[1], dtype=float)
        keep = (h_years < start) & ~np.isnan(h_vals)
        h_years, h_vals = h_years[keep], h_vals[keep]
        if h_years.size:
            order = np.argsort(h_years)
            h_years, h_vals = h_years[order], h_vals[order]
            if not np.all(np.diff(h_years) == 1):
                raise ValueError("history years must be consecutive")
            last = int(h_years[-1])
            if last < start - 1:  # bridge the gap linearly
                gap = np.arange(last + 1, start, dtype=np.int64)
                frac = (gap - last) / float(start - last)
                bridge = h_vals[-1] + frac * (values[0] - h_vals[-1])
                h_years = np.concatenate((h_years, gap))
                h_vals = np.concatenate((h_vals, bridge))
            prefix_years, prefix_vals = h_years, h_vals
    if prefix_years.size == 0 and spinup == "hold" and start > spinup_start:
        prefix_years = np.arange(spinup_start, start, dtype=np.int64)
        prefix_vals = np.full(prefix_years.size, values[0])
    elif spinup not in ("none", "hold"):
        raise ValueError(f"spinup must be 'none' or 'hold', got {spinup!r}")
    return (
        np.concatenate((prefix_years, years)),
        np.concatenate((prefix_vals, values)),
        int(prefix_years.size),
    )


def build_path_state_features(
    gmt_years: np.ndarray,
    gmt_values: np.ndarray,
    history: tuple[np.ndarray, np.ndarray] | None = None,
    *,
    t_bar_window: int = 30,
    ce_thetas: dict[str, float] | None = None,
    spinup: str = "none",
) -> dict[str, np.ndarray]:
    """Every input column of the library for one GMT trajectory, one convention.

    **Single source of truth** for path-state features, shared by the data
    layer (:mod:`tyler.surrogate.data_sources`), the fitter (cumulative
    exceedance), the surrogate emulation method and the export's
    initial states. The trajectory is first spliced onto ``history`` (see
    :func:`splice_history`; the training convention is the model's
    historical GMT from 1850, so a deployment trajectory starting in 2015
    gets exactly the same states as the training rows of the same path);
    then every recursion runs over the spliced series and the result is
    cut back to the trajectory's own years.

    Returns ``T``, ``T_bar`` (trailing ``t_bar_window`` mean, min_periods=1),
    ``T_lag{1,2,3,5,10}`` (first-value padded), every column of
    :func:`path_state_columns`, and -- when ``ce_thetas`` maps ``CE_q..``
    names to thresholds -- the cumulative-exceedance columns accumulated over
    the same spliced series. ``gmt_values`` must be NaN-free and the years
    consecutive (split at gaps first).
    """
    years, full, n_prefix = splice_history(gmt_years, gmt_values, history, spinup)
    if np.isnan(full).any():
        raise ValueError("build_path_state_features: NaN in the spliced series")
    out: dict[str, np.ndarray] = {
        "T": full,
        "T_bar": running_mean(full, window=int(t_bar_window)) if full.size else full.copy(),
        **{f"T_lag{k}": _lag_first_padded(full, k) for k in STATE_LAGS},
        **path_state_columns(full),
    }
    for name, theta in (ce_thetas or {}).items():
        out[name] = cumulative_exceedance(full, float(theta))
    return {name: col[n_prefix:] for name, col in out.items()}


def _runmax_argmax(values: np.ndarray) -> np.ndarray:
    """Index of the (first) maximiser of ``values[:s+1]`` for every ``s``."""
    out = np.zeros(values.size, dtype=np.int64)
    best = 0
    for i in range(1, values.size):
        if values[i] > values[best]:
            best = i
        out[i] = best
    return out


def path_state_tangents(
    gmt_years: np.ndarray,
    gmt_values: np.ndarray,
    at_year: int,
    history: tuple[np.ndarray, np.ndarray] | None = None,
    *,
    t_bar_window: int = 30,
    ce_thetas: dict[str, float] | None = None,
    spinup: str = "none",
    fd_eps: float = 1e-4,
) -> dict[str, np.ndarray]:
    """Forward-mode tangents ``d x_s / d T_{at_year}`` of every input column.

    Same splice / recursion convention as :func:`build_path_state_features`
    (1850 history, first-value padding), differentiated **analytically**
    along the path: linear states (lags, ``T_bar``, EWMAs, window means) are
    their own operator applied to the unit impulse; running max follows its
    arg-max; ``CE``, ``CDD``, ``CUP``, ``TVOL``, ``LMAX`` and ``DDM`` use their
    tangent recursions; ``TSP`` (piecewise constant) has zero tangent. Only
    the non-causal ``SDD`` state is differentiated by a central difference
    (``fd_eps``). Hinge / max kinks take the one-sided branch of the base
    path (ties are measure-zero). Returns columns cut to ``gmt_years``.
    """
    years, full, n_prefix = splice_history(gmt_years, gmt_values, history, spinup)
    pos = np.flatnonzero(years == int(at_year))
    if pos.size != 1 or pos[0] < n_prefix:
        raise ValueError(f"at_year {at_year} is not a trajectory year")
    p = int(pos[0])
    n = full.size
    e = np.zeros(n)
    e[p] = 1.0

    # running max and its tangent
    arg = _runmax_argmax(full)
    d_rm = (arg == p).astype(float)
    d_T = e
    diffs = np.diff(full, prepend=full[:1])
    d_diff = np.diff(e, prepend=e[:1])
    d_diff[0] = 0.0

    out: dict[str, np.ndarray] = {
        "T": d_T,
        "T_bar": running_mean(e, window=int(t_bar_window)),
        **{f"T_lag{k}": _lag_first_padded(e, k) for k in STATE_LAGS},
        **{name: ewma(e, lam) for name, lam in EWMA_LAMBDAS.items()},
        "T_runmax": d_rm,
        "T_runmax_lag1": _shift_one(d_rm),
        "T_win5": _shift_one(running_mean(e, window=5)),
        "T_win10": _shift_one(running_mean(e, window=10)),
        "CDD": np.cumsum(d_rm - e),
        "CUP": np.cumsum((diffs > 0.0) * d_diff),
        "TSP": np.zeros(n),
    }
    for name, lam in VOL_LAMBDAS.items():
        dv = np.zeros(n)
        for i in range(1, n):
            dv[i] = lam * dv[i - 1] + (1.0 - lam) * 2.0 * diffs[i] * d_diff[i]
        out[name] = dv
    for name, mu in LMAX_MUS.items():
        m = leaky_running_max(full, mu)
        dm = np.zeros(n)
        dm[0] = e[0]
        for i in range(1, n):
            other = mu * m[i - 1] + (1.0 - mu) * full[i]
            if full[i] > other:
                dm[i] = e[i]
            else:
                dm[i] = mu * dm[i - 1] + (1.0 - mu) * e[i]
        out[name] = dm
    d_dd = d_rm - e
    dd_mem = np.zeros(n)
    dd_mem[0] = d_dd[0]
    for i in range(1, n):
        dd_mem[i] = DDM_RHO * dd_mem[i - 1] + d_dd[i]
    out["DDM_90"] = dd_mem
    up, dn = full.copy(), full.copy()
    up[p] += fd_eps
    dn[p] -= fd_eps
    out["SDD"] = (
        smoothed_drawdown_state(up) - smoothed_drawdown_state(dn)
    ) / (2.0 * fd_eps)
    for name, theta in (ce_thetas or {}).items():
        out[name] = np.cumsum(e * float(full[p] > float(theta)))
    # v1.3 extended states
    for name, lam in RATE_LAMBDAS.items():
        dr = np.zeros(n)
        for i in range(1, n):
            dr[i] = lam * dr[i - 1] + (1.0 - lam) * d_diff[i]
        out[name] = dr
    sm = soft_running_max(full)
    dsm = np.zeros(n)
    dsm[0] = e[0]
    for i in range(1, n):
        g = _stable_sigmoid(np.array([(full[i] - sm[i - 1]) / SMAX_SCALE]))[0]
        dsm[i] = dsm[i - 1] + g * (e[i] - dsm[i - 1])
    out["SMAX"] = dsm
    return {name: col[n_prefix:] for name, col in out.items()}


# ---------------------------------------------------------------------------
# Frozen constants (knots / centers / scales) from training-T statistics
# ---------------------------------------------------------------------------

def chebyshev_t(x: np.ndarray, k: int) -> np.ndarray:
    """Chebyshev polynomial of the first kind T_k(x) by recurrence.

    Plain polynomial evaluation — valid (and polynomially growing) for
    |x| > 1, unlike the cos/arccos form.
    """
    x = np.asarray(x, dtype=float)
    if k == 0:
        return np.ones_like(x)
    prev, cur = np.ones_like(x), x.copy()
    for _ in range(k - 1):
        prev, cur = cur, 2.0 * x * cur - prev
    return cur


def chebyshev_u(x: np.ndarray, k: int) -> np.ndarray:
    """Chebyshev polynomial of the second kind U_k(x) (for dT_k = k U_{k-1})."""
    x = np.asarray(x, dtype=float)
    if k < 0:
        return np.zeros_like(x)
    if k == 0:
        return np.ones_like(x)
    prev, cur = np.ones_like(x), 2.0 * x
    for _ in range(k - 1):
        prev, cur = cur, 2.0 * x * cur - prev
    return cur


def _stable_sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _quantile_centers_and_spacing(
    t: np.ndarray, m: int, t_std: float
) -> tuple[list[float], float]:
    centers = default_knots(t, m)
    if m > 1:
        spacing = (centers[-1] - centers[0]) / (m - 1)
    else:
        spacing = t_std
    if spacing <= 0:
        spacing = t_std if t_std > 0 else 1.0
    return centers, spacing


def compute_form_constants(
    form: str,
    inputs: dict[str, np.ndarray],
    path_constants: dict[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Frozen nonlinear constants for ``form`` from training statistics.

    Returns ``(knots, scales)``: per-term dicts of the primary constant
    (knot / center / threshold, stored in the ``knot`` column) and the
    secondary constant (scale / width / second knot, ``scale`` column).

    ``path_constants`` overrides the group-level frozen constants of the
    CE thresholds and drawdown-hinge deltas (needed so cross-validation
    folds reuse the constants the precomputed input series were built with).
    """
    t = np.asarray(inputs["T"], dtype=float)
    terms = form_terms(form)
    knots: dict[str, float] = {}
    scales: dict[str, float] = {}
    path_constants = path_constants or {}

    nk = n_knots(form)
    if nk:
        ks = default_knots(t, nk)
        for term in terms:
            if term in KNOT_TERMS:
                knots[term] = ks[_knot_index(term) - 1]

    t_mean = float(t.mean())
    t_std = float(t.std())
    if t_std <= 0:
        t_std = 1.0

    for group, terms_of, with_scale in (
        ("rbf", RBF_TERMS, True),
        ("lor", LOR_TERMS, True),
        ("sig", SIG_TERMS, True),
        ("sp", SP_TERMS, True),
        ("isp", ISP_TERMS, True),
        ("gomp", GOMP_TERMS, True),
        ("prb", PROBIT_TERMS, True),
        ("rick", RICKER_TERMS, True),
        ("mm", MM_TERMS, True),
        ("ht", HT_TERMS, True),
        ("sqh", SQRTH_TERMS, False),
    ):
        used = [x for x in terms if x in terms_of]
        if used:
            centers, spacing = _quantile_centers_and_spacing(t, len(used), t_std)
            for x in used:
                j = int(x.split("_")[-1])
                knots[x] = centers[j - 1]
                if with_scale:
                    scales[x] = spacing

    # Bent cables: quantile centers, half-spacing transition width.
    bcab_used = [x for x in terms if x in BCAB_TERMS]
    if bcab_used:
        centers, spacing = _quantile_centers_and_spacing(t, len(bcab_used), t_std)
        for x in bcab_used:
            j = int(x.split("_")[-1])
            knots[x] = centers[j - 1]
            scales[x] = 0.5 * spacing

    # Smooth boxcars: edges partition the training range at quantiles;
    # knot = left edge a, scale = right edge b (width s = (b - a)/4 is a
    # fixed convention, not stored).
    box_used = [x for x in terms if x in BOX_TERMS]
    if box_used:
        m = len(box_used)
        edges = [float(v) for v in np.quantile(t, np.linspace(0.0, 1.0, m + 1))]
        for i in range(1, len(edges)):
            if edges[i] <= edges[i - 1]:
                edges[i] = edges[i - 1] + t_std
        for x in box_used:
            j = int(x.split("_")[-1])
            knots[x] = edges[j - 1]
            scales[x] = edges[j]

    # Ratchet hinges on the running max: knots at quantiles of the
    # training running-max values (same convention as the TP tensor,
    # which freezes its T_bar edge from the input column directly).
    rm_used = [x for x in terms if x in RUNMAX_KNOT_TERMS]
    if rm_used:
        rm = np.asarray(_require(inputs, "T_runmax"), dtype=float)
        max_idx = max(int(x.rsplit("m", 1)[-1]) for x in rm_used)
        ks = default_knots(rm, max_idx)
        for x in rm_used:
            knots[x] = ks[int(x.rsplit("m", 1)[-1]) - 1]

    # Cumulative-drawdown hinges: thresholds at quantiles of the positive
    # training CDD values (fallback deltas when the training paths carry
    # almost no drawdown debt).
    cdd_used = [x for x in terms if x in CDD_KNOT_TERMS]
    if cdd_used:
        cdd_knots = default_cdd_knots(inputs)
        for x in cdd_used:
            knots[x] = cdd_knots[x]

    # Smoothed-drawdown hinges: deltas at quantiles of the positive training
    # SDD values (fallback deltas when the training paths never cool).
    sdd_used = [x for x in terms if x in SDD_KNOT_TERMS]
    if sdd_used:
        sdd_knots = default_sdd_knots(inputs)
        for x in sdd_used:
            knots[x] = float(path_constants.get(x, sdd_knots[x]))

    # Asymmetric half-Gaussian pairs: agl_j / agr_j share the center c_j.
    ag_idx = sorted(
        {int(x.split("_")[-1]) for x in terms if x in AGL_TERMS or x in AGR_TERMS}
    )
    if ag_idx:
        centers, spacing = _quantile_centers_and_spacing(t, len(ag_idx), t_std)
        for rank, j in enumerate(ag_idx):
            for name in (f"agl_{j}", f"agr_{j}"):
                if name in terms:
                    knots[name] = centers[rank]
                    scales[name] = spacing

    # Multi-scale logistic ladder: quantile centers, geometric widths.
    sigw_used = [x for x in terms if x in SIGW_TERMS]
    if sigw_used:
        centers, _ = _quantile_centers_and_spacing(t, len(sigw_used), t_std)
        for x in sigw_used:
            j = int(x.split("_")[-1])
            knots[x] = centers[j - 1]
            scales[x] = t_std / (2.0 ** (j - 1))

    fourier_used = [x for x in terms if x in FOURIER_TERMS]
    if fourier_used:
        a = float(t.min())
        b = float(t.max() - t.min())
        if b <= 0:
            b = 1.0
        for x in fourier_used:
            j = int(x[-1])
            knots[x] = a
            scales[x] = b / j

    for x in terms:
        if x in CENTERED_DEGREE:
            knots[x] = t_mean
        elif x in CHEB_DEGREE:
            a = float(t.min())
            b = float(t.max() - t.min())
            knots[x] = a
            scales[x] = b if b > 0 else 1.0
        elif x in ("exp_pos", "exp_neg"):
            knots[x] = t_mean
            scales[x] = t_std
        elif x == "exp_pos_w":
            knots[x] = t_mean
            scales[x] = 2.0 * t_std
        elif x in ("sigT*dT", "sigT*dT_neg"):
            knots[x] = float(np.quantile(t, 0.5))
            scales[x] = t_std
        elif x in CE_TERMS:
            knots[x] = float(
                path_constants.get(x, np.quantile(t, CE_QUANTILES[x]))
            )
        elif x in DRAWDOWN_KNOT_TERMS:
            if x in path_constants:
                knots[x] = float(path_constants[x])
            else:
                knots[x] = default_drawdown_knots(inputs)[x]
        elif x in TP_TERMS:
            tb = np.asarray(_require(inputs, "T_bar"), dtype=float)
            i, j = int(x[3]), int(x[4])
            knots[x] = default_knots(t, 2)[i - 1]
            scales[x] = default_knots(tb, 2)[j - 1]
        elif x in TD_TERMS:
            # knot = T-hinge threshold; scale = drawdown-hinge delta
            # (shallow delta for j=1, deep delta for j=2).
            i, j = int(x[3]), int(x[4])
            knots[x] = default_knots(t, 2)[i - 1]
            dd = {
                k: float(path_constants[k])
                for k in DRAWDOWN_KNOT_TERMS
                if k in path_constants
            } or default_drawdown_knots(inputs)
            scales[x] = dd["D_above_d1"] if j == 1 else dd["D_above_d3"]

    if _EXT_TERM_SET.intersection(terms):
        _ext_constants(terms, inputs, knots, scales)
    return knots, scales


#: Positive-drawdown quantiles defining the four drawdown-hinge deltas.
DRAWDOWN_DELTA_QUANTILES: tuple[float, ...] = (0.25, 0.50, 0.75, 0.90)
#: Fallback deltas (degC) when training has < 10 positive-drawdown years.
_DRAWDOWN_DELTA_FALLBACK: tuple[float, ...] = (0.05, 0.15, 0.30, 0.50)


def default_drawdown_knots(inputs: dict[str, np.ndarray]) -> dict[str, float]:
    """Drawdown-hinge deltas at quantiles of the positive training drawdowns.

    Falls back to fixed small deltas when the training trajectories contain
    fewer than 10 positive-drawdown years. Deltas are strictly increasing.
    """
    d = np.asarray(_require(inputs, "T_runmax"), dtype=float) - np.asarray(
        inputs["T"], dtype=float
    )
    pos = d[d > 1e-9]
    if pos.size >= 10:
        deltas = [float(v) for v in np.quantile(pos, DRAWDOWN_DELTA_QUANTILES)]
    else:
        deltas = list(_DRAWDOWN_DELTA_FALLBACK)
    for i in range(1, len(deltas)):
        if deltas[i] <= deltas[i - 1]:
            deltas[i] = deltas[i - 1] + 0.05
    return dict(zip(DRAWDOWN_KNOT_TERMS, deltas))


#: Positive-CDD quantiles defining the two cumulative-drawdown thresholds.
CDD_KNOT_QUANTILES: tuple[float, ...] = (0.50, 0.90)
#: Fallback thresholds (degC-years) with < 10 positive-CDD training years.
_CDD_KNOT_FALLBACK: tuple[float, ...] = (0.5, 2.0)


def default_cdd_knots(inputs: dict[str, np.ndarray]) -> dict[str, float]:
    """CDD-hinge thresholds at quantiles of the positive training CDD.

    Falls back to fixed thresholds when the training trajectories carry
    fewer than 10 positive-CDD years. Thresholds are strictly increasing.
    """
    cdd = np.asarray(_require(inputs, "CDD"), dtype=float)
    pos = cdd[cdd > 1e-9]
    if pos.size >= 10:
        deltas = [float(v) for v in np.quantile(pos, CDD_KNOT_QUANTILES)]
    else:
        deltas = list(_CDD_KNOT_FALLBACK)
    for i in range(1, len(deltas)):
        if deltas[i] <= deltas[i - 1]:
            deltas[i] = deltas[i - 1] + 0.05
    return dict(zip(CDD_KNOT_TERMS, deltas))


#: Positive-SDD quantiles defining the two smoothed-drawdown hinge deltas.
SDD_KNOT_QUANTILES: tuple[float, ...] = (0.50, 0.90)
#: Fallback deltas (degC) with < 10 positive-SDD training years.
_SDD_KNOT_FALLBACK: tuple[float, ...] = (0.05, 0.20)


def default_sdd_knots(inputs: dict[str, np.ndarray]) -> dict[str, float]:
    """Smoothed-drawdown hinge deltas at quantiles of the positive training SDD."""
    sdd = np.asarray(_require(inputs, "SDD"), dtype=float)
    pos = sdd[sdd > 1e-9]
    if pos.size >= 10:
        deltas = [float(v) for v in np.quantile(pos, SDD_KNOT_QUANTILES)]
    else:
        deltas = list(_SDD_KNOT_FALLBACK)
    for i in range(1, len(deltas)):
        if deltas[i] <= deltas[i - 1]:
            deltas[i] = deltas[i - 1] + 0.05
    return dict(zip(SDD_KNOT_TERMS, deltas))


# ---------------------------------------------------------------------------
# Basis columns
# ---------------------------------------------------------------------------

_KNOT_SUFFIXES = ("", "^2", "^3", "*T_bar", "*dT", "*dT_pos", "*dT_neg")


def _lookup_knot(term: str, knots: dict[str, float] | None) -> float:
    """Per-term knot lookup, with cross-variant fallback for T-axis knots
    (a knot stored under ``T_above_k1`` also serves ``T_above_k1^2`` etc.)."""
    if knots is None:
        raise ValueError(f"Term {term!r} requires a knot but none were provided")
    if term in knots:
        return float(knots[term])
    if term in KNOT_TERMS:
        idx = _knot_index(term)
        for suffix in _KNOT_SUFFIXES:
            alt = f"T_above_k{idx}{suffix}"
            if alt in knots:
                return float(knots[alt])
    raise ValueError(f"No knot value provided for term {term!r}")


def _lookup_scale(term: str, scales: dict[str, float] | None) -> float:
    if scales is None or term not in scales:
        raise ValueError(f"No scale value provided for term {term!r}")
    return float(scales[term])


def _require(inputs: dict[str, np.ndarray], key: str) -> np.ndarray:
    if key not in inputs or inputs[key] is None:
        raise ValueError(f"Input {key!r} required but not provided")
    return inputs[key]


def _basis_column(
    term: str,
    inputs: dict[str, np.ndarray],
    knots: dict[str, float] | None = None,
    scales: dict[str, float] | None = None,
) -> np.ndarray:
    T = inputs["T"]
    if term in _EXT_TERM_SET:
        return _ext_basis_column(term, inputs, knots, scales)
    # -- memoryless polynomial / centered / Chebyshev --------------------------
    if term in POLY_DEGREE:
        return T ** POLY_DEGREE[term]
    if term in CENTERED_DEGREE:
        return (T - _lookup_knot(term, knots)) ** CENTERED_DEGREE[term]
    if term in CHEB_DEGREE:
        x = 2.0 * (T - _lookup_knot(term, knots)) / _lookup_scale(term, scales) - 1.0
        return chebyshev_t(x, CHEB_DEGREE[term])
    # -- memoryless flexible --------------------------------------------------
    if term == "logT":
        return np.log(np.maximum(T, LOG_FLOOR))
    if term == "T*logT":
        return T * np.log(np.maximum(T, LOG_FLOOR))
    if term in ("exp_pos", "exp_pos_w"):
        return np.exp((T - _lookup_knot(term, knots)) / _lookup_scale(term, scales))
    if term == "exp_neg":
        return np.exp(-(T - _lookup_knot(term, knots)) / _lookup_scale(term, scales))
    if term in RBF_TERMS:
        z = (T - _lookup_knot(term, knots)) / _lookup_scale(term, scales)
        return np.exp(-0.5 * z * z)
    if term in LOR_TERMS:
        z = (T - _lookup_knot(term, knots)) / _lookup_scale(term, scales)
        return 1.0 / (1.0 + z * z)
    if term in AGL_TERMS:
        z = np.maximum(0.0, _lookup_knot(term, knots) - T) / _lookup_scale(term, scales)
        return np.exp(-0.5 * z * z)
    if term in AGR_TERMS:
        z = np.maximum(0.0, T - _lookup_knot(term, knots)) / _lookup_scale(term, scales)
        return np.exp(-0.5 * z * z)
    if term in SIG_TERMS or term in SIGW_TERMS:
        z = (T - _lookup_knot(term, knots)) / _lookup_scale(term, scales)
        return _stable_sigmoid(z)
    if term in SP_TERMS:
        s = _lookup_scale(term, scales)
        return s * np.logaddexp(0.0, (T - _lookup_knot(term, knots)) / s)
    if term in ISP_TERMS:
        ramp = (T - _lookup_knot(term, knots)) / _lookup_scale(term, scales)
        return np.clip(ramp, 0.0, 1.0)
    if term in FOURIER_TERMS:
        arg = np.pi * (T - _lookup_knot(term, knots)) / _lookup_scale(term, scales)
        return np.sin(arg) if "sin" in term else np.cos(arg)
    if term in GOMP_TERMS:
        z = (T - _lookup_knot(term, knots)) / _lookup_scale(term, scales)
        # exp(-z) clipped far in the saturated-zero regime: overflow-free.
        return np.exp(-np.exp(np.minimum(-z, 50.0)))
    if term in PROBIT_TERMS:
        z = (T - _lookup_knot(term, knots)) / _lookup_scale(term, scales)
        return _normal_cdf(z)
    if term in RICKER_TERMS:
        z = (T - _lookup_knot(term, knots)) / _lookup_scale(term, scales)
        return (1.0 - z * z) * np.exp(-0.5 * z * z)
    if term in SQRTH_TERMS:
        return np.sqrt(np.maximum(0.0, T - _lookup_knot(term, knots)))
    if term in MM_TERMS:
        x = np.maximum(0.0, (T - _lookup_knot(term, knots)) / _lookup_scale(term, scales))
        return x / (1.0 + x)
    if term in HT_TERMS:
        x = np.maximum(0.0, (T - _lookup_knot(term, knots)) / _lookup_scale(term, scales))
        return x / (1.0 + x * x)
    if term in BCAB_TERMS:
        u = T - _lookup_knot(term, knots)
        w = _lookup_scale(term, scales)
        return np.square(np.clip(u + w, 0.0, 2.0 * w)) / (4.0 * w) + np.maximum(
            0.0, u - w
        )
    if term in BOX_TERMS:
        a = _lookup_knot(term, knots)
        b = _lookup_scale(term, scales)
        s = (b - a) / 4.0
        return _stable_sigmoid((T - a) / s) * (1.0 - _stable_sigmoid((T - b) / s))
    # -- adaptation (T_bar) ----------------------------------------------------
    if term == "T_bar":
        return _require(inputs, "T_bar")
    if term == "T_bar^2":
        return _require(inputs, "T_bar") ** 2
    if term == "T*T_bar":
        return T * _require(inputs, "T_bar")
    if term == "T*T_bar^2":
        return T * _require(inputs, "T_bar") ** 2
    if term == "T^2*T_bar":
        return (T ** 2) * _require(inputs, "T_bar")
    if term == "T^3*T_bar":
        return (T ** 3) * _require(inputs, "T_bar")
    if term == "T^4*T_bar":
        return (T ** 4) * _require(inputs, "T_bar")
    if term == "dep_pos":
        return np.maximum(0.0, T - _require(inputs, "T_bar"))
    if term == "dep_neg":
        return np.maximum(0.0, _require(inputs, "T_bar") - T)
    if term == "T*dep_pos":
        return T * np.maximum(0.0, T - _require(inputs, "T_bar"))
    if term == "T*dep_neg":
        return T * np.maximum(0.0, _require(inputs, "T_bar") - T)
    # -- lags -------------------------------------------------------------------
    if term in ("T_lag1", "T_lag2", "T_lag3", "T_lag5", "T_lag10"):
        return _require(inputs, term)
    if term == "dT":
        return T - _require(inputs, "T_lag1")
    if term == "dT_lag1":
        return _require(inputs, "T_lag1") - _require(inputs, "T_lag2")
    if term == "d2T":
        return T - 2.0 * _require(inputs, "T_lag1") + _require(inputs, "T_lag2")
    if term == "dT_pos":
        return np.maximum(0.0, T - _require(inputs, "T_lag1"))
    if term == "dT_neg":
        return np.maximum(0.0, _require(inputs, "T_lag1") - T)
    if term == "dT3_pos":
        return np.maximum(0.0, T - _require(inputs, "T_lag3"))
    if term == "dT3_neg":
        return np.maximum(0.0, _require(inputs, "T_lag3") - T)
    if term == "dT5_pos":
        return np.maximum(0.0, T - _require(inputs, "T_lag5"))
    if term == "dT5_neg":
        return np.maximum(0.0, _require(inputs, "T_lag5") - T)
    if term == "dT10_pos":
        return np.maximum(0.0, T - _require(inputs, "T_lag10"))
    if term == "dT10_neg":
        return np.maximum(0.0, _require(inputs, "T_lag10") - T)
    if term == "T*T_lag1":
        return T * _require(inputs, "T_lag1")
    if term == "T_lag1^2":
        return _require(inputs, "T_lag1") ** 2
    if term == "T*dT":
        return T * (T - _require(inputs, "T_lag1"))
    if term == "dT^2":
        return (T - _require(inputs, "T_lag1")) ** 2
    if term == "sigT*dT":
        gate = _stable_sigmoid(
            (T - _lookup_knot(term, knots)) / _lookup_scale(term, scales)
        )
        return gate * (T - _require(inputs, "T_lag1"))
    if term == "sigT*dT_neg":
        gate = _stable_sigmoid(
            (T - _lookup_knot(term, knots)) / _lookup_scale(term, scales)
        )
        return gate * np.maximum(0.0, _require(inputs, "T_lag1") - T)
    if term == "dT*T_bar":
        return (T - _require(inputs, "T_lag1")) * _require(inputs, "T_bar")
    # -- memory states -----------------------------------------------------------
    if term in EWMA_LEVEL_TERMS or term in CE_TERMS or term in WINDOW_LEVEL_TERMS:
        return _require(inputs, term)
    if term in EWMA_DEP_TERMS:
        state = _require(inputs, "EWMA_" + term[3:5])
        return (
            np.maximum(0.0, T - state)
            if term.endswith("_pos")
            else np.maximum(0.0, state - T)
        )
    if term == "T*EWMA_80":
        return T * _require(inputs, "EWMA_80")
    if term in WINDOW_DEP_TERMS:
        state = _require(inputs, "T_win" + term[3:].split("_")[0])
        return (
            np.maximum(0.0, T - state)
            if term.endswith("_pos")
            else np.maximum(0.0, state - T)
        )
    if term == "DDOWN":
        return _require(inputs, "T_runmax") - T
    if term == "T*DDOWN":
        return T * (_require(inputs, "T_runmax") - T)
    if term == "DDOWN^2":
        return (_require(inputs, "T_runmax") - T) ** 2
    if term == "dDDOWN":
        d_now = _require(inputs, "T_runmax") - T
        d_prev = _require(inputs, "T_runmax_lag1") - _require(inputs, "T_lag1")
        return d_now - d_prev
    if term == "DDOWN*dT":
        return (_require(inputs, "T_runmax") - T) * (T - _require(inputs, "T_lag1"))
    if term in DRAWDOWN_KNOT_TERMS:
        d = _require(inputs, "T_runmax") - T
        return np.maximum(0.0, d - _lookup_knot(term, knots))
    if term == "T*CE_q50":
        return T * _require(inputs, "CE_q50")
    if term in ("CDD", "CUP", "TVOL_80", "TVOL_95", "TSP", "DDM_90"):
        return _require(inputs, term)
    if term == "T*CDD":
        return T * _require(inputs, "CDD")
    if term in CDD_KNOT_TERMS:
        return np.maximum(0.0, _require(inputs, "CDD") - _lookup_knot(term, knots))
    if term == "T*CUP":
        return T * _require(inputs, "CUP")
    if term == "sqrtV_80":
        return np.sqrt(np.maximum(0.0, _require(inputs, "TVOL_80")))
    if term == "T*TVOL_80":
        return T * _require(inputs, "TVOL_80")
    if term == "LDD_95":
        return _require(inputs, "LMAX_95") - T
    if term == "LDD_99":
        return _require(inputs, "LMAX_99") - T
    if term == "T*LDD_95":
        return T * (_require(inputs, "LMAX_95") - T)
    if term in RUNMAX_KNOT_TERMS:
        return np.maximum(
            0.0, _require(inputs, "T_runmax") - _lookup_knot(term, knots)
        )
    if term == "dep_pos*DDOWN":
        return np.maximum(0.0, T - _require(inputs, "T_bar")) * (
            _require(inputs, "T_runmax") - T
        )
    if term == "SDDOWN":
        return _require(inputs, "SDD")
    if term == "T*SDDOWN":
        return T * _require(inputs, "SDD")
    if term in SDD_KNOT_TERMS:
        return np.maximum(0.0, _require(inputs, "SDD") - _lookup_knot(term, knots))
    # -- tensor hinges -------------------------------------------------------------
    if term in TP_TERMS:
        k = _lookup_knot(term, knots)
        m = _lookup_scale(term, scales)
        return np.maximum(0.0, T - k) * np.maximum(0.0, _require(inputs, "T_bar") - m)
    if term in TD_TERMS:
        k = _lookup_knot(term, knots)
        dlt = _lookup_scale(term, scales)
        d = _require(inputs, "T_runmax") - T
        return np.maximum(0.0, T - k) * np.maximum(0.0, d - dlt)
    # -- T-axis knot hinges ----------------------------------------------------------
    if term in KNOT_TERMS:
        hinge = np.maximum(0.0, T - _lookup_knot(term, knots))
        if term.endswith("^2"):
            return hinge ** 2
        if term.endswith("^3"):
            return hinge ** 3
        if term.endswith("*T_bar"):
            return hinge * _require(inputs, "T_bar")
        if term.endswith("*dT_pos"):
            return hinge * np.maximum(0.0, T - _require(inputs, "T_lag1"))
        if term.endswith("*dT_neg"):
            return hinge * np.maximum(0.0, _require(inputs, "T_lag1") - T)
        if term.endswith("*dT"):
            return hinge * (T - _require(inputs, "T_lag1"))
        return hinge
    raise ValueError(f"Unknown term: {term!r}")


def _as_term_knots(
    terms: Iterable[str], knots: list[float] | dict[str, float] | None
) -> dict[str, float] | None:
    """Accept a positional knot list (legacy API) or a per-term dict."""
    if knots is None or isinstance(knots, dict):
        return knots
    return {
        term: float(knots[_knot_index(term) - 1])
        for term in terms
        if term in KNOT_TERMS and _knot_index(term) - 1 < len(knots)
    }


def design_matrix(
    form: str,
    inputs: dict[str, np.ndarray],
    knots: list[float] | dict[str, float] | None = None,
    scales: dict[str, float] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return ``(X, term_names)`` for the given form. Intercept is NOT included.

    ``knots`` may be a positional list (T-axis quantile knots, legacy API)
    or a per-term dict as produced by :func:`compute_form_constants`. Note
    that for RCS forms this returns the *storage* basis (raw cubed hinges);
    the natural-spline-constrained fitting basis is :func:`rcs_fit_design`.
    """
    terms = form_terms(form)
    knot_dict = _as_term_knots(terms, knots)
    cols = [_basis_column(term, inputs, knot_dict, scales) for term in terms]
    n = len(inputs["T"])
    return np.column_stack(cols) if cols else np.zeros((n, 0)), terms


def evaluate(
    coefs: dict[str, float],
    inputs: dict[str, np.ndarray | float],
    knots: dict[str, float] | None = None,
    scales: dict[str, float] | None = None,
) -> np.ndarray:
    """Evaluate y_hat from a coefficient dict.

    Missing terms in ``coefs`` are treated as zero. ``knots`` and ``scales``
    map term names to their frozen constants (variants of the same T-axis
    knot index share a value; see ``_lookup_knot``).
    """
    arr_inputs: dict[str, np.ndarray] = {
        k: np.atleast_1d(np.asarray(v, dtype=float))
        for k, v in inputs.items()
        if v is not None
    }
    T = arr_inputs["T"]
    y = np.full_like(T, float(coefs.get("intercept", 0.0)))
    for term, coef in coefs.items():
        if term == "intercept" or coef == 0.0:
            continue
        y = y + float(coef) * _basis_column(term, arr_inputs, knots, scales)
    return y


# ---------------------------------------------------------------------------
# Restricted (natural) cubic splines — Harrell basis
# ---------------------------------------------------------------------------

def rcs_cube_terms(form: str) -> tuple[str, ...]:
    return tuple(t for t in form_terms(form) if t in CUBED_KNOT_TERMS)


def rcs_nonlinear_columns(t: np.ndarray, knots: list[float]) -> list[np.ndarray]:
    """The K-2 nonlinear Harrell basis functions for knots k_1 < ... < k_K::

        C_j(T) = (T-k_j)+^3 - (T-k_{K-1})+^3 (k_K-k_j)/(k_K-k_{K-1})
                            + (T-k_K)+^3   (k_{K-1}-k_j)/(k_K-k_{K-1})

    Each C_j is linear beyond the boundary knots, so intercept + T + the
    C_j span the natural cubic splines on the knot set.
    """
    k = np.asarray(knots, dtype=float)
    if len(k) < 3:
        raise ValueError("RCS basis needs at least 3 knots")
    if not np.all(np.diff(k) > 0):
        raise ValueError("RCS knots must be strictly increasing")
    d = k[-1] - k[-2]
    cols = []
    for j in range(len(k) - 2):
        cols.append(
            np.maximum(0.0, t - k[j]) ** 3
            - np.maximum(0.0, t - k[-2]) ** 3 * (k[-1] - k[j]) / d
            + np.maximum(0.0, t - k[-1]) ** 3 * (k[-2] - k[j]) / d
        )
    return cols


def rcs_expand_gamma(gamma: np.ndarray, knots: list[float]) -> list[float]:
    """Map the K-2 Harrell coefficients to K cubed-hinge coefficients.

    The result satisfies the natural-spline conditions sum(c) = 0 and
    sum(c * k) = 0 exactly, so the stored form is linear beyond the
    boundary knots by construction.
    """
    k = np.asarray(knots, dtype=float)
    d = k[-1] - k[-2]
    c = np.zeros(len(k))
    for j, g in enumerate(np.asarray(gamma, dtype=float)):
        c[j] += g
        c[-2] -= g * (k[-1] - k[j]) / d
        c[-1] += g * (k[-2] - k[j]) / d
    return [float(v) for v in c]


def rcs_fit_design(
    form: str,
    inputs: dict[str, np.ndarray],
    knots: dict[str, float] | list[float] | None,
) -> tuple[np.ndarray, tuple[str, ...], Callable[[float, np.ndarray], dict[str, float]]]:
    """Constrained fitting design for RCS forms.

    Returns ``(X, col_names, expand)``: the design where the cubed-hinge
    block is replaced by the K-2 Harrell columns (internal names
    ``__rcs<j>``), and ``expand(intercept, raw_coefs)`` mapping the fitted
    raw-space coefficients back to the storable per-term dict (K cubed-hinge
    coefficients obeying the boundary constraints).
    """
    terms = form_terms(form)
    knot_dict = _as_term_knots(terms, knots)
    cube = rcs_cube_terms(form)
    others = tuple(t for t in terms if t not in cube)
    knot_list = [_lookup_knot(t, knot_dict) for t in cube]

    cols = [_basis_column(t, inputs, knot_dict) for t in others]
    nl = rcs_nonlinear_columns(np.asarray(inputs["T"], dtype=float), knot_list)
    names = others + tuple(f"__rcs{j + 1}" for j in range(len(nl)))
    X = np.column_stack([*cols, *nl]) if cols or nl else np.zeros((len(inputs["T"]), 0))

    def expand(intercept: float, raw_coefs: np.ndarray) -> dict[str, float]:
        out = {"intercept": float(intercept)}
        for name, coef in zip(others, raw_coefs[: len(others)]):
            out[name] = float(coef)
        for name, coef in zip(cube, rcs_expand_gamma(raw_coefs[len(others):], knot_list)):
            out[name] = float(coef)
        return out

    return X, names, expand


def term_order(terms: Iterable[str]) -> list[str]:
    """Canonical ordering of terms for tidy output."""
    rank = {name: i for i, name in enumerate(ALL_TERMS)}
    return sorted(terms, key=lambda t: rank.get(t, len(rank)))


# ---------------------------------------------------------------------------
# Extended library (v1.3): basis columns, frozen constants, links
# ---------------------------------------------------------------------------

#: Baseline window of the anomaly reference T_ref (inclusive years).
ANOMALY_REF_YEARS: tuple[int, int] = (1995, 2014)
#: Lower bounds of the frozen softplus softness (degC), so a near-constant
#: training departure never yields a zero scale.
_MIN_SOFTNESS = {"dep": 0.02, "dT": 0.01}


def anomaly_reference(inputs: dict[str, np.ndarray]) -> float:
    """Frozen anomaly reference ``T_ref`` of the ``Ta`` terms: the mean
    training T over :data:`ANOMALY_REF_YEARS` when the rows carry a ``year``
    column with at least 5 such years; otherwise the mean of the coldest
    decile of training T (documented fallback for year-less frames)."""
    t = np.asarray(inputs["T"], dtype=float)
    years = inputs.get("year")
    if years is not None:
        y = np.asarray(years)
        sel = (y >= ANOMALY_REF_YEARS[0]) & (y <= ANOMALY_REF_YEARS[1])
        if sel.sum() >= 5:
            return float(t[sel].mean())
    q = np.quantile(t, 0.1)
    return float(t[t <= q].mean())


def _softness(x: np.ndarray, frac: float, floor: float) -> float:
    sd = float(np.std(np.asarray(x, dtype=float)))
    return max(frac * sd, floor) if np.isfinite(sd) else floor


def _ext_constants(terms, inputs, knots: dict, scales: dict) -> None:
    """Frozen constants of the extended terms (in place)."""
    t = np.asarray(inputs["T"], dtype=float)
    used = set(terms)
    if used & set(SDEP_TERMS):
        s = _softness(t - _require(inputs, "T_bar"), 0.25, _MIN_SOFTNESS["dep"])
        for x in used & set(SDEP_TERMS):
            scales[x] = s
    if used & set(SDEPE_TERMS):
        s = _softness(t - _require(inputs, "EWMA_80"), 0.25, _MIN_SOFTNESS["dep"])
        for x in used & set(SDEPE_TERMS):
            scales[x] = s
    if used & set(SDT_TERMS):
        s = _softness(t - _require(inputs, "T_lag1"), 0.5, _MIN_SOFTNESS["dT"])
        for x in used & set(SDT_TERMS):
            scales[x] = s
    if used & set(ANOM_TERMS):
        ref = anomaly_reference(inputs)
        for x in used & set(ANOM_TERMS):
            knots[x] = ref


def _ext_basis_column(term, inputs, knots, scales) -> np.ndarray:
    T = inputs["T"]
    if term in ("spdep_pos", "spdep_neg", "spdep80_pos", "spdep80_neg"):
        ref = _require(inputs, "T_bar" if term.startswith("spdep_") else "EWMA_80")
        s = _lookup_scale(term, scales)
        sign = 1.0 if term.endswith("_pos") else -1.0
        return s * np.logaddexp(0.0, sign * (T - ref) / s)
    if term in SDT_TERMS:
        s = _lookup_scale(term, scales)
        sign = 1.0 if term.endswith("_pos") else -1.0
        return s * np.logaddexp(0.0, sign * (T - _require(inputs, "T_lag1")) / s)
    if term in SDN_TERMS:
        sdn = _require(inputs, "SMAX") - T
        if term == "SDN":
            return sdn
        return T * sdn if term == "T*SDN" else sdn * sdn
    if term in ("RATE_80", "RATE_90"):
        return _require(inputs, term)
    if term in ("T*RATE_80", "T*RATE_90"):
        return T * _require(inputs, term[2:])
    if term == "T_bar*RATE_80":
        return _require(inputs, "T_bar") * _require(inputs, "RATE_80")
    if term in ANOM_TERMS:
        ta = T - _lookup_knot(term, knots)
        if term == "Ta":
            return ta
        if term == "Ta^2":
            return ta * ta
        if term == "Ta^3":
            return ta ** 3
        return ta * _require(inputs, "RATE_80")
    raise ValueError(f"Unknown extended term: {term!r}")


def ext_term_partial(
    term: str,
    t: np.ndarray,
    knots: dict[str, float] | None,
    scales: dict[str, float] | None,
    exog: dict[str, np.ndarray],
) -> np.ndarray:
    """Analytic partial d(basis)/dT of an extended term with every state /
    lag held exogenous at ``exog`` (keys ``T_bar``, ``EWMA_80``, ``T_lag1``,
    ``SMAX``, ``RATE_80``, ``RATE_90``; arrays broadcast to ``t``)."""
    t = np.asarray(t, dtype=float)
    if term in ("spdep_pos", "spdep_neg", "spdep80_pos", "spdep80_neg"):
        ref = exog["T_bar" if term.startswith("spdep_") else "EWMA_80"]
        s = _lookup_scale(term, scales)
        sign = 1.0 if term.endswith("_pos") else -1.0
        return sign * _stable_sigmoid(sign * (t - ref) / s)
    if term in SDT_TERMS:
        s = _lookup_scale(term, scales)
        sign = 1.0 if term.endswith("_pos") else -1.0
        return sign * _stable_sigmoid(sign * (t - exog["T_lag1"]) / s)
    if term == "SDN":
        return -np.ones_like(t)
    if term == "T*SDN":
        return exog["SMAX"] - 2.0 * t
    if term == "SDN^2":
        return -2.0 * (exog["SMAX"] - t)
    if term in ("RATE_80", "RATE_90", "T_bar*RATE_80"):
        return np.zeros_like(t)
    if term in ("T*RATE_80", "T*RATE_90"):
        return np.broadcast_to(np.asarray(exog[term[2:]], dtype=float), t.shape).copy()
    if term in ANOM_TERMS:
        ta = t - _lookup_knot(term, knots)
        if term == "Ta":
            return np.ones_like(t)
        if term == "Ta^2":
            return 2.0 * ta
        if term == "Ta^3":
            return 3.0 * ta * ta
        return np.broadcast_to(np.asarray(exog["RATE_80"], dtype=float), t.shape).copy()
    raise ValueError(f"Unknown extended term: {term!r}")


def link_inverse(link: str, eta, lb: float = 0.0, ub: float = float("nan")) -> np.ndarray:
    """Map the linear predictor to the indicator scale.

    ``identity``: eta; ``logistic``: lb + (ub - lb) / (1 + exp(-eta));
    ``cloglog``: lb + (ub - lb) (1 - exp(-exp(eta))); ``log``: lb + exp(eta)
    (exp argument clipped at 50 for overflow safety, as for Gompertz).
    """
    eta = np.asarray(eta, dtype=float)
    if link == "identity":
        return eta
    if link == "logistic":
        return lb + (ub - lb) * _stable_sigmoid(eta)
    if link == "cloglog":
        return lb + (ub - lb) * (-np.expm1(-np.exp(np.minimum(eta, 50.0))))
    if link == "log":
        return lb + np.exp(np.minimum(eta, 50.0))
    raise ValueError(f"unknown link {link!r}; expected one of {LINKS}")


def link_derivative(link: str, eta, lb: float = 0.0, ub: float = float("nan")) -> np.ndarray:
    """d y / d eta of :func:`link_inverse` (positive for every link)."""
    eta = np.asarray(eta, dtype=float)
    if link == "identity":
        return np.ones_like(eta)
    if link == "logistic":
        sg = _stable_sigmoid(eta)
        return (ub - lb) * sg * (1.0 - sg)
    if link == "cloglog":
        e = np.exp(np.minimum(eta, 50.0))
        return (ub - lb) * e * np.exp(-e)
    if link == "log":
        return np.exp(np.minimum(eta, 50.0))
    raise ValueError(f"unknown link {link!r}")


def link_transform(link: str, y, lb: float = 0.0, ub: float = float("nan"), eps: float | None = None):
    """Inverse of :func:`link_inverse` on clipped targets (the linearising
    start for the NLS fit): logit / cloglog of the bounded share, log of the
    positive excess. ``eps`` (default half a unit of the target's range /
    the 1st percentile of the positive excess) keeps the transform finite."""
    y = np.asarray(y, dtype=float)
    if link == "identity":
        return y
    if link in ("logistic", "cloglog"):
        width = ub - lb
        e = (0.5 / width) if eps is None else eps
        e = min(max(e, 1e-6), 0.25)
        p = np.clip((y - lb) / width, e, 1.0 - e)
        return np.log(p / (1.0 - p)) if link == "logistic" else np.log(-np.log1p(-p))
    if link == "log":
        x = y - lb
        pos = x[x > 0]
        e = (float(np.quantile(pos, 0.01)) if pos.size else 1.0) if eps is None else eps
        return np.log(np.maximum(x, max(e, 1e-9)))
    raise ValueError(f"unknown link {link!r}")


def predict(
    form: str,
    coefs: dict[str, float],
    inputs: dict[str, np.ndarray | float],
    knots: dict[str, float] | None = None,
    scales: dict[str, float] | None = None,
    bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    """``y_hat`` of any form: :func:`evaluate` (the linear predictor) passed
    through the form's inverse link with the indicator ``bounds``
    ``(lb, ub)`` (needed only for link forms)."""
    eta = evaluate(coefs, inputs, knots, scales)
    link = FORM_LINKS.get(form, "identity")
    if link == "identity":
        return eta
    lb, ub = bounds if bounds is not None else (0.0, float("nan"))
    return link_inverse(link, eta, lb, ub)
