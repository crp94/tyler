"""State-lattice candidate *proposer* with exact re-ranking (TYLER v1.2).

History
-------
Up to v1.1 the "lattice" backend was a different algorithm from the
exact matcher: it replaced the input window by a straight line built from
a 21-year smoothed slope, quantised (T, slope) onto a grid, ignored level
offsets and returned the grid cell's precomputed argmin as the match. On
CanESM5 ssp126 self-reconstruction 70/86 donor keys differed from the
exact matcher. v1.2 redefines it as an explicitly approximate
**proposer** whose output is always re-scored by the exact cost.

Algorithm
---------
For every cell of a 2-D grid over (T, s) — T the level at the matched
position, s the window's own end-point slope ``(w[-1] - w[0]) / (W - 1)``
— the lattice stores the ``n_proposals`` (M) candidate windows with the
smallest cost against the cell's *centre line*
``l0_j = T_c + s_c * (j - pos)``, plus the smallest cost of any candidate
*not* stored (``bound``). A query with true window ``w``:

1. looks up its cell and takes the M proposals;
2. re-ranks them with the **exact** cost (true window, true derivative
   spline coefficients, ``gradient_normalization``) and the exact
   tolerance band / deterministic ordering of
   :func:`tyler.matching.matcher.match_trajectories_tensor_batch`;
3. **certifies** the result. Both cost terms are norms of the window
   (weighted L1 and L2 of a linear map), so by the triangle inequality
   ``|cost(w, c) - cost(l0, c)| <= delta(w)`` with
   ``delta = mag * sum_j weights_j |w_j - l0_j| + grad * ||G(w - l0)||``.
   Every candidate outside the proposals therefore costs at least
   ``bound - delta`` against ``w``; if that exceeds the k-th best exact
   re-ranked cost (plus a rounding margin), the exact top-k is provably
   inside the proposals and the re-ranked result *is* the exact result.
   Otherwise (or when the query falls outside the grid, or no proposal is
   inside the tolerance band) :meth:`StateLatticeIndex.match` returns
   ``None`` for that step and the caller runs the exact matcher.

The lattice only models the default v1.x cost (absolute level space,
default gradient spec, no drawdown / asymmetric-slope / cooling terms,
finite ``top_k``, independent matching); :func:`lattice_unsupported_reason`
names the first unsupported feature and :class:`tyler.emulator.TylerEmulator`
then skips the lattice entirely.

Persistent cache
----------------
Optional (``cache_dir``). The key (stored in a JSON sidecar *and* inside
the npz, verified on load) contains a content hash of the model's
candidate-window arrays (so it changes with the GTS source, the splice
flag and the gradient features), the grid bounds and sizes, M, every
cost-relevant config field and the year range. It is disabled when a
feasibility gate is present (the gate's identity cannot be hashed).
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Sequence

import numpy as np

from ..config import EmulatorConfig
from ..errors import ConfigurationError
from ..io.gts import WindowLibrary
from .distance import temporal_weights
from .matcher import Candidate, MatchSet
from .splines import gradient_coefficients

__all__ = [
    "LATTICE_CACHE_FORMAT",
    "StateLatticeIndex",
    "default_n_proposals",
    "lattice_unsupported_reason",
    "proposal_recall",
]

logger = logging.getLogger(__name__)

#: Bumped whenever the lattice semantics or on-disk layout change.
LATTICE_CACHE_FORMAT = 2

#: Relative + absolute rounding margin of the certification inequality.
_CERT_EPS_REL = 1e-9
_CERT_EPS_ABS = 1e-12


def default_n_proposals(top_k: int) -> int:
    """Default proposal count M = max(50, 10 * top_k)."""
    return max(50, 10 * int(top_k))


def lattice_unsupported_reason(
    config: EmulatorConfig, library: WindowLibrary | None = None
) -> str | None:
    """Why the lattice cannot serve ``config`` (None when it can).

    The emulator falls back to the exact matcher, for every step, whenever
    this returns a reason.
    """
    if config.level_space != "absolute":
        return f"level_space={config.level_space!r}"
    if config.top_k is None:
        return "top_k=None"
    if not config.gradient_spec().is_default:
        return "non-default gradient spec"
    if library is not None and not library.gradient.is_default:
        return "non-default gradient spec"
    if config.drawdown_weight > 0:
        return "drawdown_weight>0"
    if config.sequence_matching == "dp":
        return "sequence_matching='dp'"
    if config.cooling_match_policy != "ignore":
        return f"cooling_match_policy={config.cooling_match_policy!r}"
    if config.ensemble_leg_filter:
        return "ensemble_leg_filter"
    if config.asymmetric_slope_weight > 0:
        return "asymmetric_slope_weight>0"
    if config.window_size < 2:
        return "window_size<2"
    return None


def _window_slope(windows: np.ndarray) -> np.ndarray:
    """End-point slope of each window (the lattice's slope coordinate)."""
    w = windows.shape[-1]
    return (windows[..., -1] - windows[..., 0]) / (w - 1)


def _content_hash(arrays: Sequence[np.ndarray], extra: str = "") -> str:
    digest = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        digest.update(str(a.dtype).encode())
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    digest.update(extra.encode())
    return digest.hexdigest()[:16]


class StateLatticeIndex:
    """Precomputed (T, slope) lattice of top-M candidate proposals.

    Parameters
    ----------
    library, config
        The window library and the configuration whose cost is modelled
        (``magnitude_weight``, ``gradient_weight``, ``temporal_weighting``,
        ``center_weight_strength``, ``gradient_normalization``,
        ``year_range``, ``max_temperature_distance`` at re-rank time).
    t_min, t_max, n_t, s_min, s_max, n_s
        Grid bounds/sizes over level (degC) and end-point slope (degC/yr).
        Queries outside fall back to the exact matcher.
    top_k
        The k whose exact top-k the re-ranked result must reproduce.
    n_proposals
        M, proposals stored per cell; default :func:`default_n_proposals`.
    cache_dir
        Optional persistent cache directory (see module docstring).
    feasible
        The emulator's feasibility gate; vetoed candidates are never
        proposed (and the persistent cache is disabled).
    """

    def __init__(
        self,
        library: WindowLibrary,
        config: EmulatorConfig,
        *,
        t_min: float = 11.0,
        t_max: float = 21.0,
        n_t: int = 500,
        s_min: float = -0.5,
        s_max: float = 0.5,
        n_s: int = 250,
        top_k: int = 1,
        n_proposals: int | None = None,
        cache_dir: Path | str | None = None,
        feasible: object | None = None,
    ) -> None:
        if t_min >= t_max:
            raise ConfigurationError(f"t_min ({t_min}) must be < t_max ({t_max})")
        if s_min >= s_max:
            raise ConfigurationError(f"s_min ({s_min}) must be < s_max ({s_max})")
        if n_t < 2 or n_s < 2:
            raise ConfigurationError("n_t and n_s must be >= 2")
        if top_k is None or int(top_k) < 1:
            raise ConfigurationError("StateLatticeIndex requires an integer top_k >= 1")
        if library.window_size < 2:
            raise ConfigurationError("StateLatticeIndex requires window_size >= 2")
        if not library.gradient.is_default:
            raise ConfigurationError(
                "StateLatticeIndex supports the default gradient spec only"
            )

        self.library = library
        self.config = config
        self.feasible = feasible
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.n_t = int(n_t)
        self.s_min = float(s_min)
        self.s_max = float(s_max)
        self.n_s = int(n_s)
        self.top_k = int(top_k)
        self.n_proposals = (
            default_n_proposals(self.top_k) if n_proposals is None else int(n_proposals)
        )
        if self.n_proposals < self.top_k:
            raise ConfigurationError("n_proposals must be >= top_k")
        self.delta_t = (self.t_max - self.t_min) / self.n_t
        self.delta_s = (self.s_max - self.s_min) / self.n_s
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

        self.window_size = library.window_size
        self.pos = self.window_size // 2
        self.weights = temporal_weights(
            self.window_size,
            self.pos,
            config.temporal_weighting,
            config.center_weight_strength,
        )
        self.use_gradient = (
            config.gradient_weight > 0 and library.spline_degree is not None
            and library.spline_degree > 0
        )
        # Interpolating splines (s=0) are linear in the data: G maps a
        # window to its derivative-spline coefficients, g(w) = w @ G.
        self._grad_map = (
            gradient_coefficients(np.eye(self.window_size), library.spline_degree)
            if self.use_gradient
            else None
        )
        self.t_centers = self.t_min + (np.arange(self.n_t) + 0.5) * self.delta_t
        self.s_centers = self.s_min + (np.arange(self.n_s) + 0.5) * self.delta_s

        # model_key -> (rows (n_cells, M') int32 into ModelWindows, bound (n_cells,))
        self._lattices: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.stats = {"queries": 0, "certified": 0, "fallback": 0, "memo_hits": 0}

    # -- per-model helpers ---------------------------------------------------

    def _grad_scale(self, mw) -> np.ndarray | None:
        if not self.use_gradient or self.config.gradient_normalization != "library_std":
            return None
        scale = mw.grad_std
        if scale is None:
            scale = mw.grad_coeffs.std(axis=0)
        return np.where(np.isfinite(scale) & (scale > 0.0), scale, 1.0)

    def _admissible_rows(self, model: str) -> np.ndarray:
        """Candidate rows passing year_range and the feasibility gate."""
        mw = self.library[model]
        matched_years = mw.start_year + self.pos
        mask = np.ones(mw.n_windows, dtype=bool)
        y0, y1 = self.config.year_range
        mask &= (matched_years >= y0) & (matched_years <= y1)
        if self.feasible is not None and mask.any():
            for scenario_index, scenario_name in enumerate(mw.scenarios):
                selected = mask & (mw.scenario_idx == scenario_index)
                if not selected.any():
                    continue
                mask[selected] = np.asarray(
                    self.feasible.is_feasible(
                        mw.model, scenario_name, matched_years[selected]
                    ),
                    dtype=bool,
                )
        return np.flatnonzero(mask)

    def cache_key(self, model: str) -> dict:
        """The full identity of ``model``'s lattice (sidecar content)."""
        mw = self.library[model]
        cfg = self.config
        return {
            "format": LATTICE_CACHE_FORMAT,
            "model": model,
            "library_hash": _content_hash(
                (mw.raw, mw.grad_coeffs, mw.start_year, mw.scenario_idx),
                extra="|".join(mw.scenarios),
            ),
            "splice_historical": bool(getattr(self.library, "splice_historical", False)),
            "edge_windows": bool(getattr(self.library, "edge_windows", False)),
            "gradient_token": self.library.gradient.cache_token(),
            "window_size": int(self.window_size),
            "spline_degree": int(self.library.spline_degree),
            "t_bounds": [self.t_min, self.t_max],
            "s_bounds": [self.s_min, self.s_max],
            "n_t": self.n_t,
            "n_s": self.n_s,
            "n_proposals": self.n_proposals,
            "slope_definition": "window_endpoints",
            "magnitude_weight": float(cfg.magnitude_weight),
            "gradient_weight": float(cfg.gradient_weight),
            "temporal_weighting": cfg.temporal_weighting,
            "center_weight_strength": float(cfg.center_weight_strength),
            "gradient_normalization": cfg.gradient_normalization,
            "year_range": [int(cfg.year_range[0]), int(cfg.year_range[1])],
            "feasibility": None,
        }

    def _memo_key(self, model: str, adm: np.ndarray) -> tuple:
        """In-memory memo key of ``model``'s lattice (see ``WindowLibrary.lattice_memo``).

        The memo lives on the :class:`~tyler.io.gts.EmulatorLibrary` whose
        window memo produced ``library[model]`` (keyed by window size,
        spline degree, gradient/splice/edge token and model), so the
        window arrays are fixed for a given (model, window_size,
        spline_degree, token). The remaining inputs of :meth:`build` are the
        grid, M, the cost-relevant config fields and the admissible rows
        (year_range + feasibility gate), hashed by content: unlike the
        persistent cache, the memo is therefore valid with a gate too.
        """
        cfg = self.config
        lib = self.library
        adm = np.ascontiguousarray(adm, dtype=np.int64)
        return (
            LATTICE_CACHE_FORMAT,
            model,
            int(self.window_size),
            int(lib.spline_degree),
            lib.gradient.cache_token(),
            bool(getattr(lib, "splice_historical", False)),
            bool(getattr(lib, "edge_windows", False)),
            self.t_min, self.t_max, self.n_t,
            self.s_min, self.s_max, self.n_s,
            int(self.n_proposals),
            float(cfg.magnitude_weight),
            float(cfg.gradient_weight),
            str(cfg.temporal_weighting),
            float(cfg.center_weight_strength),
            str(cfg.gradient_normalization),
            int(adm.size),
            hashlib.sha256(adm.tobytes()).hexdigest(),
        )

    def _cache_paths(self, model: str) -> tuple[Path, Path, dict] | None:
        if self.cache_dir is None or self.feasible is not None:
            return None
        key = self.cache_key(model)
        digest = hashlib.sha256(
            json.dumps(key, sort_keys=True).encode()
        ).hexdigest()[:16]
        base = self.cache_dir / f"lattice_{model}_{digest}"
        return base.with_suffix(".npz"), base.with_suffix(".json"), key

    def _load_cached(self, model: str) -> bool:
        paths = self._cache_paths(model)
        if paths is None:
            return False
        npz_path, meta_path, key = paths
        if not (npz_path.is_file() and meta_path.is_file()):
            return False
        try:
            sidecar = json.loads(meta_path.read_text())
            with np.load(npz_path, allow_pickle=False) as data:
                embedded = json.loads(str(data["key"]))
                rows = np.asarray(data["rows"], dtype=np.int32)
                bound = np.asarray(data["bound"], dtype=np.float64)
        except Exception as exc:  # corrupt entry -> miss
            logger.warning("Ignoring unreadable lattice cache %s: %s", npz_path, exc)
            return False
        if sidecar != key or embedded != key:
            logger.warning("Lattice cache key mismatch for %s; rebuilding", npz_path)
            return False
        n_cells = self.n_t * self.n_s
        if rows.ndim != 2 or rows.shape[0] != n_cells or bound.shape != (n_cells,):
            return False
        self._lattices[model] = (rows, bound)
        logger.info("Loaded state lattice for %s from %s", model, npz_path)
        return True

    def _store_cached(self, model: str) -> None:
        paths = self._cache_paths(model)
        if paths is None:
            return
        npz_path, meta_path, key = paths
        rows, bound = self._lattices[model]
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_path, rows=rows, bound=bound, key=np.array(json.dumps(key, sort_keys=True))
        )
        meta_path.write_text(json.dumps(key, indent=2, sort_keys=True) + "\n")
        logger.info("Saved state lattice for %s to %s", model, npz_path)

    # -- build ---------------------------------------------------------------

    def build(
        self,
        models: Sequence[str] | None = None,
        overwrite: bool = False,
        chunk_cells: int = 2048,
    ) -> None:
        """Precompute the proposal lattice for the requested models."""
        target_models = list(self.library.model_keys) if models is None else list(models)
        steps = np.arange(self.window_size, dtype=np.float64) - self.pos
        t_flat = np.repeat(self.t_centers, self.n_s)
        s_flat = np.tile(self.s_centers, self.n_t)
        lines = t_flat[:, None] + s_flat[:, None] * steps[None, :]  # (n_cells, W)
        n_cells = lines.shape[0]
        cfg = self.config

        memo = getattr(self.library, "lattice_memo", None)
        for model in target_models:
            if not overwrite and model in self._lattices:
                continue
            mw = self.library[model]
            adm = self._admissible_rows(model)
            memo_key = self._memo_key(model, adm) if memo is not None else None
            if not overwrite and memo_key is not None and memo_key in memo:
                self._lattices[model] = memo[memo_key]
                self.stats["memo_hits"] += 1
                continue
            if not overwrite and self._load_cached(model):
                if memo_key is not None:
                    memo[memo_key] = self._lattices[model]
                continue
            n_adm = adm.size
            m_eff = min(self.n_proposals, n_adm)
            rows_out = np.full((n_cells, m_eff), -1, dtype=np.int32)
            bound_out = np.full(n_cells, np.inf, dtype=np.float64)
            if n_adm == 0:
                self._lattices[model] = (rows_out, bound_out)
                if memo_key is not None:
                    memo[memo_key] = self._lattices[model]
                continue
            raw = mw.raw[adm]
            scale = self._grad_scale(mw)
            if self.use_gradient:
                cand_g = mw.grad_coeffs[adm]
                line_g = lines @ self._grad_map
                if scale is not None:
                    cand_g = cand_g / scale
                    line_g = line_g / scale
            logger.info(
                "Computing state lattice for %s (%d x %d cells, %d candidates, M=%d)",
                model, self.n_t, self.n_s, n_adm, m_eff,
            )
            for c0 in range(0, n_cells, chunk_cells):
                c1 = min(c0 + chunk_cells, n_cells)
                block = lines[c0:c1]
                cost = cfg.magnitude_weight * np.tensordot(
                    np.abs(block[:, None, :] - raw[None, :, :]),
                    self.weights,
                    axes=([2], [0]),
                )
                if self.use_gradient:
                    diff = line_g[c0:c1, None, :] - cand_g[None, :, :]
                    cost += cfg.gradient_weight * np.sqrt(np.sum(diff**2, axis=2))
                if n_adm > m_eff:
                    part = np.argpartition(cost, m_eff, axis=1)
                    rows_out[c0:c1] = adm[part[:, :m_eff]]
                    bound_out[c0:c1] = np.take_along_axis(
                        cost, part[:, m_eff : m_eff + 1], axis=1
                    )[:, 0]
                else:
                    rows_out[c0:c1] = adm[None, :]
            rows_out.setflags(write=False)
            bound_out.setflags(write=False)
            self._lattices[model] = (rows_out, bound_out)
            if memo_key is not None:
                memo[memo_key] = self._lattices[model]
            self._store_cached(model)

    # -- lookup --------------------------------------------------------------

    def _cells(self, temps: np.ndarray, slopes: np.ndarray):
        """(cell index, inside-domain mask) for arrays of (T, s)."""
        inside = (
            (temps >= self.t_min) & (temps <= self.t_max)
            & (slopes >= self.s_min) & (slopes <= self.s_max)
            & np.isfinite(temps) & np.isfinite(slopes)
        )
        ti = np.clip(((temps - self.t_min) / self.delta_t).astype(np.int64), 0, self.n_t - 1)
        sj = np.clip(((slopes - self.s_min) / self.delta_s).astype(np.int64), 0, self.n_s - 1)
        ti = np.where(inside, ti, 0)
        sj = np.where(inside, sj, 0)
        return ti, sj, inside

    def propose(self, model: str, window: np.ndarray) -> np.ndarray | None:
        """Raw proposals (rows into ``library[model]``) for one window."""
        if model not in self._lattices:
            self.build([model])
        w = np.asarray(window, dtype=np.float64)
        ti, sj, inside = self._cells(
            np.array([w[self.pos]]), np.array([_window_slope(w)])
        )
        if not inside[0]:
            return None
        rows, _ = self._lattices[model]
        return rows[ti[0] * self.n_s + sj[0]]

    def query(
        self,
        model: str,
        temperature: float,
        slope: float,
        top_k: int | None = None,
    ) -> list[Candidate] | None:
        """Approximate lookup for a straight-line window (diagnostics only).

        Returns the cell's proposals ranked by their cost against the
        straight line ``temperature + slope * (j - pos)`` (truncated to
        ``top_k``, default the index's ``top_k``), or None outside the grid. **Not** the exact match —
        use :meth:`match` for that.
        """
        steps = np.arange(self.window_size, dtype=np.float64) - self.pos
        line = float(temperature) + float(slope) * steps
        props = self.propose(model, line)
        if props is None or props.size == 0:
            return None
        mw = self.library[model]
        raw = mw.raw[props]
        cost = self.config.magnitude_weight * (np.abs(raw - line) * self.weights).sum(axis=1)
        if self.use_gradient:
            g = line @ self._grad_map
            cg = mw.grad_coeffs[props]
            scale = self._grad_scale(mw)
            if scale is not None:
                g, cg = g / scale, cg / scale
            cost = cost + self.config.gradient_weight * np.linalg.norm(cg - g, axis=1)
        names = np.array(mw.scenarios, dtype=object)[mw.scenario_idx[props]].astype(str)
        years = mw.start_year[props] + self.pos
        order = np.lexsort((years, names, cost))[: self.top_k if top_k is None else top_k]
        return [
            Candidate(
                model=mw.model,
                scenario=str(names[i]),
                year=int(years[i]),
                temperature=float(raw[i, self.pos]),
                distance=float(cost[i]),
            )
            for i in order
        ]

    def match(
        self,
        windows: Sequence[tuple[np.ndarray, int]],
        model: str,
        *,
        top_k: int | None = None,
        max_temperature_distance: float | None = None,
    ) -> list[MatchSet | None]:
        """Exact-reranked, certified matches; ``None`` = run the exact matcher.

        ``top_k`` defaults to the index's ``top_k`` and may not exceed it
        (the certificate is for the index's k). ``max_temperature_distance``
        defaults to the config's band.
        """
        k = self.top_k if top_k is None else int(top_k)
        if k > self.top_k:
            raise ConfigurationError(
                f"top_k={k} exceeds the lattice's certified top_k={self.top_k}"
            )
        tol = (
            self.config.max_temperature_distance
            if max_temperature_distance is None
            else max_temperature_distance
        )
        n_q = len(windows)
        out: list[MatchSet | None] = [None] * n_q
        if n_q == 0:
            return out
        if model not in self._lattices:
            self.build([model])
        rows_lat, bound_lat = self._lattices[model]
        mw = self.library[model]
        cfg = self.config

        W_mat = np.stack([np.asarray(w, dtype=np.float64) for w, _ in windows])
        positions = np.array([p for _, p in windows])
        temps = W_mat[:, self.pos]
        ti, sj, inside = self._cells(temps, _window_slope(W_mat))
        inside &= positions == self.pos
        self.stats["queries"] += n_q
        q_idx = np.flatnonzero(inside)
        if q_idx.size == 0 or rows_lat.shape[1] == 0:
            self.stats["fallback"] += n_q
            return out

        cells = ti[q_idx] * self.n_s + sj[q_idx]
        props = rows_lat[cells]  # (Q, M)
        bound = bound_lat[cells]
        Wq = W_mat[q_idx]
        raw_p = mw.raw[props]  # (Q, M, W)

        # Exact cost of the proposals (same expression as the tensor matcher).
        dists = cfg.magnitude_weight * np.tensordot(
            np.abs(Wq[:, None, :] - raw_p), self.weights, axes=([2], [0])
        )
        scale = self._grad_scale(mw)
        if self.use_gradient:
            t_grads = gradient_coefficients(Wq, self.library.spline_degree)
            c_g = mw.grad_coeffs[props]
            if scale is not None:
                t_grads = t_grads / scale
                c_g = c_g / scale
            diff_g = t_grads[:, None, :] - c_g
            dists = dists + cfg.gradient_weight * np.sqrt(np.sum(diff_g**2, axis=2))

        # Certification radius delta(w) against the cell's centre line.
        steps = np.arange(self.window_size, dtype=np.float64) - self.pos
        centre = (
            self.t_centers[ti[q_idx]][:, None]
            + self.s_centers[sj[q_idx]][:, None] * steps[None, :]
        )
        dev = Wq - centre
        delta = cfg.magnitude_weight * (np.abs(dev) * self.weights).sum(axis=1)
        if self.use_gradient:
            g_dev = dev @ self._grad_map
            if scale is not None:
                g_dev = g_dev / scale
            delta = delta + cfg.gradient_weight * np.linalg.norm(g_dev, axis=1)

        names_all = np.array(mw.scenarios, dtype=object)[mw.scenario_idx].astype(str)
        years_all = mw.start_year + self.pos
        n_cert = 0
        for qi, i in enumerate(q_idx):
            p = props[qi]
            c_temp = raw_p[qi, :, self.pos]
            d = dists[qi]
            t_temp = float(temps[i])
            if tol is not None:
                band = np.abs(c_temp - t_temp) <= tol
                if not band.any():
                    continue
                p, c_temp, d = p[band], c_temp[band], d[band]
            scen = names_all[p]
            yrs = years_all[p]
            order = np.lexsort((yrs, scen, d))
            kk = min(k, order.size)
            if np.isfinite(bound[qi]):
                if order.size < k:
                    continue
                d_k = float(d[order[kk - 1]])
                margin = _CERT_EPS_ABS + _CERT_EPS_REL * (abs(d_k) + abs(bound[qi]))
                if not (bound[qi] - delta[qi] > d_k + margin):
                    continue
            order = order[:kk]
            out[i] = MatchSet(
                [
                    Candidate(
                        model=mw.model,
                        scenario=str(scen[j]),
                        year=int(yrs[j]),
                        temperature=float(c_temp[j]),
                        distance=float(d[j]),
                    )
                    for j in order
                ],
                t_temp,
            )
            n_cert += 1
        self.stats["certified"] += n_cert
        self.stats["fallback"] += n_q - n_cert
        return out


def proposal_recall(
    lattice: StateLatticeIndex,
    windows: Sequence[tuple[np.ndarray, int]],
    model: str,
    exact_sets: Sequence[MatchSet],
    k: int = 1,
) -> float:
    """Fraction of the exact top-k keys contained in the raw lattice proposals.

    Diagnostic of the *proposer alone* (before certification/fallback):
    for every window, the exact top-``k`` (scenario, year) keys of
    ``exact_sets`` are looked up in the window's M proposals. Windows
    outside the grid count as misses. Returns ``nan`` for no windows.
    """
    mw = lattice.library[model]
    names_all = np.array(mw.scenarios, dtype=object)[mw.scenario_idx].astype(str)
    years_all = mw.start_year + lattice.pos
    hit = total = 0
    for (window, _), exact in zip(windows, exact_sets):
        keys = {(c.scenario, c.year) for c in exact.top(k)}
        total += len(keys)
        props = lattice.propose(model, window)
        if props is None:
            continue
        proposed = set(zip(names_all[props].tolist(), years_all[props].tolist()))
        hit += len(keys & proposed)
    return float(hit) / total if total else float("nan")
