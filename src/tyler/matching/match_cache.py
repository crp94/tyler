"""Opt-in exact-key cache of per-(donor, step) match results.

Enabled per emulator with ``EmulatorConfig(match_cache=True)`` (default off).
Meant for IAM loops that emulate many GMT trajectories which share windows
(e.g. a common historical part, or repeated scenarios): a step whose inputs
are bit-for-bit identical to an earlier call returns the stored
:class:`~tyler.matching.matcher.MatchSet` instead of re-scoring the donor
library.

The key holds everything the exact matcher reads for one step:

* the window bytes (float64) and target position,
* the per-step input features (drawdown, gradient row, smoothed slope,
  cooling requirement),
* the input and donor level offsets (bytes of the float64 values),
* the donor model key and the emulator config (``repr``, minus this flag),
* the identity of the window library and of the store feasibility mask; the
  cached entry keeps both objects alive and a hit requires the very same
  objects, so an ``id`` can never be recycled into a stale hit.

Misses are scored by the same batched exact matcher; per-row distances are
independent of which other windows share the batch (checked bitwise in
``tests/test_fast_path_parity.py``), so results are identical with the cache
on or off. The lattice proposer and sequence (dp) matching bypass the cache.
Bounded LRU (:data:`MAX_ENTRIES`); :func:`clear_match_cache` empties it.
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

__all__ = ["MAX_ENTRIES", "clear_match_cache", "cache_info", "step_key", "get", "put"]

#: LRU bound (entries = (donor, step) MatchSets; a top-k MatchSet is small).
MAX_ENTRIES = 500_000

_LOCK = threading.Lock()
_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_STATS = {"hits": 0, "misses": 0}


def clear_match_cache() -> None:
    with _LOCK:
        _CACHE.clear()
        _STATS["hits"] = _STATS["misses"] = 0


def cache_info() -> dict:
    with _LOCK:
        return {"entries": len(_CACHE), **_STATS}


def _b(value) -> bytes | None:
    if value is None:
        return None
    return np.asarray(value, dtype=np.float64).tobytes()


def step_key(
    scope: tuple,
    model_key: str,
    window: np.ndarray,
    target_position: int,
    *,
    drawdown=None,
    gradient=None,
    slope=None,
    cooling: bool = False,
    target_offset: float = 0.0,
    candidate_offset: float = 0.0,
) -> tuple:
    return (
        scope, str(model_key), _b(window), int(target_position), _b(drawdown),
        _b(gradient), _b(slope), bool(cooling), _b(target_offset), _b(candidate_offset),
    )


def get(key: tuple, windows_obj, mask_obj):
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is None or hit[0] is not windows_obj or hit[1] is not mask_obj:
            _STATS["misses"] += 1
            return None
        _CACHE.move_to_end(key)
        _STATS["hits"] += 1
        return hit[2]


def put(key: tuple, windows_obj, mask_obj, match_set) -> None:
    with _LOCK:
        _CACHE[key] = (windows_obj, mask_obj, match_set)
        _CACHE.move_to_end(key)
        while len(_CACHE) > MAX_ENTRIES:
            _CACHE.popitem(last=False)
