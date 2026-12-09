"""Switch for the exact fast paths of the TYLER hot path (2026-11).

The fast paths -- model-relative offsets memoised across store views, a dense
array lookup (no long DataFrame), input-gradient features computed once per
trajectory, integer scenario ranks / argmin ranking, one emulator pass for
all per-donor members, cached tyler-ens pools -- reproduce the legacy
results bitwise (``tyler/tests/test_fast_path_parity.py``). They are on by
default. :func:`disabled` switches every one of them off for the current
thread of control, which is how the parity test computes the legacy
reference live.
"""

from __future__ import annotations

from contextlib import contextmanager

__all__ = ["enabled", "disabled"]

_ENABLED = True


def enabled() -> bool:
    """True when the exact fast paths are active (default)."""
    return _ENABLED


@contextmanager
def disabled():
    """Run the legacy (pre-speedup) code paths inside the ``with`` block."""
    global _ENABLED
    prev = _ENABLED
    _ENABLED = False
    try:
        yield
    finally:
        _ENABLED = prev
