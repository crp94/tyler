"""Center-anchored window extraction from input GMT trajectories.

Transliterated from the frozen
``src/LUT_emulator.py::LUTEmulator._extract_temperature_window``: the
target year sits at ``window_size // 2`` (right of center for even
sizes) and windows overhanging either end of the trajectory are padded
with the edge value.
"""

from __future__ import annotations

import numpy as np

from ..errors import ConfigurationError, DataError

__all__ = ["extract_window"]


def extract_window(
    trajectory: np.ndarray, index: int, window_size: int
) -> tuple[np.ndarray, int]:
    """Extract the ``window_size`` window anchored on ``trajectory[index]``.

    Parameters
    ----------
    trajectory
        1-D array of input temperatures.
    index
        Position of the target year within ``trajectory``.
    window_size
        Number of consecutive years in the window (W >= 1).

    Returns
    -------
    (window, target_position)
        ``window`` is a float64 array of length ``window_size`` with
        ``window[target_position] == trajectory[index]``;
        ``target_position == window_size // 2``. Boundary overhang is
        filled via ``np.pad(mode="edge")``, exactly like the legacy
        emulator.
    """
    if window_size < 1:
        raise ConfigurationError("window_size must be >= 1")
    traj = np.asarray(trajectory, dtype=np.float64)
    if traj.ndim != 1:
        raise DataError(f"trajectory must be 1-D, got shape {traj.shape}")
    if traj.size == 0:
        raise DataError("cannot extract a window from an empty trajectory")
    if not 0 <= index < traj.size:
        raise DataError(
            f"index {index} out of range for trajectory of length {traj.size}"
        )

    target_position = window_size // 2
    start = index - target_position
    end = start + window_size

    left_pad = max(0, -start)
    right_pad = max(0, end - traj.size)
    window = traj[max(0, start) : min(traj.size, end)]
    if left_pad or right_pad:
        window = np.pad(window, (left_pad, right_pad), mode="edge")
    return window, target_position
