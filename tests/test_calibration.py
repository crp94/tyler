import numpy as np
import pytest

from tyler.calibration import SplitConformalInterval
from tyler.errors import ConfigurationError


def test_split_conformal_uses_finite_sample_rank_and_symmetric_interval():
    cal = SplitConformalInterval.fit(np.zeros(4), np.array([1.0, -3.0, 2.0, 4.0]), alpha=0.25)
    # ceil((4 + 1) * .75) = 4: the finite-sample conservative radius.
    assert cal.radius == 4.0
    lo, hi = cal.interval(np.array([10.0, 12.0]))
    np.testing.assert_array_equal(lo, [6.0, 8.0])
    np.testing.assert_array_equal(hi, [14.0, 16.0])


def test_split_conformal_rejects_invalid_alpha():
    with pytest.raises(ConfigurationError):
        SplitConformalInterval.fit(np.array([0.0]), np.array([0.0]), alpha=1.0)
