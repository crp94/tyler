import numpy as np

from tyler.residual import RidgeResidualCorrector


def test_ridge_residual_corrector_learns_additive_residual():
    x = np.arange(6.0)[:, None]
    analogue = np.full(6, 10.0)
    truth = analogue + 2.0 + 3.0 * x[:, 0]
    model = RidgeResidualCorrector.fit(x, analogue, truth, ridge=0.0)
    np.testing.assert_allclose(model.predict(np.array([[6.0]]), np.array([10.0])), [30.0])
