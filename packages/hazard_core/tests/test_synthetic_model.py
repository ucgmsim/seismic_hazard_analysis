"""Checks of the synthetic model reference calculation itself."""

import numpy as np
import pytest

from . import synthetic_model as sm


@pytest.fixture(scope="module")
def set_curves() -> dict[str, np.ndarray]:
    return sm.reference_set_curves()


def test_low_iml_rate_is_total_rate(set_curves: dict[str, np.ndarray]) -> None:
    # At the lowest IML, all ruptures exceed it inside the truncation, so the
    # set curve equals the total rate of the source branch.
    np.testing.assert_allclose(
        set_curves["fault"][:, :, 0], sm.FAULT_RATES[:, None] * np.ones(2)
    )
    np.testing.assert_allclose(
        set_curves["point"][:, :, 0], sm.POINT_RATES[:, None] * np.ones(2)
    )


def test_curves_decrease_and_reach_zero(set_curves: dict[str, np.ndarray]) -> None:
    for curves in set_curves.values():
        assert np.all(np.diff(curves, axis=-1) <= 1e-18)
        np.testing.assert_array_equal(curves[..., -1], 0.0)


def test_higher_c0_gives_more_hazard(set_curves: dict[str, np.ndarray]) -> None:
    for curves in set_curves.values():
        assert np.all(curves[:, 1] >= curves[:, 0])


def test_combination_mean_equals_sum_of_set_means(
    set_curves: dict[str, np.ndarray],
) -> None:
    # The mean is linear in rates (plan section 3.3, step 5). This also checks
    # that the combinations couple the GMM branch across rupture sets: the
    # GMM-weighted mean of each set must use the same GMM weights.
    rates, weights = sm.reference_combinations(set_curves)
    assert rates.shape == (8, len(sm.IMLS))
    np.testing.assert_allclose(weights.sum(), 1.0)
    np.testing.assert_allclose(
        weights @ rates,
        np.einsum(
            "s,g,sgl->l", sm.FAULT_WEIGHTS, sm.GMM_BRANCH_WEIGHTS, set_curves["fault"]
        )
        + np.einsum(
            "s,g,sgl->l", sm.POINT_WEIGHTS, sm.GMM_BRANCH_WEIGHTS, set_curves["point"]
        ),
        rtol=1e-12,
    )
