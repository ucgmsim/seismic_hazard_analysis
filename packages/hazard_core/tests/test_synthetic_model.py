"""Checks of the synthetic model reference calculation itself."""

import numpy as np

from . import synthetic_model as sm


def test_low_iml_rate_is_total_rate(
    reference_set_curves: dict[str, np.ndarray],
) -> None:
    # At the lowest IML, all ruptures exceed it inside the truncation, so the
    # set curve equals the total rate of the source branch.
    np.testing.assert_allclose(
        reference_set_curves["fault"][:, :, 0], sm.FAULT_RATES[:, None] * np.ones(2)
    )
    np.testing.assert_allclose(
        reference_set_curves["point"][:, :, 0], sm.POINT_RATES[:, None] * np.ones(2)
    )


def test_curves_decrease_and_reach_zero(
    reference_set_curves: dict[str, np.ndarray],
) -> None:
    for curves in reference_set_curves.values():
        assert np.all(np.diff(curves, axis=-1) <= 1e-18)
        np.testing.assert_array_equal(curves[..., -1], 0.0)


def test_higher_c0_gives_more_hazard(
    reference_set_curves: dict[str, np.ndarray],
) -> None:
    for curves in reference_set_curves.values():
        assert np.all(curves[:, 1] >= curves[:, 0])


def test_combination_mean_equals_sum_of_set_means(
    reference_set_curves: dict[str, np.ndarray],
) -> None:
    # The mean is linear in rates (plan, core "Statistics helpers"). This also checks
    # that the combinations couple the GMM branch across rupture sets: the
    # GMM-weighted mean of each set must use the same GMM weights.
    rates, weights = sm.reference_combinations(reference_set_curves)
    assert rates.shape == (8, len(sm.IMLS))
    np.testing.assert_allclose(weights.sum(), 1.0)
    np.testing.assert_allclose(
        weights @ rates,
        np.einsum(
            "s,g,sgl->l",
            sm.FAULT_WEIGHTS,
            sm.GMM_BRANCH_WEIGHTS,
            reference_set_curves["fault"],
        )
        + np.einsum(
            "s,g,sgl->l",
            sm.POINT_WEIGHTS,
            sm.GMM_BRANCH_WEIGHTS,
            reference_set_curves["point"],
        ),
        rtol=1e-12,
    )


def test_point_rrup() -> None:
    # Mw 7.0: A = 1000 km2 and W = sqrt(1000 / 1.3) = 27.7 km. W is clipped to
    # 20 km, so ztor = 10 - 10 = 0 and rrup = 50 km.
    # Mw 5.0: A = 10 km2 and W = sqrt(10 / 1.3) = 2.7735 km, so
    # ztor = 10 - 1.3868 = 8.6132 km and rrup = sqrt(2500 + 8.6132**2) = 50.7365 km.
    np.testing.assert_allclose(
        sm.point_rrup(np.array([5.0, 7.0])), [50.7365, 50.0], atol=1e-4
    )
