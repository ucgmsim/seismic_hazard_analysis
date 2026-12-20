"""Tests of `compute_parametric_hazard` against an independent reference."""

import numpy as np
import pytest
from scipy import stats

import hazard_core as hc

N_SRC, N_GMM, N_RUP, N_IM, N_IML = 3, 2, 5, 4, 6


def _random_inputs(
    rng: np.random.Generator,
) -> tuple[hc.RuptureSet[tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    ln_mean = rng.normal(size=(N_GMM, N_RUP, N_IM))
    std = rng.uniform(0.3, 0.9, size=(N_GMM, N_RUP, N_IM))
    rates = rng.uniform(1e-4, 1e-2, size=(N_SRC, N_RUP))
    # The ruptures are the GMM outputs, so gm_pred_fn is the identity.
    return hc.RuptureSet(rates, (ln_mean, std)), ln_mean, std


@pytest.mark.parametrize("imls_shape", [(N_IML,), (N_IM, N_IML)])
def test_matches_scipy_reference(imls_shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(0)
    rupture_set, ln_mean, std = _random_inputs(rng)
    imls = np.sort(rng.uniform(0.1, 3.0, size=imls_shape), axis=-1)
    hazard = hc.compute_parametric_hazard(rupture_set, lambda r: r, imls)

    ln_imls = np.broadcast_to(np.log(imls), (N_IM, N_IML))
    prob = stats.norm.sf(
        ln_imls[None, None], loc=ln_mean[:, :, :, None], scale=std[:, :, :, None]
    )  # (GMM, rupture, IM, IML)
    expected = np.einsum("sr,grmi->sgmi", rupture_set.rates, prob)

    assert hazard.shape == (N_SRC, N_GMM, N_IM, N_IML)
    np.testing.assert_allclose(hazard, expected, rtol=1e-12)


def test_median_iml_gives_half_the_rate() -> None:
    ln_mean = np.array([[[0.5]]])
    rupture_set = hc.RuptureSet(np.array([[0.01]]), (ln_mean, np.array([[[0.7]]])))
    hazard = hc.compute_parametric_hazard(
        rupture_set, lambda r: r, np.exp(np.array([0.5]))
    )
    np.testing.assert_allclose(hazard, [[[[0.005]]]], rtol=1e-14)


def test_curves_are_non_increasing() -> None:
    rng = np.random.default_rng(1)
    rupture_set, _, _ = _random_inputs(rng)
    imls = np.logspace(-3, 2, 40)
    hazard = hc.compute_parametric_hazard(rupture_set, lambda r: r, imls)
    assert np.all(np.diff(hazard, axis=-1) <= 0)
