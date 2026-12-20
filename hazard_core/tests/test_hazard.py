"""Tests of `compute_parametric_hazard` against an independent reference."""

import numpy as np
import pytest
from scipy import stats

import hazard_core as hc

from . import synthetic_model as sm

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


def _bad(**changes: np.ndarray) -> dict[str, np.ndarray]:
    inputs = {
        "rates": np.full((N_SRC, N_RUP), 1e-3),
        "ln_mean": np.zeros((N_GMM, N_RUP, N_IM)),
        "std": np.full((N_GMM, N_RUP, N_IM), 0.5),
        "imls": np.geomspace(0.01, 1.0, N_IML),
    }
    return inputs | changes


@pytest.mark.parametrize(
    ("inputs", "match"),
    [
        (_bad(rates=np.full(N_RUP, 1e-3)), "rates must be"),
        (_bad(std=np.full((N_GMM, N_RUP), 0.5)), "same shape"),
        (_bad(ln_mean=np.zeros((N_RUP, N_IM))), "same shape"),
        (_bad(rates=np.full((N_SRC, N_RUP + 1), 1e-3)), "ruptures"),
        (_bad(imls=np.ones((N_IM + 1, N_IML))), "imls must be"),
        (_bad(rates=np.full((N_SRC, N_RUP), -1e-3)), "non-negative"),
        (_bad(rates=np.full((N_SRC, N_RUP), np.nan)), "non-negative"),
        (_bad(ln_mean=np.full((N_GMM, N_RUP, N_IM), np.nan)), "non-finite"),
        (_bad(std=np.zeros((N_GMM, N_RUP, N_IM))), "std <= 0"),
        (_bad(imls=np.array([0.0, 0.1])), "positive"),
    ],
)
def test_invalid_inputs_raise(inputs: dict[str, np.ndarray], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        rupture_set = hc.RuptureSet(inputs["rates"], (inputs["ln_mean"], inputs["std"]))
        hc.compute_parametric_hazard(rupture_set, lambda r: r, inputs["imls"])


def test_non_positive_truncation_level_raises() -> None:
    inputs = _bad()
    rupture_set = hc.RuptureSet(inputs["rates"], (inputs["ln_mean"], inputs["std"]))
    with pytest.raises(ValueError, match="truncation_level"):
        hc.compute_parametric_hazard(
            rupture_set, lambda r: r, inputs["imls"], truncation_level=0.0
        )


@pytest.mark.parametrize("truncation_level", [1.0, 3.0])
def test_truncation_matches_scipy_truncnorm(truncation_level: float) -> None:
    rng = np.random.default_rng(2)
    rupture_set, ln_mean, std = _random_inputs(rng)
    imls = np.logspace(-3, 2, 40)
    hazard = hc.compute_parametric_hazard(
        rupture_set, lambda r: r, imls, truncation_level=truncation_level
    )

    prob = stats.truncnorm.sf(
        np.log(imls)[None, None, None],
        -truncation_level,
        truncation_level,
        loc=ln_mean[..., None],
        scale=std[..., None],
    )  # (GMM, rupture, IM, IML)
    expected = np.einsum("sr,grmi->sgmi", rupture_set.rates, prob)
    np.testing.assert_allclose(hazard, expected, rtol=1e-10, atol=1e-300)


def test_truncation_matches_synthetic_model_fault_set(
    reference_set_curves: dict[str, np.ndarray],
) -> None:
    # One rupture, one IM. The GMM branches change c0 only.
    ln_mean = (
        sm.GMM_BRANCH_C0
        + sm.GMM_C1 * (sm.FAULT_MAGNITUDE - 6.0)
        - sm.GMM_C2 * np.log(np.hypot(sm.FAULT_RRUP, sm.GMM_H))
    )[:, None, None]
    rupture_set = hc.RuptureSet(
        sm.FAULT_RATES[:, None], (ln_mean, np.full_like(ln_mean, sm.GMM_SIGMA))
    )
    hazard = hc.compute_parametric_hazard(
        rupture_set, lambda r: r, sm.IMLS, truncation_level=sm.TRUNCATION_LEVEL
    )
    np.testing.assert_allclose(
        hazard[:, :, 0], reference_set_curves["fault"], rtol=1e-12
    )
