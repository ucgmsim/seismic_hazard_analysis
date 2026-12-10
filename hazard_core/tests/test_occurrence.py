"""Phase 3 gate: the exact NB closed form agrees with a direct sum of the NB
series, as in OpenQuake ``NegativeBinomialTOM.get_probability_no_exceedance``."""

import dataclasses

import numpy as np
import pytest
from scipy import stats

from hazard_core.kernel import rupture_set_curves
from hazard_core.occurrence import NegativeBinomial, Poisson

from . import synthetic_model as sm
from .test_kernel import GMMS, SITE, point_set

N_BRANCH, N_RUPTURE, N_IML, N_GROUP = 3, 12, 6, 4


@pytest.fixture(scope="module")
def inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    rates = rng.uniform(0.0, 0.2, (N_BRANCH, N_RUPTURE))
    # Ruptures 0 and 1 are Poisson. The others are in 4 groups.
    group = np.array([-1, -1, 0, 0, 0, 1, 1, 2, 3, 3, 3, 3])
    dispersion = rng.uniform(0.05, 3.0, (N_BRANCH, N_GROUP))
    poe = np.sort(rng.uniform(0.0, 1.0, (N_RUPTURE, N_IML)), axis=1)[:, ::-1]
    return rates, group, dispersion, poe


def direct_nb_rate(mean: float, alpha: float, p_group: float, time: float) -> float:
    """-ln(PNE) / T from a direct sum of the NB series.

    The sum stops where the NB survival function is less than 1e-18.
    """
    tau = 1.0 / alpha
    theta = tau / (tau + mean * time)
    counts = np.arange(int(stats.nbinom.isf(1e-18, tau, theta)) + 1)
    pne = np.sum(stats.nbinom.pmf(counts, tau, theta) * (1.0 - p_group) ** counts)
    return -np.log(pne) / time


@pytest.mark.parametrize("time", [1.0, 50.0])
def test_closed_form_agrees_with_the_nb_series(
    inputs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], time: float
) -> None:
    rates, group, dispersion, poe = inputs
    curves = NegativeBinomial(group, dispersion, time).set_curves(
        rates, np.arange(N_RUPTURE), poe
    )
    poisson = group < 0
    expected = rates[:, poisson] @ poe[poisson]
    for b in range(N_BRANCH):
        for k in range(N_GROUP):
            members = group == k
            mean = rates[b, members].sum()
            for level in range(N_IML):
                p_group = rates[b, members] @ poe[members, level] / mean
                expected[b, level] += direct_nb_rate(
                    mean, dispersion[b, k], p_group, time
                )
    np.testing.assert_allclose(curves, expected, rtol=1e-10)
    # The NB rate is less than the Poisson rate.
    assert np.all(curves < Poisson().set_curves(rates, np.arange(N_RUPTURE), poe))


def test_removed_ruptures_do_not_change_the_mean_rate(
    inputs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    # A rupture that is not in the index does not exceed any IML. This is the
    # same as a rupture with P = 0.
    rates, group, dispersion, poe = inputs
    model = NegativeBinomial(group, dispersion, 10.0)
    index = np.array([0, 2, 3, 5, 8, 9])
    masked = np.zeros_like(poe)
    masked[index] = poe[index]
    np.testing.assert_allclose(
        model.set_curves(rates, index, poe[index]),
        model.set_curves(rates, np.arange(N_RUPTURE), masked),
        rtol=1e-14,
    )


def test_small_dispersion_is_poisson(
    inputs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    rates, group, _, poe = inputs
    index = np.arange(N_RUPTURE)
    np.testing.assert_allclose(
        NegativeBinomial(group, np.full((N_BRANCH, N_GROUP), 1e-9)).set_curves(
            rates, index, poe
        ),
        Poisson().set_curves(rates, index, poe),
        rtol=1e-8,
    )


def test_rupture_set_with_one_nb_group() -> None:
    # All point ruptures of the synthetic model are in one group, so the NB
    # rate is ln(1 + α T λ) / (α T), where λ is the Poisson rate.
    poisson_set = point_set()
    alpha, time = np.array([[0.5], [2.0]]), 1.0
    nb_set = dataclasses.replace(
        poisson_set,
        occurrence=NegativeBinomial(
            np.zeros(len(poisson_set), dtype=np.int64), alpha, time
        ),
    )
    curves = [
        rupture_set_curves(rupture_set, SITE, GMMS, "PGA", sm.IMLS, sm.TRUNCATION_LEVEL)
        for rupture_set in (poisson_set, nb_set)
    ]
    np.testing.assert_allclose(
        curves[1],
        np.log1p(alpha[:, :, None] * time * curves[0]) / (alpha[:, :, None] * time),
    )


def test_nb_shapes_are_checked() -> None:
    with pytest.raises(ValueError, match="dispersion must have the shape"):
        NegativeBinomial(np.array([0, 1, 1]), np.ones((2, 3)))
    with pytest.raises(ValueError, match="positive"):
        NegativeBinomial(np.array([0, 1, 1]), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="do not agree"):
        dataclasses.replace(
            point_set(), occurrence=NegativeBinomial(np.array([0, 0]), np.ones((2, 1)))
        )
