"""Tests of `compute_nonparametric_hazard` against a brute-force loop."""

import numpy as np
import pytest

import hazard_core as hc

N_SRC, N_RUP, N_IM, N_IML = 3, 4, 2, 5


def _identity(r: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return r


@pytest.mark.parametrize("imls_shape", [(N_IML,), (N_IM, N_IML)])
def test_matches_loop_reference(imls_shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(0)
    # Different sample counts per rupture, and rupture 3 has no samples.
    rupture_idx = np.repeat([0, 1, 2], [3, 7, 1])
    rng.shuffle(rupture_idx)
    ims = rng.lognormal(size=(len(rupture_idx), N_IM))
    rates = rng.uniform(1e-4, 1e-2, size=(N_SRC, N_RUP))
    imls = np.sort(rng.uniform(0.1, 3.0, size=imls_shape), axis=-1)
    hazard = hc.compute_nonparametric_hazard(
        hc.RuptureSet(rates, (ims, rupture_idx)), _identity, imls
    )

    imls = np.broadcast_to(imls, (N_IM, N_IML))
    expected = np.zeros((N_SRC, N_IM, N_IML))
    for rup in range(N_RUP):
        rup_ims = ims[rupture_idx == rup]
        if len(rup_ims) == 0:
            continue
        for m in range(N_IM):
            prob = (rup_ims[:, m, None] > imls[m]).mean(axis=0)
            expected[:, m] += rates[:, rup, None] * prob

    assert hazard.shape == (N_SRC, N_IM, N_IML)
    np.testing.assert_allclose(hazard, expected, rtol=1e-12)


def test_hand_example() -> None:
    # One rupture, 4 samples: 3 of them exceed 0.15, 1 exceeds 0.35, none 0.5.
    ims = np.array([[0.1], [0.2], [0.3], [0.4]])
    rupture_set = hc.RuptureSet(np.array([[0.01]]), (ims, np.zeros(4, dtype=int)))
    hazard = hc.compute_nonparametric_hazard(
        rupture_set, _identity, np.array([0.15, 0.35, 0.5])
    )
    np.testing.assert_allclose(hazard, [[[0.0075, 0.0025, 0.0]]], rtol=1e-14)


def _bad(**changes: np.ndarray) -> dict[str, np.ndarray]:
    inputs = {
        "rates": np.full((1, 2), 1e-3),
        "ims": np.ones((3, N_IM)),
        "rupture_idx": np.array([0, 1, 1]),
        "imls": np.array([0.1, 1.0]),
    }
    return inputs | changes


@pytest.mark.parametrize(
    ("inputs", "match"),
    [
        (_bad(rates=np.ones(2)), "source branch"),
        (_bad(ims=np.ones(3)), "sample"),
        (_bad(rupture_idx=np.array([0, 1])), "sample"),
        (_bad(rupture_idx=np.array([0, 1, 2])), "rupture_idx must be"),
        (_bad(rupture_idx=np.array([0.0, 1.0, 1.0])), "rupture_idx must be"),
        (_bad(imls=np.ones((3, 2))), "imls must be"),
        (_bad(rates=np.array([[1e-3, -1.0]])), "non-negative"),
        (_bad(ims=np.full((3, N_IM), np.nan)), "non-finite"),
        (_bad(imls=np.array([0.0, 1.0])), "positive"),
    ],
)
def test_invalid_inputs_raise(inputs: dict[str, np.ndarray], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        rupture_set = hc.RuptureSet(
            inputs["rates"], (inputs["ims"], inputs["rupture_idx"])
        )
        hc.compute_nonparametric_hazard(rupture_set, _identity, inputs["imls"])
