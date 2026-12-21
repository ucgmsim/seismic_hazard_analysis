"""Tests of `compute_nonparametric_excd_prob` against a brute-force loop."""

from collections.abc import Callable

import dask.array as da
import numpy as np
import pandas as pd
import pytest

import hazard_core as hc

N_SRC, N_RUP, N_IM, N_IML = 3, 4, 2, 5


def _samples(ims: np.ndarray, rupture_idx: np.ndarray, n_rup: int) -> list[np.ndarray]:
    """Return the IM samples of each rupture, one (sample, IM) array per rupture."""
    return [ims[rupture_idx == rup] for rup in range(n_rup)]


def _from_samples(
    chunk: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the samples of a chunk, with chunk-local rupture indices."""
    return (
        np.concatenate(chunk),
        np.repeat(np.arange(len(chunk)), [len(c) for c in chunk]),
    )


def _hazard(
    rupture_set: hc.RuptureSet[list[np.ndarray]],
    imls: np.ndarray,
    n_ims: int = N_IM,
    chunk_size: int | None = None,
    gm_pred_fn: Callable[
        [list[np.ndarray]], tuple[np.ndarray, np.ndarray]
    ] = _from_samples,
) -> np.ndarray:
    excd_prob = hc.compute_nonparametric_excd_prob(
        rupture_set, gm_pred_fn, imls, n_ims=n_ims, chunk_size=chunk_size
    )
    return hc.aggregate_hazard(rupture_set, excd_prob).compute()


@pytest.mark.parametrize("imls_shape", [(N_IML,), (N_IM, N_IML)])
def test_matches_loop_reference(imls_shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(0)
    # Different sample counts per rupture, and rupture 3 has no samples.
    rupture_idx = np.repeat([0, 1, 2], [3, 7, 1])
    rng.shuffle(rupture_idx)
    ims = rng.lognormal(size=(len(rupture_idx), N_IM))
    rates = rng.uniform(1e-4, 1e-2, size=(N_SRC, N_RUP))
    imls = np.sort(rng.uniform(0.1, 3.0, size=imls_shape), axis=-1)
    hazard = _hazard(hc.RuptureSet(rates, _samples(ims, rupture_idx, N_RUP)), imls)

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
    rupture_set = hc.RuptureSet(np.array([[0.01]]), [ims])
    hazard = _hazard(rupture_set, np.array([0.15, 0.35, 0.5]), n_ims=1)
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
        (_bad(rates=np.ones((1, 3))), "ruptures has"),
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
        # Two dummy ruptures. The gm_pred_fn returns the bad samples.
        rupture_set = hc.RuptureSet(inputs["rates"], [None, None])
        _hazard(
            rupture_set,
            inputs["imls"],
            gm_pred_fn=lambda _: (inputs["ims"], inputs["rupture_idx"]),
        )


def _random_samples(rng: np.random.Generator) -> tuple[np.ndarray, list, np.ndarray]:
    rupture_idx = np.repeat([0, 1, 3], [2, 5, 4])  # rupture 2 has no samples
    ims = rng.lognormal(size=(len(rupture_idx), N_IM))
    rates = rng.uniform(1e-4, 1e-2, size=(N_SRC, N_RUP))
    return rates, _samples(ims, rupture_idx, N_RUP), np.geomspace(0.1, 3.0, N_IML)


@pytest.mark.parametrize("chunk_size", [1, 2, N_RUP + 3])
def test_chunks_match_one_chunk(chunk_size: int) -> None:
    rates, samples, imls = _random_samples(np.random.default_rng(1))
    rupture_set = hc.RuptureSet(rates, samples)
    excd_prob = hc.compute_nonparametric_excd_prob(
        rupture_set, _from_samples, imls, n_ims=N_IM, chunk_size=chunk_size
    )
    assert excd_prob.shape == (N_RUP, N_IM, N_IML)
    assert max(excd_prob.chunks[0]) == min(chunk_size, N_RUP)
    np.testing.assert_allclose(
        hc.aggregate_hazard(rupture_set, excd_prob).compute(),
        _hazard(rupture_set, imls),
        rtol=1e-12,
    )


def test_list_of_dataframes_with_empty_rupture() -> None:
    rates, samples, imls = _random_samples(np.random.default_rng(2))
    dfs = [pd.DataFrame(s, columns=list("ab")) for s in samples]

    def gm_pred_fn(chunk: list[pd.DataFrame]) -> tuple[np.ndarray, np.ndarray]:
        return (
            pd.concat(chunk)[["a", "b"]].to_numpy(),
            np.repeat(np.arange(len(chunk)), [len(df) for df in chunk]),
        )

    np.testing.assert_allclose(
        _hazard(hc.RuptureSet(rates, dfs), imls, chunk_size=2, gm_pred_fn=gm_pred_fn),
        _hazard(hc.RuptureSet(rates, samples), imls),
        rtol=1e-12,
    )


def test_output_is_lazy() -> None:
    rates, samples, imls = _random_samples(np.random.default_rng(1))
    rupture_set = hc.RuptureSet(rates, samples)
    calls = []

    def _counting(chunk: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        calls.append(len(chunk))
        return _from_samples(chunk)

    excd_prob = hc.compute_nonparametric_excd_prob(
        rupture_set, _counting, imls, n_ims=N_IM, chunk_size=3
    )
    hazard = hc.aggregate_hazard(rupture_set, excd_prob)
    assert isinstance(excd_prob, da.Array)
    assert isinstance(hazard, da.Array)
    assert not calls
    hazard.compute()
    assert sorted(calls) == [1, 3]
