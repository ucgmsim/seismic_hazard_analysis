"""Tests of `compute_parametric_excd_prob` against an independent reference."""

from dataclasses import dataclass
from typing import Self

import dask.array as da
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import hazard_core as hc

from . import synthetic_model as sm

N_SRC, N_GMM, N_RUP, N_IM, N_IML = 3, 2, 5, 4, 6


@dataclass
class GmmOutputs:
    """GMM outputs with the rupture as axis 0, so they slice along the ruptures."""

    ln_mean: np.ndarray  # (rupture, GMM branch, IM)
    std: np.ndarray  # (rupture, GMM branch, IM)

    def __len__(self) -> int:
        return len(self.ln_mean)

    def __getitem__(self, key: slice, /) -> Self:
        return type(self)(self.ln_mean[key], self.std[key])


def _identity(r: GmmOutputs) -> tuple[np.ndarray, np.ndarray]:
    # The ruptures are the GMM outputs. Move the rupture axis to (GMM, rupture, IM).
    return np.moveaxis(r.ln_mean, 0, 1), np.moveaxis(r.std, 0, 1)


def _hazard(
    rupture_set: hc.RuptureSet[GmmOutputs],
    imls: np.ndarray,
    truncation_level: float | None = None,
    n_gmm_branches: int = N_GMM,
    n_ims: int = N_IM,
    chunk_size: int | None = None,
) -> np.ndarray:
    excd_prob = hc.compute_parametric_excd_prob(
        rupture_set,
        _identity,
        imls,
        n_gmm_branches=n_gmm_branches,
        n_ims=n_ims,
        truncation_level=truncation_level,
        chunk_size=chunk_size,
    )
    return hc.aggregate_hazard(rupture_set, excd_prob).compute()


def _random_inputs(
    rng: np.random.Generator,
) -> tuple[hc.RuptureSet[GmmOutputs], np.ndarray, np.ndarray]:
    ln_mean = rng.normal(size=(N_GMM, N_RUP, N_IM))
    std = rng.uniform(0.3, 0.9, size=(N_GMM, N_RUP, N_IM))
    rates = rng.uniform(1e-4, 1e-2, size=(N_SRC, N_RUP))
    outputs = GmmOutputs(np.moveaxis(ln_mean, 1, 0), np.moveaxis(std, 1, 0))
    return hc.RuptureSet(rates, outputs), ln_mean, std


@pytest.mark.parametrize("imls_shape", [(N_IML,), (N_IM, N_IML)])
def test_matches_scipy_reference(imls_shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(0)
    rupture_set, ln_mean, std = _random_inputs(rng)
    imls = np.sort(rng.uniform(0.1, 3.0, size=imls_shape), axis=-1)
    hazard = _hazard(rupture_set, imls)

    ln_imls = np.broadcast_to(np.log(imls), (N_IM, N_IML))
    prob = stats.norm.sf(
        ln_imls[None, None], loc=ln_mean[:, :, :, None], scale=std[:, :, :, None]
    )  # (GMM, rupture, IM, IML)
    expected = np.einsum("sr,grmi->sgmi", rupture_set.rates, prob)

    assert hazard.shape == (N_SRC, N_GMM, N_IM, N_IML)
    np.testing.assert_allclose(hazard, expected, rtol=1e-12)


def test_median_iml_gives_half_the_rate() -> None:
    ln_mean = np.array([[[0.5]]])
    rupture_set = hc.RuptureSet(
        np.array([[0.01]]), GmmOutputs(ln_mean, np.array([[[0.7]]]))
    )
    hazard = _hazard(rupture_set, np.exp(np.array([0.5])), n_gmm_branches=1, n_ims=1)
    np.testing.assert_allclose(hazard, [[[[0.005]]]], rtol=1e-14)


def test_curves_are_non_increasing() -> None:
    rng = np.random.default_rng(1)
    rupture_set, _, _ = _random_inputs(rng)
    imls = np.logspace(-3, 2, 40)
    hazard = _hazard(rupture_set, imls)
    assert np.all(np.diff(hazard, axis=-1) <= 0)


def _bad(**changes: np.ndarray) -> dict[str, np.ndarray]:
    inputs = {
        "rates": np.full((N_SRC, N_RUP), 1e-3),
        "ln_mean": np.zeros((N_RUP, N_GMM, N_IM)),
        "std": np.full((N_RUP, N_GMM, N_IM), 0.5),
        "imls": np.geomspace(0.01, 1.0, N_IML),
    }
    return inputs | changes


@pytest.mark.parametrize(
    ("inputs", "match"),
    [
        (_bad(rates=np.full(N_RUP, 1e-3)), "rates must be"),
        (_bad(std=np.full((N_RUP, N_GMM), 0.5)), "must return ln_mean and std"),
        (_bad(ln_mean=np.zeros((N_RUP, N_IM))), "must return ln_mean and std"),
        (_bad(rates=np.full((N_SRC, N_RUP + 1), 1e-3)), "ruptures has"),
        (_bad(imls=np.ones((N_IM + 1, N_IML))), "imls must be"),
        (_bad(rates=np.full((N_SRC, N_RUP), -1e-3)), "non-negative"),
        (_bad(rates=np.full((N_SRC, N_RUP), np.nan)), "non-negative"),
        (_bad(ln_mean=np.full((N_RUP, N_GMM, N_IM), np.nan)), "non-finite"),
        (_bad(std=np.zeros((N_RUP, N_GMM, N_IM))), "std <= 0"),
        (_bad(imls=np.array([0.0, 0.1])), "positive"),
    ],
)
def test_invalid_inputs_raise(inputs: dict[str, np.ndarray], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        rupture_set = hc.RuptureSet(
            inputs["rates"], GmmOutputs(inputs["ln_mean"], inputs["std"])
        )
        _hazard(rupture_set, inputs["imls"])


def test_non_positive_truncation_level_raises() -> None:
    inputs = _bad()
    rupture_set = hc.RuptureSet(
        inputs["rates"], GmmOutputs(inputs["ln_mean"], inputs["std"])
    )
    with pytest.raises(ValueError, match="truncation_level"):
        _hazard(rupture_set, inputs["imls"], truncation_level=0.0)


@pytest.mark.parametrize("truncation_level", [1.0, 3.0])
def test_truncation_matches_scipy_truncnorm(truncation_level: float) -> None:
    rng = np.random.default_rng(2)
    rupture_set, ln_mean, std = _random_inputs(rng)
    imls = np.logspace(-3, 2, 40)
    hazard = _hazard(rupture_set, imls, truncation_level=truncation_level)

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
    )[None, :, None]
    rupture_set = hc.RuptureSet(
        sm.FAULT_RATES[:, None],
        GmmOutputs(ln_mean, np.full_like(ln_mean, sm.GMM_SIGMA)),
    )
    hazard = _hazard(
        rupture_set,
        sm.IMLS,
        truncation_level=sm.TRUNCATION_LEVEL,
        n_gmm_branches=len(sm.GMM_BRANCH_C0),
        n_ims=1,
    )
    np.testing.assert_allclose(
        hazard[:, :, 0], reference_set_curves["fault"], rtol=1e-12
    )


@pytest.mark.parametrize("chunk_size", [1, 2, N_RUP + 3])
def test_chunks_match_one_chunk(chunk_size: int) -> None:
    rng = np.random.default_rng(3)
    rupture_set, _, _ = _random_inputs(rng)
    imls = np.logspace(-3, 2, 10)
    excd_prob = hc.compute_parametric_excd_prob(
        rupture_set,
        _identity,
        imls,
        n_gmm_branches=N_GMM,
        n_ims=N_IM,
        chunk_size=chunk_size,
    )
    assert excd_prob.shape == (N_RUP, N_GMM, N_IM, len(imls))
    assert max(excd_prob.chunks[0]) == min(chunk_size, N_RUP)
    np.testing.assert_allclose(
        hc.aggregate_hazard(rupture_set, excd_prob).compute(),
        _hazard(rupture_set, imls),
        rtol=1e-12,
    )


def test_wrong_shape_in_later_chunk_raises_on_compute() -> None:
    inputs = _bad()
    rupture_set = hc.RuptureSet(
        inputs["rates"], GmmOutputs(inputs["ln_mean"], inputs["std"])
    )

    def gm_pred_fn(r: GmmOutputs) -> tuple[np.ndarray, np.ndarray]:
        # Chunks of 2, 2 and 1 ruptures. The last one has a missing GMM branch.
        ln_mean, std = _identity(r)
        return (ln_mean[:1], std[:1]) if len(r) == 1 else (ln_mean, std)

    excd_prob = hc.compute_parametric_excd_prob(
        rupture_set,
        gm_pred_fn,
        inputs["imls"],
        n_gmm_branches=N_GMM,
        n_ims=N_IM,
        chunk_size=2,
    )
    with pytest.raises(ValueError, match="must return ln_mean and std"):
        excd_prob.compute()


@pytest.mark.parametrize("index", [np.linspace(0.5, 9.5, N_RUP), [4, 0, 3, 1, 2]])
def test_dataframe_is_chunked_by_position(index: list[float]) -> None:
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"ln_mean": rng.normal(size=N_RUP)}, index=index)
    rates = rng.uniform(1e-4, 1e-2, size=(1, N_RUP))

    def gm_pred_fn(chunk_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        ln_mean = chunk_df["ln_mean"].to_numpy()[None, :, None]
        return ln_mean, np.full_like(ln_mean, 0.5)

    rupture_set = hc.RuptureSet(rates, df)
    imls = np.array([0.5, 1.0, 2.0])
    excd_prob = hc.compute_parametric_excd_prob(
        rupture_set, gm_pred_fn, imls, n_gmm_branches=1, n_ims=1, chunk_size=2
    )
    prob = stats.norm.sf(
        np.log(imls), loc=df["ln_mean"].to_numpy()[:, None], scale=0.5
    )  # (rupture, IML)
    np.testing.assert_allclose(excd_prob.compute()[:, 0, 0], prob, rtol=1e-12)
    np.testing.assert_allclose(
        hc.aggregate_hazard(rupture_set, excd_prob).compute()[:, 0, 0],
        rates @ prob,
        rtol=1e-12,
    )


def test_rupture_count_must_match_rates() -> None:
    with pytest.raises(ValueError, match="ruptures has"):
        hc.RuptureSet(np.ones((1, 3)), [0, 1])


def test_output_is_lazy() -> None:
    rupture_set, _, _ = _random_inputs(np.random.default_rng(0))
    calls = []

    def _counting(r: GmmOutputs) -> tuple[np.ndarray, np.ndarray]:
        calls.append(len(r))
        return _identity(r)

    excd_prob = hc.compute_parametric_excd_prob(
        rupture_set,
        _counting,
        np.geomspace(0.1, 3.0, N_IML),
        n_gmm_branches=N_GMM,
        n_ims=N_IM,
        chunk_size=2,
    )
    hazard = hc.aggregate_hazard(rupture_set, excd_prob)
    assert isinstance(excd_prob, da.Array)
    assert isinstance(hazard, da.Array)
    assert not calls
    hazard.compute()
    assert sorted(calls) == [1, 2, 2]
