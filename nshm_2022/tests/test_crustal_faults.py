"""Check the rate matrix and the weighted mean of the crustal fault hazard."""

import numpy as np
import pandas as pd

import nshm_2022 as nshm


def test_build_rates_fills_missing_with_zero() -> None:
    rate_df = pd.DataFrame(
        {
            "branch_id": [102, 101, 102],
            "fault_rupture_id": [7, 9, 9],
            "rate": [1.0, 2.0, 3.0],
        }
    )
    rates = nshm.build_rates(rate_df, np.array([101, 102]), np.array([7, 9]))
    np.testing.assert_array_equal(rates, [[0.0, 2.0], [1.0, 3.0]])


def test_weighted_mean() -> None:
    # (source branch = 2, GMM branch = 2, IM = 1, IML = 1)
    hazard = np.array([[[[1.0]], [[2.0]]], [[[3.0]], [[4.0]]]])
    mean = nshm.weighted_mean(hazard, np.array([0.25, 0.75]), np.array([0.5, 0.5]))
    np.testing.assert_allclose(mean, [[0.25 * 1.5 + 0.75 * 3.5]])
