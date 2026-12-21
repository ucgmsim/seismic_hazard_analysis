"""Check the crustal fault reading, the rate matrix and the weighted mean."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from nshmdb.read.fault_sources import FaultSection, Rupture

import nshm_2022 as nshm
from nshm_2022 import crustal_faults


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


def _section(section_id: int, lon: float) -> FaultSection:
    """A vertical fault section that runs north from latitude -41.3."""
    trace = np.array([[lon, -41.3], [lon, -41.2]])
    return FaultSection(section_id, 1, "f", "s", trace, 90, 0, 0, 0, 15)


def test_read_crustal_faults_shares_sections_and_drops_far_ruptures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    near, far = _section(1, 174.8), _section(2, 170.0)
    ruptures = {
        7: Rupture("crustal", 7, 0, 5.0, 0.0, 1.0, 1.0, [far]),
        8: Rupture("crustal", 8, 1, 7.0, 0.0, 1.0, 1.0, [near]),
        9: Rupture("crustal", 9, 2, 8.0, 0.0, 1.0, 1.0, [near, far]),
    }
    db = MagicMock()
    db.__enter__.return_value = db
    db.branches.return_value = pd.DataFrame({"branch_id": [101], "weight": [1.0]})
    db.ruptures.return_value = pd.DataFrame({"fault_rupture_id": list(ruptures)})
    db.rupture.side_effect = ruptures.__getitem__
    monkeypatch.setattr(crustal_faults, "NSHMDB", lambda _: db)
    rate_df = pd.DataFrame(
        {"branch_id": [101] * 3, "fault_rupture_id": [7, 8, 9], "rate": [1, 2, 3]}
    )
    monkeypatch.setattr(pd, "read_sql_query", lambda *_: rate_df)
    site = np.array([-41.25, 174.78, 0.0])

    rupture_set, _ = nshm.read_crustal_faults(Path("unused"), site)

    np.testing.assert_array_equal(rupture_set.ruptures.index, [8, 9])
    np.testing.assert_array_equal(rupture_set.rates, [[2.0, 3.0]])
    for rupture_id in (8, 9):
        row = rupture_set.ruptures.loc[rupture_id]
        faults = ruptures[rupture_id].faults.values()
        assert row["rrup"] == min(f.rrup_distance(site) for f in faults) / 1000
        assert row["rjb"] == min(f.rjb_distance(site) for f in faults) / 1000
