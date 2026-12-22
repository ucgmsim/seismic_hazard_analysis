"""Check the fault and DS readers, the rate matrix and the weighted mean."""

from pathlib import Path
from unittest.mock import MagicMock

import gm_models as gmm
import numpy as np
import pandas as pd
import pytest
from nshmdb.read.fault_sources import FaultSection, Rupture

import nshm_2022 as nshm
from nshm_2022 import ds, faults

TectType = gmm.constants.TectType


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


def _db(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """A fake NSHMDB with one crustal branch and two coupled interface branches."""
    db = MagicMock()
    db.__enter__.return_value = db
    db.branches.return_value = pd.DataFrame(
        {
            "branch_id": [101, 201, 202, 301],
            "ds_rate_set_id": [101, 201, 202, 301],
            "component": ["crustal", "hikurangi", "hikurangi", "puysegur"],
            "weight": [1.0, 0.4, 0.6, 1.0],
        }
    )
    db.paths.return_value = pd.DataFrame(
        {"hikurangi_branch_id": [201, 202], "puysegur_branch_id": [301, 301]}
    )
    monkeypatch.setattr(faults, "NSHMDB", lambda _: db)
    monkeypatch.setattr(ds, "NSHMDB", lambda _: db)
    return db


def test_read_faults_shares_sections_and_drops_far_ruptures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    near, far = _section(1, 174.8), _section(2, 170.0)
    ruptures = {
        7: Rupture("crustal", 7, 0, 5.0, 0.0, 1.0, 1.0, [far]),
        8: Rupture("crustal", 8, 1, 7.0, 0.0, 1.0, 1.0, [near]),
        9: Rupture("crustal", 9, 2, 8.0, 0.0, 1.0, 1.0, [near, far]),
    }
    db = _db(monkeypatch)
    db.ruptures.return_value = pd.DataFrame(
        {"fault_rupture_id": list(ruptures), "rate": [1.0, 2.0, 3.0]}
    )
    db.rupture.side_effect = ruptures.__getitem__
    site = np.array([-41.25, 174.78, 0.0])

    rupture_set, _ = nshm.read_faults(Path("unused"), site, TectType.ACTIVE_SHALLOW)

    np.testing.assert_array_equal(rupture_set.ruptures.index, [8, 9])
    np.testing.assert_array_equal(rupture_set.rates, [[2.0, 3.0]])
    for rupture_id in (8, 9):
        row = rupture_set.ruptures.loc[rupture_id]
        parts = ruptures[rupture_id].faults.values()
        assert row["rrup"] == min(f.rrup_distance(site) for f in parts) / 1000
        assert row["rjb"] == min(f.rjb_distance(site) for f in parts) / 1000


def test_read_ds_couples_branches_merges_and_drops_far_ruptures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _ds_ruptures(branch_id: int) -> pd.DataFrame:
        # Two nodal planes at the site (depth 30 km) and one far DS source.
        source_id = 2 if branch_id == 301 else 1
        return pd.DataFrame(
            {
                "ds_source_id": source_id,
                "lon": [174.78, 174.78, 160.0],
                "lat": -41.25 if source_id == 1 else -41.0,
                "lower_seismogenic_depth": 40.0,
                "magnitude": 6.0,
                "dip": 45.0,
                "rake": 90.0,
                "hypocentre_depth": 30.0,
                "rate": [branch_id, branch_id, 1.0],
            }
        )

    _db(monkeypatch).ds_ruptures.side_effect = _ds_ruptures
    site = np.array([-41.25, 174.78, 0.0])

    rupture_set, weights = nshm.read_ds(
        Path("unused"), site, TectType.SUBDUCTION_INTERFACE
    )

    np.testing.assert_array_equal(weights, [0.4, 0.6])
    assert rupture_set.ruptures["rrup"].iloc[0] == 30.0
    assert len(rupture_set.ruptures) == 2
    np.testing.assert_array_equal(rupture_set.rates, [[402, 602], [404, 602]])
