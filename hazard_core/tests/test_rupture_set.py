"""Checks of the rupture set and the structures of arrays."""

import numpy as np
import pytest

from hazard_core.distances import Distances
from hazard_core.ruptures import (
    FaultRuptures,
    PointRuptures,
    RuptureParameters,
    RuptureSet,
)


def point_block(n: int) -> PointRuptures:
    return PointRuptures.from_hypocentres(
        lat=-41.0,
        lon=174.0,
        hypo_depth=10.0,
        mag=np.linspace(5.0, 6.0, n),
        strike=0.0,
        dip=90.0,
        rake=0.0,
        area=10.0,
        aspect_ratio=1.0,
        upper_seismogenic_depth=0.0,
        lower_seismogenic_depth=20.0,
    )


def test_rupture_set_joins_the_blocks_in_order() -> None:
    blocks = (point_block(3), point_block(2))
    rupture_set = RuptureSet("test", blocks, np.ones((4, 5)))
    assert len(rupture_set) == 5
    np.testing.assert_array_equal(
        rupture_set.parameters.mag,
        np.concatenate([blocks[0].parameters.mag, blocks[1].parameters.mag]),
    )


@pytest.mark.parametrize(
    "rates", [np.ones((2, 4)), np.ones(3), -np.ones((1, 3)), np.full((1, 3), np.nan)]
)
def test_rupture_set_checks_the_rates(rates: np.ndarray) -> None:
    with pytest.raises(ValueError, match="rates"):
        RuptureSet("test", (point_block(3),), rates)


def test_take_and_concatenate() -> None:
    distances = Distances(
        rrup=np.arange(4.0), rjb=np.arange(4.0), rx=np.arange(4.0), ry0=np.arange(4.0)
    )
    taken = distances.take(np.array([3, 1]))
    np.testing.assert_array_equal(taken.rx, [3.0, 1.0])
    joined = Distances.concatenate([taken, distances])
    assert len(joined) == 6
    with pytest.raises(ValueError, match="1-D arrays of one length"):
        Distances(
            rrup=np.arange(4.0),
            rjb=np.arange(3.0),
            rx=np.arange(4.0),
            ry0=np.arange(4.0),
        )


def test_fault_ruptures_check_the_indices() -> None:
    bounds = point_block(1).plane_bounds
    with pytest.raises(ValueError, match="section_index"):
        FaultRuptures(
            plane_bounds=bounds,
            section_planes=np.array([0, 1]),
            section_index=np.array([1]),
            rupture_sections=np.array([0, 1]),
            mag=np.array([6.0]),
            rake=np.array([0.0]),
        )
    with pytest.raises(ValueError, match="rupture_sections"):
        FaultRuptures(
            plane_bounds=bounds,
            section_planes=np.array([0, 1]),
            section_index=np.array([0]),
            rupture_sections=np.array([0, 0, 1]),
            mag=np.array([6.0, 6.0]),
            rake=np.array([0.0, 0.0]),
        )
    assert isinstance(point_block(2).parameters, RuptureParameters)
