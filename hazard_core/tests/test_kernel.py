"""Phase 3 gate: the core set curves of the synthetic model agree with the
reference numerical integration of the hazard integral."""

import dataclasses
import math
from collections.abc import Callable

import numpy as np
import pyproj
import pytest

from hazard_core import projection
from hazard_core.distances import Distances
from hazard_core.gmm import GMMResult
from hazard_core.kernel import (
    exceedance_probability,
    rupture_contexts,
    rupture_set_curves,
)
from hazard_core.ruptures import (
    CScalingMSR,
    FaultRuptures,
    PointRuptures,
    RuptureParameters,
    RuptureSet,
)
from hazard_core.site import Site

from . import synthetic_model as sm

_TO_WGS84 = pyproj.Transformer.from_crs(2193, 4326)
SITE_NZTM = np.array([5_430_000.0, 1_760_000.0])
SITE = Site(*_TO_WGS84.transform(*SITE_NZTM), vs30=400.0, z1pt0=100.0, z2pt5=1.0)
# Magnitude bins of the point source. The midpoint rule on these bins has a
# relative error of less than 1e-6. The largest error is at the IML where the
# truncation of the GMM distribution puts a kink in the integrand.
N_BINS = 8000


@dataclasses.dataclass(frozen=True)
class ToyGMM:
    """The toy GMM of the synthetic model, as a core GroundMotionModel."""

    c0: float

    def evaluate(
        self, ruptures: RuptureParameters, distances: Distances, site: Site, imt: str
    ) -> GMMResult:
        ln_mean = (
            self.c0
            + sm.GMM_C1 * (ruptures.mag - 6.0)
            - sm.GMM_C2 * np.log(np.hypot(distances.rrup, sm.GMM_H))
        )
        sigma = np.full_like(ln_mean, sm.GMM_SIGMA)
        return GMMResult(
            ln_mean=ln_mean, std_total=sigma, std_inter=sigma, std_intra=sigma
        )


GMMS = [ToyGMM(c0) for c0 in sm.GMM_BRANCH_C0]


def fault_set() -> RuptureSet:
    # One vertical plane, 10 km east of the site, from 20 km south to 20 km
    # north of it and from 0 to 15 km depth: rrup = 10 km.
    east, depth = SITE_NZTM[1] + sm.FAULT_RRUP * 1e3, 15e3
    north = SITE_NZTM[0] + np.array([-20e3, 20e3])
    bounds = np.array(
        [
            [north[0], east, 0.0],
            [north[1], east, 0.0],
            [north[1], east, depth],
            [north[0], east, depth],
        ]
    )
    ruptures = FaultRuptures(
        plane_bounds=bounds[None],
        section_planes=np.array([0, 1]),
        section_index=np.array([0]),
        rupture_sections=np.array([0, 1]),
        mag=np.array([sm.FAULT_MAGNITUDE]),
        rake=np.array([0.0]),
    )
    return RuptureSet("synthetic", (ruptures,), sm.FAULT_RATES[:, None])


def point_set() -> RuptureSet:
    # The truncated Gutenberg-Richter MFD in N_BINS bins. Each bin has its
    # exact probability and a rupture at its midpoint.
    edges = np.linspace(sm.POINT_MMIN, sm.POINT_MMAX, N_BINS + 1)
    cdf = (1.0 - np.exp(-sm.POINT_BETA * (edges - sm.POINT_MMIN))) / (
        1.0 - np.exp(-sm.POINT_BETA * (sm.POINT_MMAX - sm.POINT_MMIN))
    )
    mags = (edges[:-1] + edges[1:]) / 2.0
    lat, lon = _TO_WGS84.transform(
        SITE_NZTM[0], SITE_NZTM[1] + sm.POINT_EPICENTRAL_DISTANCE * 1e3
    )
    # The geographic strike that is NZTM north at the epicentre.
    strike = -projection.nztm_bearing(lat, lon, 0.0)
    ruptures = PointRuptures.from_hypocentres(
        lat=lat,
        lon=lon,
        hypo_depth=sm.POINT_HYPO_DEPTH,
        mag=mags,
        strike=strike,
        dip=90.0,
        rake=0.0,
        area=CScalingMSR(sm.POINT_MSR_C).median_area(mags, np.zeros_like(mags)),
        aspect_ratio=sm.POINT_ASPECT_RATIO,
        upper_seismogenic_depth=sm.POINT_USD,
        lower_seismogenic_depth=sm.POINT_LSD,
    )
    return RuptureSet(
        "synthetic", (ruptures,), sm.POINT_RATES[:, None] * np.diff(cdf)[None]
    )


@pytest.fixture(scope="module")
def reference() -> dict[str, np.ndarray]:
    return sm.reference_set_curves()


@pytest.mark.parametrize(
    ("name", "build"), [("fault", fault_set), ("point", point_set)]
)
def test_set_curves_agree_with_the_reference(
    reference: dict[str, np.ndarray], name: str, build: Callable[[], RuptureSet]
) -> None:
    curves = rupture_set_curves(
        build(), SITE, GMMS, "PGA", sm.IMLS, sm.TRUNCATION_LEVEL
    )
    assert curves.shape == reference[name].shape
    np.testing.assert_allclose(
        curves, reference[name], rtol=1e-6, atol=1e-12 * reference[name].max()
    )


def test_point_rrup_is_the_reference_rrup() -> None:
    rupture_set = point_set()
    contexts = rupture_contexts(rupture_set, SITE)
    np.testing.assert_allclose(
        contexts.distances.rrup, sm.point_rrup(contexts.parameters.mag), rtol=1e-9
    )


def test_max_distance_removes_ruptures(reference: dict[str, np.ndarray]) -> None:
    # The fault is at 10 km and the point source at 50 km or more.
    for name, build in [("fault", fault_set), ("point", point_set)]:
        curves = rupture_set_curves(
            build(),
            SITE,
            GMMS,
            "PGA",
            sm.IMLS,
            sm.TRUNCATION_LEVEL,
            lambda mag: np.full_like(mag, 30.0),
        )
        expected = (
            reference[name] if name == "fault" else np.zeros_like(reference[name])
        )
        np.testing.assert_allclose(curves, expected, rtol=1e-12)


def test_zero_rate_ruptures_are_removed() -> None:
    rupture_set = point_set()
    rates = rupture_set.rates.copy()
    rates[:, ::2] = 0.0
    contexts = rupture_contexts(dataclasses.replace(rupture_set, rates=rates), SITE)
    np.testing.assert_array_equal(contexts.index, np.arange(1, N_BINS, 2))


def test_exceedance_probability() -> None:
    def survival(x: float) -> float:
        return 0.5 * math.erfc(x / math.sqrt(2.0))

    result = GMMResult(
        ln_mean=np.array([0.0]),
        std_total=np.array([1.0]),
        std_inter=np.ones(1),
        std_intra=np.ones(1),
    )
    epsilons = [-5.0, -3.0, -1.0, 0.0, 1.0, 3.0, 5.0]
    imls = np.exp(np.array(epsilons))
    np.testing.assert_allclose(
        exceedance_probability(result, imls, np.inf)[0],
        [survival(x) for x in epsilons],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        exceedance_probability(result, imls, 3.0)[0],
        [1.0, 1.0]
        + [
            (survival(x) - survival(3.0)) / (1.0 - 2.0 * survival(3.0))
            for x in epsilons[2:5]
        ]
        + [0.0, 0.0],
        rtol=1e-12,
        atol=1e-15,
    )
    with pytest.raises(ValueError, match="truncation level"):
        exceedance_probability(result, imls, 0.0)
