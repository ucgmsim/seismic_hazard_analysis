"""Phase 1 gate: distances agree with source_modelling and hand calculations."""

import warnings

import numpy as np
import pyproj
import pytest
from source_modelling import sources

from hazard_core import projection
from hazard_core.distances import fault_distances, plane_rrup_rjb, point_distances
from hazard_core.ruptures import FaultRuptures, PointRuptures
from hazard_core.site import Site

_TO_WGS84 = pyproj.Transformer.from_crs(2193, 4326)
ORIGIN_NZTM = np.array([5_180_000.0, 1_570_000.0])


def nztm_to_lat_lon(northing_easting: np.ndarray) -> np.ndarray:
    lat, lon = _TO_WGS84.transform(northing_easting[..., 0], northing_easting[..., 1])
    return np.stack([lat, lon], axis=-1)


def site_at(offset_km: np.ndarray) -> Site:
    lat, lon = nztm_to_lat_lon(ORIGIN_NZTM + np.asarray(offset_km) * 1e3)
    return Site(lat=lat, lon=lon, vs30=400.0, z1pt0=100.0, z2pt5=1.0)


def sites_around(n: int, radius_km: float, seed: int) -> list[Site]:
    rng = np.random.default_rng(seed)
    return [site_at(offset) for offset in rng.uniform(-radius_km, radius_km, (n, 2))]


def trace_fault(
    trace_km: list[tuple[float, float]],
    dtop: float,
    dbottom: float,
    dip: float,
    dip_dir: float,
) -> sources.Fault:
    """A fault from a trace of (north, east) offsets in km from the origin."""
    trace = nztm_to_lat_lon(ORIGIN_NZTM + np.array(trace_km) * 1e3)
    return sources.Fault.from_trace_points(
        trace, dtop=dtop, dbottom=dbottom, dip=dip, dip_dir_nztm=dip_dir
    )


def site_lat_lon_depth(site: Site) -> np.ndarray:
    return np.array([site.lat, site.lon, 0.0])


# Sections with different strikes, dips and dip directions. Section 3 runs
# against the general strike of sections 0 to 2, so GC2 reverses it in a
# rupture with them.
SECTIONS = [
    trace_fault([(0, 0), (10, 2), (20, 1)], 0.0, 15.0, 60.0, 90.0),
    trace_fault([(20, 1), (30, 5)], 2.0, 17.0, 90.0, 0.0),
    trace_fault([(31, 6), (38, 12), (45, 14), (52, 13)], 0.0, 12.0, 45.0, 120.0),
    trace_fault([(70, 30), (58, 20)], 1.0, 10.0, 75.0, 305.0),
    trace_fault([(-5, -5), (-6, 8)], 0.0, 20.0, 30.0, 180.0),
]
RUPTURES = [
    [0],
    [1],
    [2],
    [3],
    [4],
    [0, 1],
    [1, 0],
    [0, 1, 2],
    [2, 3],
    [0, 1, 2, 3],
    [4, 0, 3],
]


@pytest.fixture(scope="module")
def fault_ruptures() -> FaultRuptures:
    return FaultRuptures.from_sections(
        SECTIONS,
        RUPTURES,
        mag=np.full(len(RUPTURES), 7.0),
        rake=np.zeros(len(RUPTURES)),
    )


@pytest.mark.parametrize("site", sites_around(20, 80.0, seed=1))
def test_fault_distances_agree_with_source_modelling(
    fault_ruptures: FaultRuptures, site: Site
) -> None:
    distances = fault_distances(fault_ruptures, site)
    point = site_lat_lon_depth(site)
    for r, section_ids in enumerate(RUPTURES):
        faults: list[sources.Fault | sources.Plane] = [SECTIONS[s] for s in section_ids]
        rrup = min(fault.rrup_distance(point[None]) for fault in faults) / 1e3
        rjb = min(fault.rjb_distance(point[None]) for fault in faults) / 1e3
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ry0 = sources.ry0_distance(faults, point[None, :2])[0] / 1e3
        if len(faults) == 1:
            rx = faults[0].rx_ry_distance(point[None, :2])[0] / 1e3
        else:
            rx = sources.multi_fault_rx_ry_distance(faults, point[None, :2])[0][0] / 1e3
        np.testing.assert_allclose(distances.rrup[r], rrup, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(distances.rjb[r], rjb, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(distances.rx[r], rx, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(distances.ry0[r], ry0, rtol=1e-9, atol=1e-9)


def test_reversed_rupture_has_the_same_distances(fault_ruptures: FaultRuptures) -> None:
    # Ruptures 5 and 6 have the same sections in the opposite order.
    for site in sites_around(10, 60.0, seed=2):
        distances = fault_distances(fault_ruptures, site)
        for name in ("rrup", "rjb", "rx", "ry0"):
            values = getattr(distances, name)
            np.testing.assert_allclose(values[5], values[6], rtol=1e-12)


def test_discordant_section_is_reversed(fault_ruptures: FaultRuptures) -> None:
    gc2 = fault_ruptures.gc2
    plane_counts = np.diff(fault_ruptures.section_planes)
    # Rupture 9 has sections 0 to 3. Only section 3 (one plane) is reversed.
    rupture_reversed = gc2.reversed[gc2.segment_offsets[9] : gc2.segment_offsets[10]]
    np.testing.assert_array_equal(
        rupture_reversed, np.repeat([False, False, False, True], plane_counts[:4])
    )


def test_site_on_a_segment_uses_that_segment() -> None:
    # The site is on the trace of section 1 (a vertical plane), between its
    # ends. The GC2 rule then uses that segment only, so rx = 0.
    fault = trace_fault([(0, 0), (10, 0)], 0.0, 10.0, 90.0, 0.0)
    other = trace_fault([(10, 0), (20, 5)], 0.0, 10.0, 90.0, 0.0)
    ruptures = FaultRuptures.from_sections(
        [fault, other], [[0, 1]], mag=np.array([6.5]), rake=np.array([0.0])
    )
    site = site_at(np.array([4.0, 0.0]))
    distances = fault_distances(ruptures, site)
    np.testing.assert_allclose(distances.rx, 0.0, atol=1e-6)
    np.testing.assert_allclose(distances.rrup, 0.0, atol=1e-6)
    np.testing.assert_allclose(distances.ry0, 0.0, atol=1e-12)


def test_vertical_plane_hand_calculation() -> None:
    # A vertical plane on the line east = 0, from north = 0 to 20 km, depth 3
    # to 13 km. The site is 8 km east and 25 km north.
    fault = trace_fault([(0, 0), (20, 0)], 3.0, 13.0, 90.0, 0.0)
    ruptures = FaultRuptures.from_sections(
        [fault], [[0]], np.array([6.0]), np.array([0.0])
    )
    site = site_at(np.array([25.0, 8.0]))
    distances = fault_distances(ruptures, site)
    np.testing.assert_allclose(distances.rjb, np.hypot(5.0, 8.0), rtol=1e-9)
    np.testing.assert_allclose(
        distances.rrup, np.sqrt(5.0**2 + 8.0**2 + 3.0**2), rtol=1e-9
    )
    # The strike is north, so the east side is on the right: rx > 0.
    np.testing.assert_allclose(distances.rx, 8.0, rtol=1e-9)
    np.testing.assert_allclose(distances.ry0, 5.0, rtol=1e-9)
    params = ruptures.parameters
    np.testing.assert_allclose(
        [params.dip[0], params.ztor[0], params.zbot[0], params.width[0]],
        [90.0, 3.0, 13.0, 10.0],
        rtol=1e-9,
    )


def test_dipping_plane_hand_calculation() -> None:
    # A plane that dips 45 degrees to the east, from the surface to 10 km
    # depth. Its surface projection spans east = 0 to 10 km. A site at
    # east = 5 km is above the plane: rjb = 0 and rrup = 5 / sqrt(2).
    fault = trace_fault([(0, 0), (20, 0)], 0.0, 10.0, 45.0, 90.0)
    ruptures = FaultRuptures.from_sections(
        [fault], [[0]], np.array([6.0]), np.array([90.0])
    )
    distances = fault_distances(ruptures, site_at(np.array([10.0, 5.0])))
    np.testing.assert_allclose(distances.rjb, 0.0, atol=1e-9)
    np.testing.assert_allclose(distances.rrup, 5.0 / np.sqrt(2.0), rtol=1e-9)
    np.testing.assert_allclose(distances.rx, 5.0, rtol=1e-9)
    np.testing.assert_allclose(
        ruptures.parameters.width, 10.0 * np.sqrt(2.0), rtol=1e-9
    )


def test_area_weighted_rupture_parameters(fault_ruptures: FaultRuptures) -> None:
    # Rupture 5 has sections 0 (dip 60) and 1 (dip 90).
    areas = [SECTIONS[0].area(), SECTIONS[1].area()]
    np.testing.assert_allclose(
        fault_ruptures.parameters.dip[5],
        np.average([SECTIONS[0].dip, SECTIONS[1].dip], weights=areas),
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        fault_ruptures.parameters.ztor[5],
        np.average([0.0, 2.0], weights=areas),
        rtol=1e-9,
    )


@pytest.mark.parametrize("site", sites_around(10, 40.0, seed=3))
def test_plane_rrup_rjb_agree_with_source_modelling(site: Site) -> None:
    rng = np.random.default_rng(4)
    planes = [
        sources.Plane.from_centroid_strike_dip(
            centroid=nztm_to_lat_lon(ORIGIN_NZTM + rng.uniform(-20e3, 20e3, 2)),
            dip=rng.uniform(10.0, 90.0),
            length=rng.uniform(1.0, 30.0),
            width=float(width),
            dtop=float(dtop),
            dbottom=None,
            strike=rng.uniform(0.0, 360.0),
        )
        for width, dtop in zip(rng.uniform(1.0, 20.0, 30), rng.uniform(0.0, 10.0, 30))
    ]
    rrup, rjb = plane_rrup_rjb(np.stack([plane.bounds for plane in planes]), site.nztm)
    point = site_lat_lon_depth(site)[None]
    np.testing.assert_allclose(
        rrup, [plane.rrup_distance(point) for plane in planes], rtol=1e-9
    )
    np.testing.assert_allclose(
        rjb, [plane.rjb_distance(point) for plane in planes], rtol=1e-9, atol=1e-6
    )


def test_projection_agrees_with_a_geodesic() -> None:
    # Move 1 km along a geodesic from each location. The NZTM bearing of the
    # move must agree with the converted bearing.
    rng = np.random.default_rng(5)
    lat, lon, bearing = (
        rng.uniform(-46, -35, 50),
        rng.uniform(167, 178, 50),
        rng.uniform(0, 360, 50),
    )
    lon_end, lat_end, _ = pyproj.Geod(ellps="WGS84").fwd(
        lon, lat, bearing, np.full(50, 10.0)
    )
    move = projection.to_nztm(lat_end, lon_end) - projection.to_nztm(lat, lon)
    expected = np.degrees(np.arctan2(move[:, 1], move[:, 0]))
    difference = (
        projection.nztm_bearing(lat, lon, bearing) - expected + 180.0
    ) % 360.0 - 180.0
    np.testing.assert_allclose(difference, 0.0, atol=1e-5)


def test_point_distances_agree_with_source_modelling() -> None:
    rng = np.random.default_rng(6)
    n = 40
    lat_lon = nztm_to_lat_lon(ORIGIN_NZTM + rng.uniform(-30e3, 30e3, (n, 2)))
    ruptures = PointRuptures.from_hypocentres(
        lat=lat_lon[:, 0],
        lon=lat_lon[:, 1],
        hypo_depth=rng.uniform(2.0, 18.0, n),
        mag=rng.uniform(5.0, 8.0, n),
        strike=rng.uniform(0.0, 360.0, n),
        dip=rng.uniform(20.0, 90.0, n),
        rake=np.zeros(n),
        area=10.0 ** (rng.uniform(5.0, 8.0, n) - 4.0),
        aspect_ratio=1.3,
        upper_seismogenic_depth=0.0,
        lower_seismogenic_depth=20.0,
    )
    for site in sites_around(5, 50.0, seed=7):
        distances = point_distances(ruptures, site)
        point = site_lat_lon_depth(site)[None]
        for r in range(n):
            plane = sources.Plane(ruptures.plane_bounds[r])
            np.testing.assert_allclose(plane.bounds, ruptures.plane_bounds[r])
            np.testing.assert_allclose(
                distances.rrup[r], plane.rrup_distance(point) / 1e3, rtol=1e-9
            )
            np.testing.assert_allclose(
                distances.rjb[r], plane.rjb_distance(point) / 1e3, rtol=1e-9, atol=1e-9
            )
            np.testing.assert_allclose(
                distances.rx[r], plane.rx_distance(point[:, :2]) / 1e3, rtol=1e-9
            )
            np.testing.assert_allclose(
                distances.ry0[r],
                sources.ry0_distance(plane, point[:, :2]) / 1e3,
                rtol=1e-9,
                atol=1e-9,
            )
