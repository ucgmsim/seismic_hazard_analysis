"""Phase 1 gate: point-source ruptures follow the OpenQuake PointSource rule."""

import numpy as np
import pyproj
import pytest

from hazard_core import projection
from hazard_core.distances import point_distances
from hazard_core.ruptures import CScalingMSR, PointMSR, PointRuptures
from hazard_core.site import Site

from . import synthetic_model as sm

_TO_WGS84 = pyproj.Transformer.from_crs(2193, 4326)
SITE_NZTM = np.array([5_400_000.0, 1_750_000.0])
SITE_LAT, SITE_LON = _TO_WGS84.transform(*SITE_NZTM)
SCALE = projection.nztm_scale(SITE_LAT, SITE_LON)
SITE = Site(lat=SITE_LAT, lon=SITE_LON, vs30=400.0, z1pt0=100.0, z2pt5=1.0)


def single_point(
    mag: np.ndarray,
    dip: float,
    hypo_depth: float,
    strike_nztm: float = 0.0,
    offset_km: tuple[float, float] = (0.0, 0.0),
) -> PointRuptures:
    lat, lon = _TO_WGS84.transform(*(SITE_NZTM + np.asarray(offset_km) * 1e3))
    # The strike that gives the NZTM strike `strike_nztm` at the epicentre.
    strike = strike_nztm + (
        strike_nztm - projection.nztm_bearing(lat, lon, strike_nztm)
    )
    return PointRuptures.from_hypocentres(
        lat=lat,
        lon=lon,
        hypo_depth=hypo_depth,
        mag=mag,
        strike=strike,
        dip=dip,
        rake=0.0,
        area=CScalingMSR(sm.POINT_MSR_C).median_area(mag, np.zeros_like(mag)),
        aspect_ratio=sm.POINT_ASPECT_RATIO,
        upper_seismogenic_depth=sm.POINT_USD,
        lower_seismogenic_depth=sm.POINT_LSD,
    )


def test_msr_areas() -> None:
    np.testing.assert_allclose(
        CScalingMSR(4.0).median_area(np.array([6.0, 7.0]), np.zeros(2)), [100.0, 1000.0]
    )
    np.testing.assert_allclose(
        CScalingMSR(4.2).median_area(np.array([6.2]), np.zeros(1)), [100.0]
    )
    np.testing.assert_array_equal(
        PointMSR().median_area(np.array([5.0, 9.0]), np.zeros(2)), 1e-4
    )


@pytest.mark.parametrize("dip", [30.0, 60.0, 90.0])
def test_plane_area_is_the_msr_area(dip: float) -> None:
    mags = np.linspace(4.0, 8.5, 46)
    ruptures = single_point(mags, dip=dip, hypo_depth=8.0)
    bounds = ruptures.plane_bounds
    # NZTM lengths are the true lengths times the scale factor at the epicentre.
    scale = SCALE * 1e3
    lengths = np.linalg.norm(bounds[:, 1] - bounds[:, 0], axis=-1) / scale
    widths = ruptures.parameters.width
    np.testing.assert_allclose(
        lengths * widths, 10.0 ** (mags - sm.POINT_MSR_C), rtol=1e-9
    )
    np.testing.assert_allclose(
        np.linalg.norm(bounds[:, 3, :2] - bounds[:, 0, :2], axis=-1) / scale,
        widths * np.cos(np.radians(dip)),
        atol=1e-9,
    )
    np.testing.assert_allclose(
        (bounds[:, 3, 2] - bounds[:, 0, 2]) / 1e3, widths * np.sin(np.radians(dip))
    )
    thickness = (sm.POINT_LSD - sm.POINT_USD) / np.sin(np.radians(dip))
    assert np.all(widths <= thickness * (1 + 1e-12))
    unclipped = widths < thickness * (1 - 1e-9)
    assert unclipped.any() and not unclipped.all()
    np.testing.assert_allclose(
        lengths[unclipped] / widths[unclipped], sm.POINT_ASPECT_RATIO
    )
    # All planes are inside the seismogenic layer.
    assert np.all(ruptures.parameters.ztor >= sm.POINT_USD - 1e-9)
    assert np.all(ruptures.parameters.zbot <= sm.POINT_LSD + 1e-9)


def test_synthetic_model_rrup() -> None:
    # The synthetic model point source: vertical strike-slip planes, the site
    # 50 km from the epicentre perpendicular to the strike.
    mags = np.linspace(sm.POINT_MMIN, sm.POINT_MMAX, 21)
    ruptures = single_point(
        mags, 90.0, sm.POINT_HYPO_DEPTH, offset_km=(0.0, sm.POINT_EPICENTRAL_DISTANCE)
    )
    np.testing.assert_allclose(
        point_distances(ruptures, SITE).rrup, sm.point_rrup(mags), rtol=1e-9
    )
    np.testing.assert_array_equal(ruptures.parameters.hypo_depth, sm.POINT_HYPO_DEPTH)


def test_vertical_shift_along_the_dip() -> None:
    # Mw 7.2, dip 45: A = 1585 km2 and W = sqrt(1585 / 1.3) = 34.9 km. W is
    # clipped to 20 / sin(45) = 28.28 km, so the height is 20 km. A hypocentre
    # at 4 km gives a top at -6 km, so the plane moves down 6 km and 6 km east
    # (the dip direction, because the strike is north).
    ruptures = single_point(np.array([7.2]), 45.0, 4.0)
    params = ruptures.parameters
    np.testing.assert_allclose([params.ztor[0], params.zbot[0]], [0.0, 20.0], atol=1e-9)
    np.testing.assert_allclose(params.hypo_depth, 4.0)
    centre = ruptures.plane_bounds[0].mean(axis=0)
    np.testing.assert_allclose(centre[:2] - SITE_NZTM, [0.0, 6e3 * SCALE], atol=1e-6)
    np.testing.assert_allclose(centre[2], 10e3)

    # Mw 6.0, dip 45: W = sqrt(100 / 1.3) = 8.77 km, height 6.20 km. A
    # hypocentre at 19 km gives a bottom at 22.1 km, so the plane moves up.
    ruptures = single_point(np.array([6.0]), 45.0, 19.0)
    height = np.sqrt(100.0 / 1.3) * np.sin(np.radians(45.0))
    np.testing.assert_allclose(ruptures.parameters.zbot, 20.0, atol=1e-9)
    np.testing.assert_allclose(ruptures.parameters.ztor, 20.0 - height, atol=1e-9)
    shift = 19.0 + height / 2 - 20.0
    centre = ruptures.plane_bounds[0].mean(axis=0)
    np.testing.assert_allclose(
        centre[:2] - SITE_NZTM, [0.0, -shift * 1e3 * SCALE], atol=1e-6
    )


def test_corners_agree_with_geodesic_moves() -> None:
    # OpenQuake places each corner with a move along the surface from the
    # centre: distance sqrt(half_length**2 + half_projected_width**2), at the
    # azimuth strike + 180 + theta (top left), strike - theta (top right),
    # strike + theta (bottom right) and strike + 180 - theta (bottom left).
    geod = pyproj.Geod(ellps="WGS84")
    rng = np.random.default_rng(8)
    n = 20
    strike, dip, mag = (
        rng.uniform(0, 360, n),
        rng.uniform(20, 90, n),
        rng.uniform(5, 7, n),
    )
    lat, lon = rng.uniform(-46, -35, n), rng.uniform(167, 178, n)
    ruptures = PointRuptures.from_hypocentres(
        lat=lat,
        lon=lon,
        hypo_depth=20.0,
        mag=mag,
        strike=strike,
        dip=dip,
        rake=0.0,
        area=10.0 ** (mag - 4.0),
        aspect_ratio=1.3,
        upper_seismogenic_depth=0.0,
        lower_seismogenic_depth=40.0,
    )
    width = ruptures.parameters.width
    half_length = 10.0 ** (mag - 4.0) / width / 2.0
    half_projected_width = width * np.cos(np.radians(dip)) / 2.0
    theta = np.degrees(np.arctan2(half_projected_width, half_length))
    distance = np.hypot(half_length, half_projected_width) * 1e3
    for corner, azimuth in enumerate(
        [strike + 180 + theta, strike - theta, strike + theta, strike + 180 - theta]
    ):
        corner_lon, corner_lat, _ = geod.fwd(lon, lat, azimuth, distance)
        difference = np.linalg.norm(
            ruptures.plane_bounds[:, corner, :2]
            - projection.to_nztm(corner_lat, corner_lon),
            axis=-1,
        )
        assert np.all(difference < 2e-4 * distance)


def test_hypocentre_outside_the_layer_is_an_error() -> None:
    with pytest.raises(ValueError, match="seismogenic layer"):
        single_point(np.array([6.0]), 90.0, 25.0)
