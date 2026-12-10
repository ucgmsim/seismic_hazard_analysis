"""Conversion of WGS84 locations and bearings to NZTM.

The core does its geometry in NZTM (EPSG:2193) coordinates, in metres, as
``source_modelling`` does. A point is ``(northing, easting)``, or
``(northing, easting, depth)`` with the depth in metres.
"""

import numpy as np
import pyproj

_WGS84_TO_NZTM = pyproj.Transformer.from_crs(4326, 2193)
_NZTM = pyproj.Proj(2193)


def to_nztm(lat: np.ndarray | float, lon: np.ndarray | float) -> np.ndarray:
    """Convert WGS84 latitude and longitude to NZTM coordinates.

    Parameters
    ----------
    lat : np.ndarray or float
        Latitude in degrees.
    lon : np.ndarray or float
        Longitude in degrees.

    Returns
    -------
    np.ndarray
        The NZTM ``(northing, easting)`` in metres, with the shape of
        ``lat`` plus a last axis of length 2.

    Raises
    ------
    ValueError
        If a location is outside the valid range of NZTM.
    """
    nztm = np.stack(_WGS84_TO_NZTM.transform(lat, lon), axis=-1)
    if not np.all(np.isfinite(nztm)):
        raise ValueError("A location is outside the valid range of NZTM.")
    return nztm


def nztm_bearing(
    lat: np.ndarray | float, lon: np.ndarray | float, bearing: np.ndarray | float
) -> np.ndarray:
    """Convert a geographic bearing at a location to a bearing in NZTM.

    The NZTM bearing is the geographic bearing minus the meridian convergence
    at the location.

    Parameters
    ----------
    lat : np.ndarray or float
        Latitude in degrees.
    lon : np.ndarray or float
        Longitude in degrees.
    bearing : np.ndarray or float
        Bearing in degrees clockwise from true north.

    Returns
    -------
    np.ndarray
        Bearing in degrees clockwise from the NZTM grid north.
    """
    convergence = _NZTM.get_factors(
        np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    ).meridian_convergence
    return np.asarray(bearing) - convergence


def nztm_scale(lat: np.ndarray | float, lon: np.ndarray | float) -> np.ndarray:
    """Return the NZTM point scale factor at a location.

    A short distance on the ellipsoid, times the scale factor, is the
    distance in NZTM coordinates. The factor is between 0.9996 and about
    1.002 in New Zealand.

    Parameters
    ----------
    lat : np.ndarray or float
        Latitude in degrees.
    lon : np.ndarray or float
        Longitude in degrees.

    Returns
    -------
    np.ndarray
        The point scale factor.
    """
    return np.asarray(
        _NZTM.get_factors(
            np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
        ).meridional_scale
    )
