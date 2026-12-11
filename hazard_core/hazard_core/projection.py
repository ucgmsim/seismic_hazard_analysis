"""Conversion of WGS84 locations and bearings to NZTM.

The core does its geometry in NZTM (EPSG:2193) coordinates, in metres, as
``source_modelling`` does. A point is ``(northing, easting)``, or
``(northing, easting, depth)`` with the depth in metres.
"""

import numpy as np
import pyproj

_WGS84_TO_NZTM = pyproj.Transformer.from_crs(4326, 2193)
_NZTM = pyproj.Proj(2193)

# The core stores the geometry in metres and gives distances in km.
M_PER_KM = 1e3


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


def nztm_factors(
    lat: np.ndarray | float, lon: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the NZTM meridian convergence and point scale factor at a location.

    Parameters
    ----------
    lat : np.ndarray or float
        Latitude in degrees.
    lon : np.ndarray or float
        Longitude in degrees.

    Returns
    -------
    convergence : np.ndarray
        The meridian convergence in degrees. A geographic bearing minus the
        convergence is the bearing clockwise from the NZTM grid north.
    scale : np.ndarray
        The point scale factor. A short distance on the ellipsoid, times the
        scale factor, is the distance in NZTM coordinates. The factor is
        between 0.9996 and about 1.002 in New Zealand.
    """
    factors = _NZTM.get_factors(
        np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    )
    return np.asarray(factors.meridian_convergence), np.asarray(
        factors.meridional_scale
    )
