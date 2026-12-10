"""Vectorised distances from one site to many planes."""

import numpy as np
from source_modelling import gc2_distances

from hazard_core.distances.metrics import Distances
from hazard_core.ruptures.points import PointRuptures
from hazard_core.site import Site

_M_TO_KM = 1e-3


def _segment_distance(
    start: np.ndarray, end: np.ndarray, point: np.ndarray
) -> np.ndarray:
    """Return the distance from a point to each line segment.

    Parameters
    ----------
    start : np.ndarray
        The start of each segment, shape ``(n, d)``.
    end : np.ndarray
        The end of each segment, shape ``(n, d)``.
    point : np.ndarray
        The point, shape ``(d,)``.

    Returns
    -------
    np.ndarray
        The distance from the point to each segment, shape ``(n,)``.
    """
    direction = end - start
    squared_length = np.vecdot(direction, direction)
    fraction = np.clip(
        np.divide(
            np.vecdot(point - start, direction),
            squared_length,
            out=np.zeros_like(squared_length),
            where=squared_length > 0,
        ),
        0.0,
        1.0,
    )
    return np.linalg.norm(point - start - fraction[:, None] * direction, axis=-1)


def plane_rrup_rjb(
    bounds: np.ndarray, point: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the rupture and Joyner-Boore distances from a point to each plane.

    The results agree with ``Plane.rrup_distance`` and ``Plane.rjb_distance``
    of ``source_modelling``.

    Parameters
    ----------
    bounds : np.ndarray
        The corners of each plane, shape ``(n, 4, 3)``, in the order of
        ``source_modelling.sources.Plane.bounds``. NZTM coordinates in
        metres.
    point : np.ndarray
        The NZTM ``(northing, easting, depth)`` of the point in metres.

    Returns
    -------
    rrup : np.ndarray
        The closest distance from the point to each plane, in metres.
    rjb : np.ndarray
        The closest horizontal distance from the point to the surface
        projection of each plane, in metres.
    """
    edges = [(bounds[:, i], bounds[:, (i + 1) % 4]) for i in range(4)]

    # Plane coordinates (s, t) of the projection of the point. The plane is
    # origin + s * along_strike + t * down_dip, with 0 <= s, t <= 1 inside.
    origin = bounds[:, 0]
    along_strike = bounds[:, 1] - origin
    down_dip = bounds[:, 3] - origin
    offset = point - origin
    ss = np.vecdot(along_strike, along_strike)
    sd = np.vecdot(along_strike, down_dip)
    dd = np.vecdot(down_dip, down_dip)
    os_, od = np.vecdot(offset, along_strike), np.vecdot(offset, down_dip)
    determinant = ss * dd - sd**2
    s = (dd * os_ - sd * od) / determinant
    t = (ss * od - sd * os_) / determinant
    inside = (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    rrup = np.where(
        inside,
        np.linalg.norm(
            offset - s[:, None] * along_strike - t[:, None] * down_dip, axis=-1
        ),
        np.min([_segment_distance(a, b, point) for a, b in edges], axis=0),
    )

    # The surface projection is a convex quadrilateral (a line for a vertical
    # plane). The point is inside if it is on one side of all four edges.
    side = np.stack(
        [
            (b[:, 0] - a[:, 0]) * (point[1] - a[:, 1])
            - (b[:, 1] - a[:, 1]) * (point[0] - a[:, 0])
            for a, b in edges
        ]
    )
    inside_projection = np.all(side >= 0, axis=0) | np.all(side <= 0, axis=0)
    rjb = np.where(
        inside_projection,
        0.0,
        np.min(
            [_segment_distance(a[:, :2], b[:, :2], point[:2]) for a, b in edges], axis=0
        ),
    )
    return rrup, rjb


def point_distances(ruptures: PointRuptures, site: Site) -> Distances:
    """Return the distances from each point-source rupture to a site.

    Each rupture is one plane. Its GC2 coordinates are those of the top edge
    of the plane, as for a ``source_modelling`` ``Plane``.

    Parameters
    ----------
    ruptures : PointRuptures
        The point-source ruptures.
    site : Site
        The site.

    Returns
    -------
    Distances
        The distances in km.
    """
    point = site.nztm
    rrup, rjb = plane_rrup_rjb(ruptures.plane_bounds, point)
    rx, ry = gc2_distances.segment_rx_ry(ruptures.plane_bounds[:, :2, :2], point[:2])
    length = np.linalg.norm(
        ruptures.plane_bounds[:, 1, :2] - ruptures.plane_bounds[:, 0, :2], axis=-1
    )
    return Distances(
        rrup=rrup * _M_TO_KM,
        rjb=rjb * _M_TO_KM,
        rx=rx[:, 0] * _M_TO_KM,
        ry0=np.maximum(0.0, np.maximum(-ry[:, 0], ry[:, 0] - length)) * _M_TO_KM,
    )
