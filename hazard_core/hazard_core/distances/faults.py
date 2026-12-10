"""Distances from multi-section fault ruptures to one site.

The calculation reuses the work for each section:

- rrup and rjb: the core calculates the distance once per plane. The
  distance of a section is the minimum over its planes, and the distance of
  a rupture is the minimum over its sections.
- rx and ry0: the core calculates the segment t, u and weights once per
  plane, with ``source_modelling.gc2_distances``. It then combines them per
  rupture into the GC2 coordinates T and U. If a section is reversed, the
  weights do not change, ``t`` becomes ``-t`` and ``u`` becomes ``l - u``.
"""

import numpy as np
from source_modelling import gc2_distances

from hazard_core.distances.metrics import Distances
from hazard_core.distances.planes import plane_rrup_rjb
from hazard_core.ruptures.faults import FaultRuptures
from hazard_core.site import Site

_M_TO_KM = 1e-3


def _segment_weights(
    lengths: np.ndarray, t: np.ndarray, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the GC2 weight of each segment, and the segments under the site.

    The weights come from ``gc2_distances.segment_weights``. That function
    gives a special value when the site is on a segment (``t = 0`` and
    ``0 <= u <= l``). The GC2 rule then uses that segment only. Many
    ruptures share a segment, so this function marks these segments and
    the caller applies the rule per rupture.

    Parameters
    ----------
    lengths : np.ndarray
        The length of each segment.
    t : np.ndarray
        The segment t coordinate (rx) of the site for each segment.
    u : np.ndarray
        The segment u coordinate (ry) of the site for each segment.

    Returns
    -------
    weights : np.ndarray
        The weight of each segment. The weight is 0 for a segment under the
        site.
    on_segment : np.ndarray
        True for each segment under the site.
    """
    on_segment = (
        np.isclose(t, 0.0)
        & ((u >= 0) | np.isclose(u, 0.0))
        & ((u <= lengths) | np.isclose(u, lengths))
    )
    weights = np.zeros_like(t)
    weights[~on_segment] = gc2_distances.segment_weights(
        lengths[~on_segment], t[~on_segment, None], u[~on_segment, None]
    )[:, 0]
    return weights, on_segment


def fault_distances(ruptures: FaultRuptures, site: Site) -> Distances:
    """Return the distances from each fault rupture to a site.

    The results agree with ``source_modelling``: ``Fault.rrup_distance``,
    ``Fault.rjb_distance``, ``multi_fault_rx_ry_distance`` and
    ``ry0_distance`` for the list of sections of each rupture. One case is
    different: if the site is on the shared end of two segments of a
    rupture, ``source_modelling`` raises an error, but this function uses
    the mean of the two segments.

    Parameters
    ----------
    ruptures : FaultRuptures
        The fault ruptures.
    site : Site
        The site.

    Returns
    -------
    Distances
        The distances in km.
    """
    point = site.nztm
    section_starts = ruptures.section_planes[:-1]
    rupture_starts = ruptures.rupture_sections[:-1]
    plane_rrup, plane_rjb = plane_rrup_rjb(ruptures.plane_bounds, point)
    rrup, rjb = (
        np.minimum.reduceat(
            np.minimum.reduceat(plane_values, section_starts)[ruptures.section_index],
            rupture_starts,
        )
        for plane_values in (plane_rrup, plane_rjb)
    )

    lengths = ruptures.trace_lengths
    plane_t, plane_u = (
        values[:, 0]
        for values in gc2_distances.segment_rx_ry(
            ruptures.plane_bounds[:, :2, :2], point[:2]
        )
    )
    plane_weights, plane_on_segment = _segment_weights(lengths, plane_t, plane_u)

    gc2 = ruptures.gc2
    plane = gc2.segment_plane
    segment_starts = gc2.segment_offsets[:-1]
    t = np.where(gc2.reversed, -plane_t[plane], plane_t[plane])
    u = (
        np.where(gc2.reversed, lengths[plane] - plane_u[plane], plane_u[plane])
        + gc2.u_origin
    )
    on_segment = plane_on_segment[plane]
    # If the site is under a segment of a rupture, GC2 uses that segment only.
    weights = np.where(
        np.repeat(
            np.logical_or.reduceat(on_segment, segment_starts),
            np.diff(gc2.segment_offsets),
        ),
        on_segment,
        plane_weights[plane],
    )
    weight_sums = np.add.reduceat(weights, segment_starts)
    rx = np.add.reduceat(weights * t, segment_starts) / weight_sums
    u_mean = np.add.reduceat(weights * u, segment_starts) / weight_sums
    return Distances(
        rrup=rrup * _M_TO_KM,
        rjb=rjb * _M_TO_KM,
        rx=rx * _M_TO_KM,
        ry0=np.maximum(0.0, np.maximum(gc2.u_min - u_mean, u_mean - gc2.u_max))
        * _M_TO_KM,
    )
