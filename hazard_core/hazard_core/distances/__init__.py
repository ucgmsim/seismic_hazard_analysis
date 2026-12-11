"""Distances from ruptures to a site, as structures of arrays."""

from hazard_core.distances.faults import fault_distances
from hazard_core.distances.metrics import Distances
from hazard_core.distances.planes import plane_distances, point_distances
from hazard_core.ruptures.faults import FaultRuptures
from hazard_core.ruptures.points import PointRuptures
from hazard_core.site import Site

__all__ = [
    "Distances",
    "fault_distances",
    "plane_distances",
    "point_distances",
    "rupture_distances",
]


def rupture_distances(ruptures: FaultRuptures | PointRuptures, site: Site) -> Distances:
    """Return the distances from each rupture of a block to a site.

    Parameters
    ----------
    ruptures : FaultRuptures | PointRuptures
        A block of ruptures.
    site : Site
        The site.

    Returns
    -------
    Distances
        The distances in km.
    """
    if isinstance(ruptures, FaultRuptures):
        return fault_distances(ruptures, site)
    return point_distances(ruptures, site)
