"""The source-to-site distances that the GMMs use."""

import dataclasses

import numpy as np

from hazard_core._arrays import RuptureArrays


@dataclasses.dataclass(frozen=True)
class Distances(RuptureArrays):
    """The distances from each rupture to one site, in km.

    The field names are the OpenQuake distance names.

    Attributes
    ----------
    rrup : np.ndarray
        The closest distance to the rupture plane.
    rjb : np.ndarray
        The closest distance to the surface projection of the rupture
        (Joyner-Boore distance).
    rx : np.ndarray
        The GC2 T coordinate: the distance perpendicular to the strike,
        positive on the hanging-wall side.
    ry0 : np.ndarray
        The distance parallel to the strike from the ends of the rupture
        trace, 0 if the site is between the ends.
    """

    rrup: np.ndarray
    rjb: np.ndarray
    rx: np.ndarray
    ry0: np.ndarray
