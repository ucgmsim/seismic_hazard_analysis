"""The rupture parameters that the GMMs use."""

import dataclasses

import numpy as np

from hazard_core._arrays import RuptureArrays


@dataclasses.dataclass(frozen=True)
class RuptureParameters(RuptureArrays):
    """The GMM inputs that depend on the rupture only, one value per rupture.

    The field names are the OpenQuake rupture context names.

    Attributes
    ----------
    mag : np.ndarray
        Moment magnitude.
    rake : np.ndarray
        Rake in degrees.
    dip : np.ndarray
        Dip in degrees.
    ztor : np.ndarray
        Depth to the top of the rupture, in km.
    zbot : np.ndarray
        Depth to the bottom of the rupture, in km.
    width : np.ndarray
        Down-dip width of the rupture, in km.
    hypo_depth : np.ndarray
        Hypocentre depth, in km.
    """

    mag: np.ndarray
    rake: np.ndarray
    dip: np.ndarray
    ztor: np.ndarray
    zbot: np.ndarray
    width: np.ndarray
    hypo_depth: np.ndarray
