"""The GMM interface of the core."""

import dataclasses
from typing import Protocol

import numpy as np

from hazard_core._arrays import RuptureArrays
from hazard_core.distances import Distances
from hazard_core.ruptures import RuptureParameters
from hazard_core.site import Site


@dataclasses.dataclass(frozen=True)
class GMMResult(RuptureArrays):
    """The GMM output for one IMT, one value per rupture.

    Attributes
    ----------
    ln_mean : np.ndarray
        The mean of the natural log of the IM (ln g for PGA and SA).
    std_total : np.ndarray
        The total standard deviation of ln IM.
    std_inter : np.ndarray
        The inter-event (between-event) standard deviation of ln IM.
    std_intra : np.ndarray
        The intra-event (within-event) standard deviation of ln IM.
    """

    ln_mean: np.ndarray
    std_total: np.ndarray
    std_inter: np.ndarray
    std_intra: np.ndarray


class GroundMotionModel(Protocol):
    """A ground motion model with fixed settings (one GMM branch)."""

    def evaluate(
        self,
        ruptures: RuptureParameters,
        distances: Distances,
        site: Site,
        imt: str,
    ) -> GMMResult:
        """Return the ln mean and the standard deviations for each rupture.

        Parameters
        ----------
        ruptures : RuptureParameters
            The rupture parameters.
        distances : Distances
            The distances from each rupture to the site.
        site : Site
            The site.
        imt : str
            The intensity measure type, for example ``"PGA"`` or
            ``"SA(1.0)"``.

        Returns
        -------
        GMMResult
            The ln mean and the standard deviations of each rupture.
        """
        ...
