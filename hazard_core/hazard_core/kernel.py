"""The hazard kernel: set curves for one rupture set at one site.

The kernel has three steps:

1. ``rupture_contexts`` calculates the distances and removes the ruptures
   beyond the maximum distance.
2. ``exceedance_probability`` gives ``P[r, l]`` for one GMM branch.
3. The occurrence model of the rupture set combines ``P[r, l]`` with the
   rate matrix ``R[b, r]``.

``rupture_set_curves`` does all three steps for a list of GMM branches. For
disaggregation, use the steps directly: for Poisson ruptures, the rate of
rupture ``contexts.index[i]`` in source branch ``b`` at IML ``l`` is
``rupture_set.rates[b, contexts.index[i]] * P[i, l]``.
"""

import dataclasses
from collections.abc import Callable, Sequence

import numpy as np
from scipy import special

from hazard_core.distances import Distances, rupture_distances
from hazard_core.gmm import GMMResult, GroundMotionModel
from hazard_core.ruptures import RuptureParameters, RuptureSet
from hazard_core.site import Site


@dataclasses.dataclass(frozen=True)
class RuptureContexts:
    """The ruptures of a set that can affect a site, with their GMM inputs.

    Attributes
    ----------
    index : np.ndarray
        The index in the rupture set of each rupture.
    parameters : RuptureParameters
        The rupture parameters.
    distances : Distances
        The distances from each rupture to the site.
    """

    index: np.ndarray
    parameters: RuptureParameters
    distances: Distances


def rupture_contexts(
    rupture_set: RuptureSet,
    site: Site,
    max_distance: Callable[[np.ndarray], np.ndarray] | None = None,
) -> RuptureContexts:
    """Return the ruptures of a set that can affect a site.

    The function removes the ruptures that have a zero rate in all source
    branches, and the ruptures with rrup more than the maximum distance.

    Parameters
    ----------
    rupture_set : RuptureSet
        The rupture set.
    site : Site
        The site.
    max_distance : Callable[[np.ndarray], np.ndarray], optional
        The maximum rrup in km as a function of the magnitude. None keeps
        all ruptures.

    Returns
    -------
    RuptureContexts
        The ruptures to use, with their GMM inputs.
    """
    distances = Distances.concatenate(
        [rupture_distances(block, site) for block in rupture_set.ruptures]
    )
    parameters = rupture_set.parameters
    keep = np.any(rupture_set.rates > 0, axis=0)
    if max_distance is not None:
        keep &= distances.rrup <= max_distance(parameters.mag)
    index = np.flatnonzero(keep)
    return RuptureContexts(
        index=index, parameters=parameters.take(index), distances=distances.take(index)
    )


def exceedance_probability(
    result: GMMResult, imls: np.ndarray, truncation_level: float
) -> np.ndarray:
    """Return the probability that each rupture exceeds each IML.

    The distribution of ln IM is a normal distribution with the GMM mean and
    total standard deviation, truncated on both sides at ``truncation_level``
    standard deviations:
    ``P = (Φ(-ε) - Φ(-t)) / (Φ(t) - Φ(-t))``, clipped to ``[0, 1]``.

    Parameters
    ----------
    result : GMMResult
        The GMM output of each rupture.
    imls : np.ndarray
        The intensity measure levels.
    truncation_level : float
        The truncation level ``t`` in standard deviations. It must be
        positive. ``np.inf`` gives no truncation.

    Returns
    -------
    np.ndarray
        The exceedance probability ``P[r, l]``, shape
        ``(n_rupture, n_iml)``.

    Raises
    ------
    ValueError
        If the truncation level is not positive.
    """
    if not truncation_level > 0:
        raise ValueError("The truncation level must be positive.")
    epsilon = (np.log(imls)[None, :] - result.ln_mean[:, None]) / result.std_total[
        :, None
    ]
    lower = special.ndtr(-truncation_level)
    return np.clip(
        (special.ndtr(-epsilon) - lower) / (special.ndtr(truncation_level) - lower),
        0.0,
        1.0,
    )


def rupture_set_curves(
    rupture_set: RuptureSet,
    site: Site,
    gmms: Sequence[GroundMotionModel],
    imt: str,
    imls: np.ndarray,
    truncation_level: float,
    max_distance: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Return the set curves of a rupture set at a site.

    Parameters
    ----------
    rupture_set : RuptureSet
        The rupture set.
    site : Site
        The site.
    gmms : Sequence[GroundMotionModel]
        The GMM branches.
    imt : str
        The intensity measure type, for example ``"PGA"`` or ``"SA(1.0)"``.
    imls : np.ndarray
        The intensity measure levels.
    truncation_level : float
        The truncation level of the GMM distribution, in standard deviations.
    max_distance : Callable[[np.ndarray], np.ndarray], optional
        The maximum rrup in km as a function of the magnitude. None keeps
        all ruptures.

    Returns
    -------
    np.ndarray
        The annual exceedance rates ``Λ[source_branch, gmm_branch, iml]``.
    """
    contexts = rupture_contexts(rupture_set, site, max_distance)
    return np.stack(
        [
            rupture_set.occurrence.set_curves(
                rupture_set.rates,
                contexts.index,
                exceedance_probability(
                    gmm.evaluate(contexts.parameters, contexts.distances, site, imt),
                    imls,
                    truncation_level,
                ),
            )
            for gmm in gmms
        ],
        axis=1,
    )
