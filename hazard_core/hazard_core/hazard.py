"""Calculate hazard curves for one rupture set."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RuptureSet[R]:
    """A set of ruptures, with their annual rates and GM model inputs.

    Attributes
    ----------
    rates : np.ndarray
        Annual rate of each rupture on each source branch, with the shape
        (source branch, rupture).
    ruptures : R
        The rupture data that `gm_pred_fn` needs, e.g. scalar source
        parameters for an empirical GMM or the rupture geometry for a
        surrogate model. The core does not read it, it only passes it to
        `gm_pred_fn`.
    """

    rates: np.ndarray
    ruptures: R


def compute_parametric_hazard[R](
    rupture_set: RuptureSet[R],
    gm_pred_fn: Callable[[R], tuple[np.ndarray, np.ndarray]],
    imls: np.ndarray,
) -> np.ndarray:
    """Calculate the hazard curves of a rupture set with a parametric GMM.

    The ln IM of each rupture has a normal distribution. If
    `truncation_level` is given, the distribution is truncated at that number
    of standard deviations on both sides.

    Parameters
    ----------
    rupture_set : RuptureSet[R]
        The ruptures and their annual rates.
    gm_pred_fn : Callable[[R], tuple[np.ndarray, np.ndarray]]
        Takes ``rupture_set.ruptures`` and returns the ln IM mean and the total
        standard deviation, each with the shape (GMM branch, rupture). Bind the
        site parameters (e.g. location, Vs30) into it with a closure or
        `functools.partial`.
    imls : np.ndarray
        Intensity measure levels.


    Returns
    -------
    np.ndarray
        Annual exceedance rates, with the shape (source branch, GMM branch,
        IML).
    """
    pass
