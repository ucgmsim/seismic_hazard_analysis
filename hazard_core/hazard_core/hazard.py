"""Calculate hazard curves for one rupture set."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import special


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

    The ln IM of each rupture has an untruncated normal distribution.

    Parameters
    ----------
    rupture_set : RuptureSet[R]
        The ruptures and their annual rates.
    gm_pred_fn : Callable[[R], tuple[np.ndarray, np.ndarray]]
        Takes ``rupture_set.ruptures`` and returns the ln IM mean and the total
        standard deviation, each with the shape (GMM branch, rupture, IM). Bind
        the site parameters (e.g. location, Vs30) into it with a closure or
        `functools.partial`.
    imls : np.ndarray
        Intensity measure levels, with the shape (IML,) for the same levels for
        all IMs, or (IM, IML) for different levels per IM.

    Returns
    -------
    np.ndarray
        Annual exceedance rates, with the shape (source branch, GMM branch, IM,
        IML).
    """
    ln_mean, std = gm_pred_fn(rupture_set.ruptures)
    # (IM, IML), the (IML,) case is broadcast to all IMs.
    ln_imls = np.broadcast_to(np.log(imls), (ln_mean.shape[2], np.shape(imls)[-1]))
    hazard = []
    for branch_ln_mean, branch_std in zip(ln_mean, std, strict=True):
        # P(ln IM > ln iml) = Phi((ln_mean - ln_iml) / std). ndtr is the same as
        # stats.norm.sf, but faster, as it skips the rv_continuous overhead.
        # Shape (rupture, IM, IML).
        excd_prob = special.ndtr(
            (branch_ln_mean[:, :, None] - ln_imls[None]) / branch_std[:, :, None]
        )
        hazard.append(np.tensordot(rupture_set.rates, excd_prob, axes=1))
    return np.stack(hazard, axis=1)
