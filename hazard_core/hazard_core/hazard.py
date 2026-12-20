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
    truncation_level: float | None = None,
) -> np.ndarray:
    """Calculate the hazard curves of a rupture set with a parametric GMM.

    The ln IM of each rupture has a normal distribution, optionally truncated
    on both sides.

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
    truncation_level : float, optional
        Truncate the ln IM distribution at this many standard deviations on
        both sides, and renormalise it. If None (the default), the
        distribution is not truncated.

    Returns
    -------
    np.ndarray
        Annual exceedance rates, with the shape (source branch, GMM branch, IM,
        IML).

    Raises
    ------
    ValueError
        If the rates, the `gm_pred_fn` outputs or the IMLs have the wrong shape,
        or invalid values (e.g. NaN, negative rates, std <= 0, IML <= 0,
        truncation_level <= 0).
    """
    ln_mean, std = gm_pred_fn(rupture_set.ruptures)
    rates = rupture_set.rates
    if rates.ndim != 2:
        raise ValueError(f"rates must be (source branch, rupture), got {rates.shape}.")
    if ln_mean.ndim != 3 or ln_mean.shape != std.shape:
        raise ValueError(
            "gm_pred_fn must return ln_mean and std with the same shape (GMM "
            f"branch, rupture, IM), got {ln_mean.shape} and {std.shape}."
        )
    if ln_mean.shape[1] != rates.shape[1]:
        raise ValueError(
            f"gm_pred_fn returned {ln_mean.shape[1]} ruptures, the rates have "
            f"{rates.shape[1]}."
        )
    if np.ndim(imls) not in (1, 2) or (
        np.ndim(imls) == 2 and np.shape(imls)[0] != ln_mean.shape[2]
    ):
        raise ValueError(
            f"imls must be (IML,) or (IM, IML) with {ln_mean.shape[2]} IMs, got "
            f"{np.shape(imls)}."
        )
    if not (np.isfinite(rates).all() and (rates >= 0).all()):
        raise ValueError("rates must be finite and non-negative.")
    if not (np.isfinite(ln_mean).all() and np.isfinite(std).all()):
        raise ValueError("gm_pred_fn returned non-finite ln_mean or std.")
    if not (std > 0).all():
        raise ValueError("gm_pred_fn returned std <= 0.")
    if not (np.isfinite(imls).all() and (np.asarray(imls) > 0).all()):
        raise ValueError("imls must be finite and positive.")
    if truncation_level is not None and not truncation_level > 0:
        raise ValueError(f"truncation_level must be > 0, got {truncation_level}.")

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
        if truncation_level is not None:
            # Truncated at +-n std: P = (Phi(x) - Phi(-n)) / (1 - 2 Phi(-n)),
            # clipped to [0, 1] outside the truncation limits.
            phi_neg_n = special.ndtr(-truncation_level)
            excd_prob = np.clip((excd_prob - phi_neg_n) / (1 - 2 * phi_neg_n), 0.0, 1.0)
        hazard.append(np.tensordot(rupture_set.rates, excd_prob, axes=1))
    return np.stack(hazard, axis=1)
