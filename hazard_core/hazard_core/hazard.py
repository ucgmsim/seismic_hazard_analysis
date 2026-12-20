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

    def __post_init__(self) -> None:
        """Check the rates.

        Raises
        ------
        ValueError
            If the rates are not (source branch, rupture), finite and >= 0.
        """
        if self.rates.ndim != 2:
            raise ValueError(
                f"rates must be (source branch, rupture), got {self.rates.shape}."
            )
        if not (np.isfinite(self.rates).all() and (self.rates >= 0).all()):
            raise ValueError("rates must be finite and non-negative.")


def _check_imls(imls: np.ndarray, n_im: int) -> None:
    """Raise a ValueError if the IMLs are not (IML,) or (IM, IML) and > 0."""
    if np.ndim(imls) not in (1, 2) or (
        np.ndim(imls) == 2 and np.shape(imls)[0] != n_im
    ):
        raise ValueError(
            f"imls must be (IML,) or (IM, IML) with {n_im} IMs, got {np.shape(imls)}."
        )
    if not (np.isfinite(imls).all() and (np.asarray(imls) > 0).all()):
        raise ValueError("imls must be finite and positive.")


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
    # Get the GM predictions
    ln_mean, std = gm_pred_fn(rupture_set.ruptures)

    # Checks
    if ln_mean.ndim != 3 or ln_mean.shape != std.shape:
        raise ValueError(
            "gm_pred_fn must return ln_mean and std with the same shape (GMM "
            f"branch, rupture, IM), got {ln_mean.shape} and {std.shape}."
        )
    if ln_mean.shape[1] != rupture_set.rates.shape[1]:
        raise ValueError(
            f"gm_pred_fn returned {ln_mean.shape[1]} ruptures, the rates have "
            f"{rupture_set.rates.shape[1]}."
        )
    if not (np.isfinite(ln_mean).all() and np.isfinite(std).all()):
        raise ValueError("gm_pred_fn returned non-finite ln_mean or std.")
    if not (std > 0).all():
        raise ValueError("gm_pred_fn returned std <= 0.")
    _check_imls(imls, ln_mean.shape[2])
    if truncation_level is not None and not truncation_level > 0:
        raise ValueError(f"truncation_level must be > 0, got {truncation_level}.")

    # Compute the hazard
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


def compute_nonparametric_hazard[R](
    rupture_set: RuptureSet[R],
    gm_pred_fn: Callable[[R], tuple[np.ndarray, np.ndarray]],
    imls: np.ndarray,
) -> np.ndarray:
    """Calculate the hazard curves of a rupture set from IM samples.

    Each rupture has a set of IM samples (e.g. simulation realisations), with
    equal weight. P(IM > iml | rupture) is the fraction of its samples that
    exceed iml. A rupture without samples does not contribute.

    Parameters
    ----------
    rupture_set : RuptureSet[R]
        The ruptures and their annual rates.
    gm_pred_fn : Callable[[R], tuple[np.ndarray, np.ndarray]]
        Takes ``rupture_set.ruptures`` and returns the IM values (linear units),
        with the shape (sample, IM), and the rupture index of each sample, with
        the shape (sample,). The number of samples can be different for each
        rupture.
    imls : np.ndarray
        Intensity measure levels, with the shape (IML,) for the same levels for
        all IMs, or (IM, IML) for different levels per IM.

    Returns
    -------
    np.ndarray
        Annual exceedance rates, with the shape (source branch, IM, IML).

    Raises
    ------
    ValueError
        If the rates, the `gm_pred_fn` outputs or the IMLs have the wrong shape,
        or invalid values (e.g. NaN, negative rates or IMs, rupture index out of
        range, IML <= 0).
    """
    ims, rupture_idx = gm_pred_fn(rupture_set.ruptures)
    if ims.ndim != 2 or rupture_idx.shape != (ims.shape[0],):
        raise ValueError(
            "gm_pred_fn must return ims (sample, IM) and rupture_idx (sample,), "
            f"got {ims.shape} and {rupture_idx.shape}."
        )
    if not np.issubdtype(rupture_idx.dtype, np.integer) or not (
        (rupture_idx >= 0).all() and (rupture_idx < rupture_set.rates.shape[1]).all()
    ):
        raise ValueError(
            "rupture_idx must be integers in [0, "
            f"{rupture_set.rates.shape[1]}), the ruptures."
        )
    if not (np.isfinite(ims).all() and (ims >= 0).all()):
        raise ValueError("gm_pred_fn returned non-finite or negative ims.")
    _check_imls(imls, ims.shape[1])

    # Each sample carries rate / n_samples of its rupture.
    # Shape (source branch, sample).
    n_samples = np.bincount(rupture_idx, minlength=rupture_set.rates.shape[1])
    sample_rates = rupture_set.rates[:, rupture_idx] / n_samples[rupture_idx]
    # (IM, IML), the (IML,) case is broadcast to all IMs.
    imls = np.broadcast_to(imls, (ims.shape[1], np.shape(imls)[-1]))
    # Shape (sample, IM, IML).
    exceeds = ims[:, :, None] > imls[None]
    return np.tensordot(sample_rates, exceeds, axes=1)
