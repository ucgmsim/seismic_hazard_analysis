"""Calculate per-rupture exceedance probabilities and hazard curves.

A `RuptureSet` holds all ruptures. The core splits them into chunks. The
exceedance probabilities are lazy dask arrays, chunked along the rupture axis,
so they are computed one chunk at a time, and only for the parts that are used.
"""

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, Self

import dask
import dask.array as da
import numpy as np
from scipy import special

type FloatArray1D = np.ndarray[tuple[int], np.dtype[np.float64]]
type FloatArray2D = np.ndarray[tuple[int, int], np.dtype[np.float64]]
type FloatArray3D = np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
type FloatArray4D = np.ndarray[tuple[int, int, int, int], np.dtype[np.float64]]
type FloatArrayND = np.ndarray[tuple[int, ...], np.dtype[np.float64]]
type IntArray1D = np.ndarray[tuple[int], np.dtype[np.integer]]
type IMLs = FloatArray1D | FloatArray2D  # (IML,) or (IM, IML)


class Sliceable(Protocol):
    """An object with one item per rupture, that a slice cuts along the rupture axis.

    Examples are a list, an `np.ndarray` or a `pd.DataFrame`. For an object
    with an ``iloc`` attribute (e.g. a `pd.DataFrame`), the core slices with
    ``iloc``, so the slice is positional, whatever the index.
    """

    def __len__(self) -> int:
        """Return the number of ruptures."""
        ...

    def __getitem__(self, key: slice, /) -> Self:
        """Return the ruptures in the slice.

        Parameters
        ----------
        key : slice
            The slice along the rupture axis.

        Returns
        -------
        Self
            The ruptures in the slice, of the same type.
        """
        ...


@dataclass(frozen=True)
class RuptureSet[R: Sliceable]:
    """All ruptures, with their annual rates and GM model inputs.

    Attributes
    ----------
    rates : np.ndarray
        Annual rate of each rupture on each source branch, with the shape
        (source branch, rupture).
    ruptures : R
        The rupture data that `gm_pred_fn` needs, with one item per rupture,
        e.g. scalar source parameters for an empirical GMM or the rupture
        geometry for a surrogate model. The core only slices it into chunks
        and passes the chunks to `gm_pred_fn`.
    """

    rates: FloatArray2D
    ruptures: R

    def __post_init__(self) -> None:
        """Check the rates.

        Raises
        ------
        ValueError
            If the rates are not (source branch, rupture), finite and >= 0, or
            if the number of ruptures and rates differ.
        """
        if self.rates.ndim != 2:
            raise ValueError(
                f"rates must be (source branch, rupture), got {self.rates.shape}."
            )
        if not (np.isfinite(self.rates).all() and (self.rates >= 0).all()):
            raise ValueError("rates must be finite and non-negative.")
        if len(self.ruptures) != self.rates.shape[1]:
            raise ValueError(
                f"ruptures has {len(self.ruptures)} items, rates has "
                f"{self.rates.shape[1]} ruptures."
            )


def _check_imls(imls: IMLs, n_im: int) -> None:
    """Raise a ValueError if the IMLs are not (IML,) or (IM, IML) and > 0."""
    imls = np.asarray(imls)
    if imls.ndim not in (1, 2) or (imls.ndim == 2 and imls.shape[0] != n_im):
        raise ValueError(
            f"imls must be (IML,) or (IM, IML) with {n_im} IMs, got {imls.shape}."
        )
    if not (np.isfinite(imls).all() and (imls > 0).all()):
        raise ValueError("imls must be finite and positive.")


def _from_chunks[R: Sliceable](
    chunk_fn: Callable[[R], FloatArrayND],
    ruptures: R,
    block_shape: tuple[int, ...],
    chunk_size: int | None,
) -> da.Array:
    """Join the lazy `chunk_fn` results of the rupture chunks along axis 0 (rupture).

    `block_shape` is the shape of each result after the rupture axis. Dask
    needs it to plan the computation, as it does not run `chunk_fn` before
    compute. `chunk_fn` must check that its result has this shape. If
    `chunk_size` is None, dask picks the chunk size from its `array.chunk-size`
    config.
    """
    n_rup = len(ruptures)
    (sizes, *_) = da.core.normalize_chunks(
        (chunk_size or "auto", *block_shape),
        shape=(n_rup, *block_shape),
        dtype=np.float64,
    )
    starts = np.cumsum((0, *sizes))
    return da.concatenate(
        [
            da.from_delayed(
                # iloc (e.g. pandas) slices by position, whatever the index.
                dask.delayed(chunk_fn)(getattr(ruptures, "iloc", ruptures)[a:b]),
                shape=(b - a, *block_shape),
                dtype=np.float64,
            )
            for a, b in itertools.pairwise(starts)
        ],
        axis=0,
    )


def compute_parametric_excd_prob[R: Sliceable](
    rupture_set: RuptureSet[R],
    gm_pred_fn: Callable[[R], tuple[FloatArray3D, FloatArray3D]],
    imls: IMLs,
    *,
    n_gmm_branches: int,
    n_ims: int,
    truncation_level: float | None = None,
    chunk_size: int | None = None,
) -> da.Array:
    """Calculate P(IM > iml | rupture) of each rupture with a parametric GMM.

    The ln IM of each rupture has a normal distribution, optionally truncated
    on both sides.

    Parameters
    ----------
    rupture_set : RuptureSet[R]
        All ruptures. The core splits them into dask chunks.
    gm_pred_fn : Callable[[R], tuple[np.ndarray, np.ndarray]]
        Takes one chunk of the ``ruptures`` and returns the ln IM mean and the
        total standard deviation, each with the shape (GMM branch, rupture,
        IM). Bind the site parameters (e.g. location, Vs30) into it with a
        closure or `functools.partial`. It runs in dask threads, so it must be
        thread-safe.
    imls : np.ndarray
        Intensity measure levels, with the shape (IML,) for the same levels for
        all IMs, or (IM, IML) for different levels per IM.
    n_gmm_branches : int
        The number of GMM branches that `gm_pred_fn` returns.
    n_ims : int
        The number of IMs that `gm_pred_fn` returns.
    truncation_level : float, optional
        Truncate the ln IM distribution at this many standard deviations on
        both sides, and renormalise it. If None (the default), the
        distribution is not truncated.
    chunk_size : int, optional
        The number of ruptures per chunk. If None (the default), dask picks
        it from its ``array.chunk-size`` config.

    Returns
    -------
    da.Array
        The exceedance probabilities, with the shape (rupture, GMM branch, IM,
        IML), chunked along the rupture axis.

    Raises
    ------
    ValueError
        If the IMLs or truncation_level are invalid (raised here), or if the
        `gm_pred_fn` outputs have the wrong shape or invalid values, e.g. NaN or
        std <= 0 (raised on compute).
    """
    _check_imls(imls, n_ims)
    if truncation_level is not None and not truncation_level > 0:
        raise ValueError(f"truncation_level must be > 0, got {truncation_level}.")

    def _chunk_excd_prob(ruptures: R) -> FloatArray4D:
        """Return the exceedance probabilities of one rupture chunk."""
        ln_mean, std = gm_pred_fn(ruptures)
        shape = (n_gmm_branches, len(ruptures), n_ims)
        if ln_mean.shape != shape or std.shape != shape:
            raise ValueError(
                "gm_pred_fn must return ln_mean and std with the shape (GMM "
                f"branch, rupture, IM) = {shape}, got {ln_mean.shape} and "
                f"{std.shape}."
            )
        if not (np.isfinite(ln_mean).all() and np.isfinite(std).all()):
            raise ValueError("gm_pred_fn returned non-finite ln_mean or std.")
        if not (std > 0).all():
            raise ValueError("gm_pred_fn returned std <= 0.")

        # (IM, IML), the (IML,) case is broadcast to all IMs.
        ln_imls = np.broadcast_to(np.log(imls), (n_ims, np.shape(imls)[-1]))
        # P(ln IM > ln iml) = Phi((ln_mean - ln_iml) / std). ndtr is the same as
        # stats.norm.sf, but faster, as it skips the rv_continuous overhead.
        # Shape (rupture, GMM branch, IM, IML).
        excd_prob = special.ndtr(
            (np.moveaxis(ln_mean, 1, 0)[..., None] - ln_imls)
            / np.moveaxis(std, 1, 0)[..., None]
        )
        if truncation_level is not None:
            # Truncated at +-n std: P = (Phi(x) - Phi(-n)) / (1 - 2 Phi(-n)),
            # clipped to [0, 1] outside the truncation limits.
            phi_neg_n = special.ndtr(-truncation_level)
            excd_prob = np.clip((excd_prob - phi_neg_n) / (1 - 2 * phi_neg_n), 0.0, 1.0)
        return excd_prob

    return _from_chunks(
        _chunk_excd_prob,
        rupture_set.ruptures,
        (n_gmm_branches, n_ims, np.shape(imls)[-1]),
        chunk_size,
    )


def compute_nonparametric_excd_prob[R: Sliceable](
    rupture_set: RuptureSet[R],
    gm_pred_fn: Callable[[R], tuple[FloatArray2D, IntArray1D]],
    imls: IMLs,
    *,
    n_ims: int,
    chunk_size: int | None = None,
) -> da.Array:
    """Calculate P(IM > iml | rupture) of each rupture from IM samples.

    Each rupture has a set of IM samples (e.g. simulation realisations), with
    equal weight. P(IM > iml | rupture) is the fraction of its samples that
    exceed iml. A rupture without samples has P = 0.

    Parameters
    ----------
    rupture_set : RuptureSet[R]
        All ruptures, with one item per rupture. The core splits them into
        dask chunks. A rupture can hold its samples, e.g. one DataFrame per
        rupture in a list.
    gm_pred_fn : Callable[[R], tuple[np.ndarray, np.ndarray]]
        Takes one chunk of the ``ruptures`` and returns the IM values (linear
        units), with the shape (sample, IM), and the index of the rupture in
        the chunk of each sample, with the shape (sample,). The number of
        samples can be different for each rupture. It runs in dask threads,
        so it must be thread-safe.
    imls : np.ndarray
        Intensity measure levels, with the shape (IML,) for the same levels for
        all IMs, or (IM, IML) for different levels per IM.
    n_ims : int
        The number of IMs that `gm_pred_fn` returns.
    chunk_size : int, optional
        The number of ruptures per chunk. If None (the default), dask picks
        it from its ``array.chunk-size`` config.

    Returns
    -------
    da.Array
        The exceedance probabilities, with the shape (rupture, IM, IML),
        chunked along the rupture axis.

    Raises
    ------
    ValueError
        If the IMLs are invalid (raised here), or if the `gm_pred_fn` outputs
        have the wrong shape or invalid values, e.g. NaN, negative IMs or a
        rupture index out of range (raised on compute).
    """
    _check_imls(imls, n_ims)

    def _chunk_excd_prob(ruptures: R) -> FloatArray3D:
        """Return the exceedance probabilities of one rupture chunk."""
        ims, rupture_idx = gm_pred_fn(ruptures)
        n_rup = len(ruptures)
        if (
            ims.ndim != 2
            or ims.shape[1] != n_ims
            or rupture_idx.shape != (ims.shape[0],)
        ):
            raise ValueError(
                f"gm_pred_fn must return ims (sample, IM = {n_ims}) and "
                f"rupture_idx (sample,), got {ims.shape} and {rupture_idx.shape}."
            )
        if not np.issubdtype(rupture_idx.dtype, np.integer) or not (
            (rupture_idx >= 0).all() and (rupture_idx < n_rup).all()
        ):
            raise ValueError(
                f"rupture_idx must be integers in [0, {n_rup}), the ruptures."
            )
        if not (np.isfinite(ims).all() and (ims >= 0).all()):
            raise ValueError("gm_pred_fn returned non-finite or negative ims.")

        # (IM, IML), the (IML,) case is broadcast to all IMs.
        chunk_imls = np.broadcast_to(imls, (n_ims, np.shape(imls)[-1]))
        # Number of exceeding samples per rupture, shape (rupture, IM, IML).
        n_exceed = np.zeros((n_rup, *chunk_imls.shape))
        np.add.at(n_exceed, rupture_idx, ims[:, :, None] > chunk_imls[None])
        n_samples = np.bincount(rupture_idx, minlength=n_rup)
        return n_exceed / np.maximum(n_samples, 1)[:, None, None]

    return _from_chunks(
        _chunk_excd_prob,
        rupture_set.ruptures,
        (n_ims, np.shape(imls)[-1]),
        chunk_size,
    )


def aggregate_hazard[R: Sliceable](
    rupture_set: RuptureSet[R], excd_prob: da.Array
) -> da.Array:
    """Sum rate x P(IM > iml | rupture) over the ruptures, to get the hazard.

    Parameters
    ----------
    rupture_set : RuptureSet[R]
        The ruptures that `excd_prob` was computed for.
    excd_prob : da.Array
        The exceedance probabilities, from `compute_parametric_excd_prob` or
        `compute_nonparametric_excd_prob`, with the rupture axis first.

    Returns
    -------
    da.Array
        Annual exceedance rates, with the shape (source branch, *the
        `excd_prob` shape without the rupture axis*), e.g. (source branch, GMM
        branch, IM, IML) for a parametric GMM.

    Raises
    ------
    ValueError
        If the number of ruptures of the rupture set and `excd_prob` differ.
    """
    if rupture_set.rates.shape[1] != excd_prob.shape[0]:
        raise ValueError(
            f"The rupture set has {rupture_set.rates.shape[1]} ruptures, "
            f"excd_prob has {excd_prob.shape[0]}."
        )
    return da.tensordot(
        da.from_array(
            rupture_set.rates,
            chunks=((rupture_set.rates.shape[0],), excd_prob.chunks[0]),
        ),
        excd_prob,
        axes=(1, 0),
    )
