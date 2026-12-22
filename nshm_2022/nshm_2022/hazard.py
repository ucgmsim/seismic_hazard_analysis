"""Compute the mean hazard with the NSHM 2022 GMCM logic tree.

Each branch of the GMCM logic tree of a tectonic type is predicted on its own.
The mean hazard is the weighted mean over the source logic tree branches and the
GMCM branches.
"""

import gm_models as gmm
import hazard_core as hc
import numpy as np
import pandas as pd
import xarray as xr

PERIODS = [0.01, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
IMLS = np.geomspace(1e-4, 5.0, 100)  # g
# NSHM v1.0.4 (OpenQuake `truncation_level`), in standard deviations.
TRUNCATION_LEVEL = 4.0


def weighted_mean(
    hazard: np.ndarray, source_weights: np.ndarray, gmm_weights: np.ndarray
) -> np.ndarray:
    """Weight the hazard over the source branches and the GMM branches.

    Parameters
    ----------
    hazard : np.ndarray
        Annual exceedance rates, with the shape (source branch, GMM branch,
        IM, IML).
    source_weights : np.ndarray
        The source branch weights, with the shape (source branch,).
    gmm_weights : np.ndarray
        The GMM branch weights, with the shape (GMM branch,).

    Returns
    -------
    np.ndarray
        The mean annual exceedance rates, with the shape (IM, IML).
    """
    return np.einsum("sgij,s,g->ij", hazard, source_weights, gmm_weights)


def get_mean_hazard(
    rupture_set: hc.RuptureSet[pd.DataFrame],
    source_weights: np.ndarray,
    tect_type: gmm.constants.TectType,
    vs30: float,
    z1pt0: float,
    z2pt5: float,
    backarc: bool = False,
    periods: list[float] = PERIODS,
    truncation_level: float | None = TRUNCATION_LEVEL,
    imls: np.ndarray = IMLS,
) -> np.ndarray:
    """Compute the mean hazard of the ruptures of one tectonic type at one site.

    Parameters
    ----------
    rupture_set : hc.RuptureSet[pd.DataFrame]
        The ruptures, from `read_faults` and `read_ds`.
    source_weights : np.ndarray
        The source branch weights, from `read_faults` or `read_ds`.
    tect_type : gmm.constants.TectType
        The tectonic type of the ruptures.
    vs30 : float
        Site Vs30 (m/s).
    z1pt0 : float
        Site Z1.0 (km).
    z2pt5 : float
        Site Z2.5 (km).
    backarc : bool
        Whether the site is in the backarc region.
    periods : list[float]
        The pSA periods.
    truncation_level : float, optional
        Truncate the ln IM distribution at this many standard deviations on
        both sides. None means no truncation. Default: the NSHM v1.0.4 value, 4.
    imls : np.ndarray
        The IMLs (g), with the shape (IML,) for all periods or (period, IML).
        Default: `IMLS`.

    Returns
    -------
    np.ndarray
        The mean annual exceedance rates at `imls`, with the shape
        (period, IML).
    """

    def _run(df: pd.DataFrame) -> xr.Dataset:
        """Run the GMCM logic tree at the site."""
        return gmm.run_nshm2022(
            tect_type,
            df.assign(
                vs30=vs30,
                vs30measured=True,
                z1pt0=z1pt0,
                z2pt5=z2pt5,
                backarc=backarc,
            ),
            "pSA",
            periods,
        )

    def _gm_pred_fn(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return the ln mean and std of each GMCM branch, (branch, rupture, period)."""
        ds = _run(df)
        # (GMCM branch, rupture, period)
        return ds["branch_ln_mean"].to_numpy(), ds["branch_std_total"].to_numpy()

    gmm_weights = _run(rupture_set.ruptures.iloc[:1])["weight"].to_numpy()
    excd_prob = hc.compute_parametric_excd_prob(
        rupture_set,
        _gm_pred_fn,
        imls,
        n_gmm_branches=len(gmm_weights),
        n_ims=len(periods),
        truncation_level=truncation_level,
    )
    hazard = hc.aggregate_hazard(rupture_set, excd_prob)
    return weighted_mean(hazard.compute(), source_weights, gmm_weights)
