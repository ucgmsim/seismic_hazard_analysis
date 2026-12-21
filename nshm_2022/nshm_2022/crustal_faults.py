"""Mean hazard at one site from the NSHM 2022 crustal fault ruptures.

Each branch of the NSHM 2022 GMCM logic tree for active shallow crust is
predicted on its own. The mean hazard is the weighted mean over the source
logic tree branches and the GMCM branches.
"""

import warnings
from pathlib import Path

import gm_models as gmm
import hazard_core as hc
import numpy as np
import pandas as pd
import xarray as xr
from nshmdb.read import NSHMDB
from source_modelling import sources

PERIODS = [0.01, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
IMLS = np.geomspace(1e-4, 5.0, 100)  # g
# NSHM maximum distance of active shallow crust ruptures, as (Mw, km).
# Interpolated linearly, constant above the last Mw.
MAX_DISTANCE_MW_KM = np.array([(4.0, 0.0), (5.0, 100.0), (6.0, 200.0), (9.5, 300.0)])


def build_rates(
    rate_df: pd.DataFrame, branch_ids: np.ndarray, rupture_ids: np.ndarray
) -> np.ndarray:
    """Build the (source branch, rupture) rate matrix.

    Parameters
    ----------
    rate_df : pd.DataFrame
        The stored rates, with the columns branch_id, fault_rupture_id and
        rate. A rate of zero is not stored, so it is missing.
    branch_ids : np.ndarray
        The branch IDs, in the order of the rows of the matrix.
    rupture_ids : np.ndarray
        The rupture IDs, in the order of the columns of the matrix.

    Returns
    -------
    np.ndarray
        The annual rates. A missing rate is 0.
    """
    rates = np.zeros((len(branch_ids), len(rupture_ids)))
    rates[
        pd.Index(branch_ids).get_indexer(rate_df["branch_id"]),
        pd.Index(rupture_ids).get_indexer(rate_df["fault_rupture_id"]),
    ] = rate_df["rate"].to_numpy()
    return rates


def read_crustal_faults(
    db_ffp: Path, site: np.ndarray
) -> tuple[hc.RuptureSet[pd.DataFrame], np.ndarray]:
    """Read the crustal fault ruptures and the GMM inputs for one site.

    Ruptures beyond the NSHM maximum distance are removed.

    Parameters
    ----------
    db_ffp : Path
        The NSHMDB file.
    site : np.ndarray
        The site (lat, lon, depth), depth in metres.

    Returns
    -------
    rupture_set : hc.RuptureSet[pd.DataFrame]
        The rates of the crustal branches and the ruptures, with OpenQuake
        column names. Distances are in km.
    branch_weights : np.ndarray
        The weight of each source branch, with the shape (source branch,).
    """
    with NSHMDB(db_ffp) as db:
        branch_df = db.branches(component="crustal")
        rupture_ids = db.ruptures(component="crustal")["fault_rupture_id"].to_numpy()
        rate_df = pd.read_sql_query(
            "SELECT branch_id, fault_rupture_id, rate FROM fault_rupture_rate "
            f"WHERE branch_id IN ({','.join(map(str, branch_df['branch_id']))})",
            db.connection,
        )
        rows = []
        keep = np.zeros(len(rupture_ids), dtype=bool)
        # Ruptures share fault sections, so compute each section only once.
        # fault_section_id -> (planes, area in km^2, rrup in m, rjb in m)
        sections: dict[int, tuple[list[sources.Plane], float, float, float]] = {}
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "Fault planes are connected", category=UserWarning
            )
            warnings.filterwarnings(
                "ignore", "Ry0 is not well-defined", category=RuntimeWarning
            )
            for i, rupture_id in enumerate(rupture_ids):
                rupture = db.rupture(int(rupture_id))
                for s in rupture.sections:
                    if s.fault_section_id not in sections:
                        planes = s.planes
                        sections[s.fault_section_id] = (
                            planes,
                            sum(p.area for p in planes),
                            float(min(p.rrup_distance(site) for p in planes)),
                            float(min(p.rjb_distance(site) for p in planes)),
                        )
                _, areas, rrups, rjbs = zip(
                    *(sections[s.fault_section_id] for s in rupture.sections)
                )
                rrup = min(rrups) / 1000
                keep[i] = rrup <= np.interp(rupture.magnitude, *MAX_DISTANCE_MW_KM.T)
                if not keep[i]:
                    continue
                # The same as `rupture.faults`, but from the cached planes.
                faults: list[sources.Fault | sources.Plane] = [
                    sources.Fault(
                        [p for s in part for p in sections[s.fault_section_id][0]]
                    )
                    for part in rupture.fault_parts.values()
                ]
                # Area weighted means over the sections, as in OpenQuake MultiSurface.
                dip, ztor, zbot = np.array(
                    [(s.dip, s.upper_depth, s.lower_depth) for s in rupture.sections]
                ).T
                width = (zbot - ztor) / np.sin(np.radians(dip))
                rows.append(
                    {
                        "mag": rupture.magnitude,
                        "rake": rupture.rake,
                        "dip": np.average(dip, weights=areas),
                        "ztor": np.average(ztor, weights=areas),
                        "zbot": np.average(zbot, weights=areas),
                        "width": np.average(width, weights=areas),
                        "hypo_depth": (ztor.min() + zbot.max()) / 2,
                        "rrup": rrup,
                        "rjb": min(rjbs) / 1000,
                        # ponytail: GC2 Rx of all faults, not of the nearest fault.
                        "rx": sources.multi_fault_rx_ry_distance(faults, site[None])[
                            0
                        ].item()
                        / 1000,
                        "ry0": float(sources.ry0_distance(faults, site[:2])) / 1000,
                    }
                )
    rupture_df = pd.DataFrame(rows, index=rupture_ids[keep])
    rates = build_rates(rate_df, branch_df["branch_id"].to_numpy(), rupture_ids)
    return (
        hc.RuptureSet(rates[:, keep], rupture_df),
        branch_df["weight"].to_numpy(),
    )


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
    vs30: float,
    z1pt0: float,
    z2pt5: float,
    backarc: bool = False,
    periods: list[float] = PERIODS,
) -> np.ndarray:
    """Compute the mean hazard of the crustal fault ruptures at one site.

    Parameters
    ----------
    rupture_set : hc.RuptureSet[pd.DataFrame]
        The ruptures, from `read_crustal_faults`.
    source_weights : np.ndarray
        The source branch weights, from `read_crustal_faults`.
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

    Returns
    -------
    np.ndarray
        The mean annual exceedance rates at `IMLS` (g), with the shape
        (period, IML).
    """

    def _run(df: pd.DataFrame) -> xr.Dataset:
        """Run the GMCM logic tree at the site."""
        return gmm.run_nshm2022(
            gmm.constants.TectType.ACTIVE_SHALLOW,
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
        IMLS,
        n_gmm_branches=len(gmm_weights),
        n_ims=len(periods),
    )
    hazard = hc.aggregate_hazard(rupture_set, excd_prob)
    return weighted_mean(hazard.compute(), source_weights, gmm_weights)
