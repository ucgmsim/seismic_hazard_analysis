"""Read the NSHM 2022 distributed seismicity (DS) ruptures for one site.

A DS rupture is a point source at the hypocentre. The distances are:

- repi: the great circle distance to the DS source
- rjb = repi
- rrup = sqrt(repi^2 + depth^2)
- ry0 = repi
- rx = -repi (footwall side, so no hanging wall term)
"""

from pathlib import Path

import gm_models as gmm
import hazard_core as hc
import numpy as np
import pandas as pd
from nshmdb.read import NSHMDB
from qcore import geo

from . import model


def read_ds(
    db_ffp: Path,
    site: np.ndarray,
    tect_type: gmm.constants.TectType,
    max_distance_mw_km: np.ndarray | None = None,
) -> tuple[hc.RuptureSet[pd.DataFrame], np.ndarray]:
    """Read the DS ruptures and the GMM inputs for one site.

    Ruptures beyond the maximum distance are removed. Ruptures with the
    same GMM inputs are one rupture, with the sum of their rates. The negative
    binomial DS sources are used as Poisson sources with the same mean rate.

    Parameters
    ----------
    db_ffp : Path
        The NSHMDB file.
    site : np.ndarray
        The site (lat, lon, depth). The depth is not used.
    tect_type : gmm.constants.TectType
        The tectonic type.
    max_distance_mw_km : np.ndarray, optional
        The maximum distance as (Mw, km) rows, with the shape (n, 2).
        Default: the NSHM v1.0.4 value of the tectonic type.

    Returns
    -------
    rupture_set : hc.RuptureSet[pd.DataFrame]
        The rates of the source branches and the ruptures, with OpenQuake column
        names. Distances are in km. For the subduction types, only the columns
        that the GMMs use are given.
    source_weights : np.ndarray
        The weight of each source branch, with the shape (source branch,).
    """
    if max_distance_mw_km is None:
        max_distance_mw_km = model.MAX_DISTANCE_MW_KM[tect_type]
    rate_dfs = []
    with NSHMDB(db_ffp) as db:
        parts, source_weights = model.read_source_branches(db, tect_type)
        # Branches share DS rate sets, so read each rate set only once.
        rate_sets = parts.drop_duplicates("ds_rate_set_id")
        for branch_id, rate_set_id in zip(
            rate_sets["branch_id"], rate_sets["ds_rate_set_id"]
        ):
            df = db.ds_ruptures(branch_id=int(branch_id))
            repi = geo.get_distances(
                df[["lon", "lat"]].to_numpy(), float(site[1]), float(site[0])
            )
            df = df.assign(
                ds_rate_set_id=rate_set_id,
                repi=repi,
                rrup=np.hypot(repi, df["hypocentre_depth"]),
            )
            rate_dfs.append(
                df[
                    model.within_max_distance(
                        max_distance_mw_km, df["magnitude"], df["rrup"]
                    )
                ]
            )
    df = pd.concat(rate_dfs, ignore_index=True)
    depth = df["hypocentre_depth"]
    inputs = pd.DataFrame(
        {
            "mag": df["magnitude"],
            "rrup": df["rrup"],
            "ztor": depth,
            "hypo_depth": depth,
        }
    )
    if tect_type == model.TectType.ACTIVE_SHALLOW:
        zbot = df["lower_seismogenic_depth"]
        inputs = inputs.assign(
            rake=df["rake"],
            dip=df["dip"],
            zbot=zbot,
            width=(zbot - depth) / np.sin(np.radians(df["dip"])),
            rjb=df["repi"],
            rx=-df["repi"],
            ry0=df["repi"],
        )
    rupture_idx = inputs.groupby(list(inputs.columns), sort=False).ngroup()
    rupture_df = inputs[~rupture_idx.duplicated()].reset_index(drop=True)
    rate_df = (
        df.assign(rupture_idx=rupture_idx)
        .groupby(["ds_rate_set_id", "rupture_idx"], as_index=False)["rate"]
        .sum()
    )
    rates = model.build_source_rates(
        rate_df,
        parts["source_idx"].to_numpy(),
        parts["ds_rate_set_id"].to_numpy(),
        np.arange(len(rupture_df)),
    )
    return hc.RuptureSet(rates, rupture_df), source_weights
