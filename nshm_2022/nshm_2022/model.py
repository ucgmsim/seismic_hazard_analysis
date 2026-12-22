"""The NSHM 2022 source branches, maximum distances and rate matrices."""

import gm_models as gmm
import numpy as np
import numpy.typing as npt
import pandas as pd
from nshmdb.read import NSHMDB

TectType = gmm.constants.TectType

# The source model components of each tectonic type. The source branches of a
# tectonic type are the branches of its first component. A hikurangi branch also
# uses its coupled puysegur branch.
COMPONENTS = {
    TectType.ACTIVE_SHALLOW: ("crustal",),
    TectType.SUBDUCTION_INTERFACE: ("hikurangi", "puysegur"),
    TectType.SUBDUCTION_SLAB: ("slab",),
}
_SUBDUCTION_DISTANCE = np.array([(5.0, 0.0), (6.0, 200.0), (10.0, 500.0)])
# NSHM v1.0.4 maximum distance (OpenQuake `maximum_distance`), as (Mw, km).
# The default of the readers. Interpolated linearly, constant outside the Mw range.
MAX_DISTANCE_MW_KM = {
    TectType.ACTIVE_SHALLOW: np.array(
        [(4.0, 0.0), (5.0, 100.0), (6.0, 200.0), (9.5, 300.0)]
    ),
    TectType.SUBDUCTION_INTERFACE: _SUBDUCTION_DISTANCE,
    TectType.SUBDUCTION_SLAB: _SUBDUCTION_DISTANCE,
}


def within_max_distance(
    max_distance_mw_km: np.ndarray, mag: npt.ArrayLike, rrup: npt.ArrayLike
) -> np.ndarray | np.bool_:
    """Check which ruptures are within the maximum distance.

    Parameters
    ----------
    max_distance_mw_km : np.ndarray
        The maximum distance as (Mw, km) rows, with the shape (n, 2). It is
        interpolated linearly, and is constant outside the Mw range.
    mag : array_like
        The magnitudes.
    rrup : array_like
        The rupture distances (km).

    Returns
    -------
    np.ndarray or np.bool_
        True for the ruptures to keep.
    """
    max_rrup = np.interp(
        np.asarray(mag, dtype=float), *np.asarray(max_distance_mw_km).T
    )
    return np.asarray(rrup) <= max_rrup


def read_source_branches(
    db: NSHMDB, tect_type: gmm.constants.TectType
) -> tuple[pd.DataFrame, np.ndarray]:
    """Read the source branches of a tectonic type.

    Parameters
    ----------
    db : NSHMDB
        The open database.
    tect_type : gmm.constants.TectType
        The tectonic type.

    Returns
    -------
    parts : pd.DataFrame
        One row per database branch that a source branch uses, with the columns
        source_idx (the index of the source branch), component, branch_id and
        ds_rate_set_id. An interface source branch has two rows.
    source_weights : np.ndarray
        The weight of each source branch, with the shape (source branch,). An
        interface source branch has the weight of its hikurangi branch.
    """
    branch_df = db.branches().set_index("branch_id", drop=False)
    primary = branch_df[branch_df["component"] == COMPONENTS[tect_type][0]]
    parts = [primary.assign(source_idx=np.arange(len(primary)))]
    if tect_type == TectType.SUBDUCTION_INTERFACE:
        puysegur_ids = db.paths().drop_duplicates("hikurangi_branch_id")
        coupled = branch_df.loc[
            puysegur_ids.set_index("hikurangi_branch_id").loc[
                primary.index, "puysegur_branch_id"
            ]
        ]
        parts.append(coupled.assign(source_idx=np.arange(len(primary))))
    return (
        pd.concat(parts, ignore_index=True)[
            ["source_idx", "component", "branch_id", "ds_rate_set_id"]
        ],
        primary["weight"].to_numpy(),
    )


def build_rates(
    rate_df: pd.DataFrame, branch_ids: np.ndarray, rupture_ids: np.ndarray
) -> np.ndarray:
    """Build the (branch, rupture) rate matrix.

    Parameters
    ----------
    rate_df : pd.DataFrame
        The rates. The first column is the branch (or DS rate set) ID, the
        second column is the rupture ID, and the column rate is the rate. A rate
        of zero is not stored, so it is missing.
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
        pd.Index(branch_ids).get_indexer(rate_df.iloc[:, 0]),
        pd.Index(rupture_ids).get_indexer(rate_df.iloc[:, 1]),
    ] = rate_df["rate"].to_numpy()
    return rates


def build_source_rates(
    rate_df: pd.DataFrame,
    source_idx: np.ndarray,
    branch_ids: np.ndarray,
    rupture_ids: np.ndarray,
) -> np.ndarray:
    """Build the (source branch, rupture) rate matrix.

    Parameters
    ----------
    rate_df : pd.DataFrame
        The rates, as for `build_rates`.
    source_idx : np.ndarray
        The source branch index of each part, from `read_source_branches`.
    branch_ids : np.ndarray
        The branch (or DS rate set) ID of each part. Source branches can share
        an ID. The rates of the parts of one source branch add.
    rupture_ids : np.ndarray
        The rupture IDs, in the order of the columns of the matrix.

    Returns
    -------
    np.ndarray
        The annual rates.
    """
    ids, id_idx = np.unique(branch_ids, return_inverse=True)
    rates = np.zeros((source_idx.max() + 1, len(rupture_ids)))
    np.add.at(rates, source_idx, build_rates(rate_df, ids, rupture_ids)[id_idx])
    return rates
