"""Read the NZ NSHM 2010 source model files and compute the empirical GMM hazard."""

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gm_models as gmm
import hazard_core as hc
import numpy as np
import pandas as pd
from qcore import coordinates

RESOURCES_DIR = Path(__file__).parent / "resources"
FAULT_ERF_FFP = RESOURCES_DIR / "NZ_FLTmodel_2010.txt"
DS_ERF_FFP = RESOURCES_DIR / "NZ_DSmodel_2010.txt"
DS_BACKGROUND_FFP = RESOURCES_DIR / "NZBCK211_OpenSHA.txt"
PERIODS = [0.01, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
IMLS = np.geomspace(1e-4, 5.0, 100)  # g
# Ruptures further than this from the site (km) are ignored.
MAX_RRUP = 500.0
# Ruptures per thread task. The GMMs release the GIL, so the chunks run in parallel.
CHUNK_SIZE = 5000


def read_ds_erf(ffp: Path = DS_ERF_FFP) -> pd.DataFrame:
    """Read the distributed seismicity (DS) ERF file.

    Parameters
    ----------
    ffp : Path
        The path to the DS ERF file.

    Returns
    -------
    pd.DataFrame
        One row per rupture, indexed by rupture_name, with the
        columns annual_rec_prob and mw.
    """
    return pd.read_csv(ffp, index_col="rupture_name")


def read_ds_background(ffp: Path = DS_BACKGROUND_FFP) -> pd.DataFrame:
    """Read the distributed seismicity (DS) background file (OpenSHA format).

    It gives the location, rake and dip of each DS source, which the DS ERF
    file does not have.

    Parameters
    ----------
    ffp : Path
        The path to the DS background file.

    Returns
    -------
    pd.DataFrame
        One row per DS source, indexed by source_name (``lat_lon_depth``,
        as in the DS ERF rupture names). Depth is in km.
    """
    background_df = pd.read_csv(
        ffp,
        skiprows=5,
        sep=r"\s+",
        header=None,
        names=[
            "a",
            "b",
            "mw_min",
            "mw_cutoff",
            "n_mags",
            "tot_cum_rate",
            "lat",
            "lon",
            "depth",
            "rake",
            "dip",
            "tectonic_type",
        ],
    )
    background_df.index = (
        background_df["lat"].map("{:.1f}".format)
        + "_"
        + background_df["lon"].map("{:.1f}".format)
        + "_"
        + background_df["depth"].map("{:.1f}".format)
    ).rename("source_name")
    return background_df


def read_fault_erf(ffp: Path = FAULT_ERF_FFP) -> pd.DataFrame:
    """Read the fault ERF file.

    Parameters
    ----------
    ffp : Path
        The path to the fault ERF file.

    Returns
    -------
    pd.DataFrame
        One row per fault, indexed by fault name. The trace column
        holds an (n, 2) array of the (lon, lat) trace points.
    """
    # The first block is the file header, each later block is one fault.
    blocks = re.split(r"\n\s*\n", Path(ffp).read_text().strip())[1:]
    faults = []
    for block in blocks:
        rows = [line.split() for line in block.splitlines()]
        n_points = int(rows[11][0])
        faults.append(
            {
                "name": rows[0][0],
                "tectonic_type": rows[1][0],
                "fault_type": rows[1][1],
                "length": float(rows[2][0]),
                "length_sigma": float(rows[2][1]),
                "dip": float(rows[3][0]),
                "dip_sigma": float(rows[3][1]),
                "dip_dir": float(rows[4][0]),
                "rake": float(rows[5][0]),
                "dbottom": float(rows[6][0]),
                "dbottom_sigma": float(rows[6][1]),
                "dtop": float(rows[7][0]),
                "dtop_min": float(rows[7][1]),
                "dtop_max": float(rows[7][2]),
                "slip_rate": float(rows[8][0]),
                "slip_rate_sigma": float(rows[8][1]),
                "coupling_coeff": float(rows[9][0]),
                "coupling_coeff_sigma": float(rows[9][1]),
                "mw": float(rows[10][0]),
                "recur_int_median": float(rows[10][1]),
                "trace": np.array(rows[12 : 12 + n_points], dtype=float),
            }
        )
    return pd.DataFrame(faults).set_index("name")


def get_ds_rupture_df(
    ds_erf_df: pd.DataFrame, background_df: pd.DataFrame, site: np.ndarray
) -> pd.DataFrame:
    """Get the GMM inputs of the DS (point source) ruptures for one site.

    Parameters
    ----------
    ds_erf_df : pd.DataFrame
        The DS ERF, from `read_ds_erf`.
    background_df : pd.DataFrame
        The DS sources, from `read_ds_background`.
    site : np.ndarray
        The site (lat, lon, depth), depth in metres.

    Returns
    -------
    pd.DataFrame
        The rupture parameters, site to source distances (km) and annual
        rates, with OpenQuake column names, indexed by rupture name.
    """
    # Rupture names are "{source_name}--{mw}_{tectonic_type}".
    source_df = background_df.loc[ds_erf_df.index.str.split("--").str[0]]
    locations = source_df[["lat", "lon", "depth"]].to_numpy() * [1, 1, 1000]
    rjb = coordinates.distance_between_wgs_depth_coordinates(
        locations[:, :2], site[None, :2]
    )
    return pd.DataFrame(
        {
            "mag": ds_erf_df["mw"].to_numpy(),
            "rake": source_df["rake"].to_numpy(),
            "dip": source_df["dip"].to_numpy(),
            "ztor": source_df["depth"].to_numpy(),
            "zbot": source_df["depth"].to_numpy(),
            "hypo_depth": source_df["depth"].to_numpy(),
            "width": 0.0,
            "rrup": coordinates.distance_between_wgs_depth_coordinates(
                locations, site[None]
            )
            / 1000,
            "rjb": rjb / 1000,
            # As in CS200: Rx and Ry0 are set to Rjb for point sources.
            "rx": rjb / 1000,
            "ry0": rjb / 1000,
            "tectonic_type": source_df["tectonic_type"].to_numpy(),
            # The ERF gives annual probabilities, convert them to annual rates.
            "rate": -np.log1p(-ds_erf_df["annual_rec_prob"].to_numpy()),
        },
        index=ds_erf_df.index,
    )


def get_hazard(
    source_type: str,
    rupture_df: pd.DataFrame,
    vs30: float,
    z1pt0: float,
    z2pt5: float,
    backarc: bool,
) -> dict[tuple[str, float], np.ndarray]:
    """Compute the empirical GMM hazard of one source type, per tectonic type.

    Parameters
    ----------
    source_type : str
        The source type, "ds" or "fault". Used in the rupture set names.
    rupture_df : pd.DataFrame
        The ruptures, from `get_ds_rupture_df` or `get_fault_rupture_df`, with
        a "rate" column.
    vs30 : float
        Site Vs30 (m/s).
    z1pt0 : float
        Site Z1.0 (km).
    z2pt5 : float
        Site Z2.5 (km).
    backarc : bool
        Whether the site is in the backarc region.

    Returns
    -------
    dict[tuple[str, float], np.ndarray]
        The annual exceedance rates at the IMLs, keyed by
        (rupture set, period).
    """
    hazard = {}
    rupture_df = rupture_df.loc[rupture_df["rrup"] <= MAX_RRUP].assign(
        vs30=vs30,
        vs30measured=True,
        z1pt0=z1pt0,
        z2pt5=z2pt5,
        backarc=backarc,
    )
    for tect_type_str, tect_rupture_df in rupture_df.groupby("tectonic_type"):
        tect_type = gmm.constants.TectType(tect_type_str)

        def gm_pred_fn(
            df: pd.DataFrame, tect_type: gmm.constants.TectType = tect_type
        ) -> tuple[np.ndarray, np.ndarray]:
            gm_ds = gmm.run_nshm2022(tect_type, df, "pSA", PERIODS)
            return (
                gm_ds["ln_mean"].values[None],
                gm_ds["std_total"].values[None],
            )

        def chunk_hazard(chunk_df: pd.DataFrame) -> np.ndarray:
            rupture_set = hc.RuptureSet(chunk_df["rate"].to_numpy()[None, :], chunk_df)
            return hc.compute_parametric_hazard(rupture_set, gm_pred_fn, IMLS)

        chunk_dfs = [
            tect_rupture_df.iloc[i : i + CHUNK_SIZE]
            for i in range(0, len(tect_rupture_df), CHUNK_SIZE)
        ]
        with ThreadPoolExecutor() as executor:
            tect_hazard = sum(executor.map(chunk_hazard, chunk_dfs))
        for period, period_hazard in zip(PERIODS, tect_hazard[0, 0], strict=True):
            hazard[(f"{source_type}_{tect_type_str}", period)] = period_hazard
        print(f"Done {source_type} {tect_type_str}")
    return hazard


def write_hazard_csv(
    hazard: dict[tuple[str, float], np.ndarray], output_ffp: Path
) -> None:
    """Write the hazard curves, plus their "total" rupture set, to a CSV file.

    Parameters
    ----------
    hazard : dict[tuple[str, float], np.ndarray]
        The annual exceedance rates at the IMLs, keyed by (rupture set, period).
    output_ffp : Path
        The output CSV file. Rows are (rupture set, period), columns are the
        IMLs (g). The "total" rupture set is the sum of all rupture sets.
    """
    df = pd.DataFrame(
        list(hazard.values()),
        index=pd.MultiIndex.from_tuples(hazard, names=["rupture_set", "period"]),
        columns=IMLS,
    )
    total_df = df.groupby(level="period").sum()
    total_df.index = pd.MultiIndex.from_product([["total"], total_df.index])
    pd.concat([df, total_df]).to_csv(output_ffp)
