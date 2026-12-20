"""Read the NZ NSHM 2010 source model files."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

RESOURCES_DIR = Path(__file__).parent / "resources"
FAULT_ERF_FFP = RESOURCES_DIR / "NZ_FLTmodel_2010.txt"
DS_ERF_FFP = RESOURCES_DIR / "NZ_DSmodel_2015.txt"
DS_BACKGROUND_FFP = (
    RESOURCES_DIR / "NZBCK2015_Chch50yearsAftershock_OpenSHA_modType4.txt"
)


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
