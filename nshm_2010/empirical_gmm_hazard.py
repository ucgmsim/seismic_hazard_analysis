# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "hazard-core",
#     "numpy",
#     "pandas",
#     "qcore-utils",
#     "source-modelling",
#     "typer",
#     "ucgmsim-gmm",
# ]
#
# [tool.uv.sources]
# hazard-core = { path = "../hazard_core", editable = true }
# source-modelling = { path = "../../source_modelling", editable = true }
# ucgmsim-gmm = { path = "../../Empirical_Engine/gm_models" }
# ///
"""Compute the NSHM 2010 hazard with the NZ NSHM 2022 empirical GMM logic tree.

As in CyberShake NZ v25.6 (CS200), the GMMs come from the NSHM 2022 GMCM logic
tree (Bradley et al. 2024), run with `gm_models.run_nshm2022` (pSA only).
As in CS200, the logic tree is treated as a single GMM: its branches are
combined into one ln-normal distribution (`ln_mean` and `std_total` of
`run_nshm2022`), and the hazard is computed once per rupture set (source type
and tectonic type).
"""

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from source_modelling import sources

import common


def get_fault_rupture_df(fault_erf_df: pd.DataFrame, site: np.ndarray) -> pd.DataFrame:
    """Get the GMM inputs of the fault ruptures for one site.

    Parameters
    ----------
    fault_erf_df : pd.DataFrame
        The fault ERF, from `common.read_fault_erf`.
    site : np.ndarray
        The site (lat, lon, depth), depth in metres.

    Returns
    -------
    pd.DataFrame
        The rupture parameters and site to source distances (km), with
        OpenQuake column names, indexed by fault name.
    """
    rows = []
    for fault_erf in fault_erf_df.itertuples():
        fault = sources.Fault.from_trace_points(
            fault_erf.trace[:, ::-1],
            fault_erf.dtop,
            fault_erf.dbottom,
            fault_erf.dip,
            dip_dir=fault_erf.dip_dir,
        )
        rx, _ = fault.rx_ry_distance(site[:2])
        rows.append(
            {
                "rrup": fault.rrup_distance(site) / 1000,
                "rjb": fault.rjb_distance(site) / 1000,
                "rx": float(rx) / 1000,
                "ry0": float(sources.ry0_distance(fault, site[:2])) / 1000,
                "width": fault.width,
            }
        )
    return pd.DataFrame(rows, index=fault_erf_df.index).assign(
        mag=fault_erf_df["mw"],
        rake=fault_erf_df["rake"],
        dip=fault_erf_df["dip"],
        ztor=fault_erf_df["dtop"],
        zbot=fault_erf_df["dbottom"],
        hypo_depth=(fault_erf_df["dtop"] + fault_erf_df["dbottom"]) / 2,
        # As in CS200, volcanic faults use the active shallow GMMs.
        tectonic_type=fault_erf_df["tectonic_type"].replace(
            {"VOLCANIC": "ACTIVE_SHALLOW"}
        ),
    )


def main(
    output_ffp: Annotated[Path, typer.Argument(help="Output CSV file.")],
    lat: float = -43.5381,
    lon: float = 172.6474,
    vs30: float = 180.7414,
    z1pt0: Annotated[float, typer.Option(help="Z1.0 in km.")] = 0.337,
    z2pt5: Annotated[float, typer.Option(help="Z2.5 in km.")] = 5.75,
    backarc: bool = False,
) -> None:
    """Compute the NSHM 2010 empirical GMM hazard at one site.

    Parameters
    ----------
    output_ffp : Path
        The output CSV file. Rows are (rupture set, period), columns are the
        IMLs (g), values are the annual exceedance rates. The "total" rupture
        set is the sum of all rupture sets. The run settings are saved next to
        it, with a .json suffix.
    lat : float
        Site latitude.
    lon : float
        Site longitude.
    vs30 : float
        Site Vs30 (m/s).
    z1pt0 : float
        Site Z1.0 (km).
    z2pt5 : float
        Site Z2.5 (km).
    backarc : bool
        Whether the site is in the backarc region.
    """
    site = np.array([lat, lon, 0.0])
    ds_erf_df = common.read_ds_erf()
    fault_erf_df = common.read_fault_erf()

    rupture_dfs = {
        # The ERF gives annual probabilities, convert them to annual rates.
        "ds": common.get_ds_rupture_df(
            ds_erf_df, common.read_ds_background(), site
        ).assign(rate=-np.log1p(-ds_erf_df["annual_rec_prob"])),
        "fault": get_fault_rupture_df(fault_erf_df, site).assign(
            rate=1 / fault_erf_df["recur_int_median"]
        ),
    }

    hazard = {}
    for source_type, rupture_df in rupture_dfs.items():
        hazard |= common.get_hazard(
            source_type,
            rupture_df,
            vs30=vs30,
            z1pt0=z1pt0,
            z2pt5=z2pt5,
            backarc=backarc,
        )

    df = pd.DataFrame(
        list(hazard.values()),
        index=pd.MultiIndex.from_tuples(hazard, names=["rupture_set", "period"]),
        columns=common.IMLS,
    )
    total_df = df.groupby(level="period").sum()
    total_df.index = pd.MultiIndex.from_product([["total"], total_df.index])
    pd.concat([df, total_df]).to_csv(output_ffp)
    output_ffp.with_suffix(".json").write_text(
        json.dumps(
            {
                "lat": lat,
                "lon": lon,
                "vs30": vs30,
                "vs30measured": True,
                "z1pt0_km": z1pt0,
                "z2pt5_km": z2pt5,
                "backarc": backarc,
                "im": "pSA",
                "iml_units": "g",
                "gmm": "NSHM 2022 GMCM logic tree, moment-matched to one "
                "ln-normal (gm_models.run_nshm2022), untruncated",
                "max_rrup_km": common.MAX_RRUP,
                "fault_erf": common.FAULT_ERF_FFP.name,
                "ds_erf": common.DS_ERF_FFP.name,
                "ds_background": common.DS_BACKGROUND_FFP.name,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    typer.run(main)
