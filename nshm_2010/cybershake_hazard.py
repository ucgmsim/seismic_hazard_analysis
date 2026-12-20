# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "duckdb<1.6",  # ibis 12 calls fetch_arrow_table, removed in duckdb 1.6.
#     "hazard-core",
#     "numpy",
#     "pandas",
#     "qcore-utils",
#     "source-modelling",
#     "typer",
#     "ucgmsim-gmm",
#     "ucgmsim-imdb",
# ]
#
# [tool.uv.sources]
# hazard-core = { path = "../hazard_core", editable = true }
# source-modelling = { path = "../../source_modelling", editable = true }
# ucgmsim-gmm = { path = "../../Empirical_Engine/gm_models" }
# ucgmsim-imdb = { path = "../../imdb", editable = true }
# ///
"""Compute the NSHM 2010 hazard with CyberShake NZ faults and empirical DS.

The ground motions are the simulated realisations in an IMDB (e.g. CyberShake
NZ v25.6). Each realisation of a fault has equal weight. Only the fault ERF is
used for the faults: faults without simulations are ignored, and so are faults
whose simulation domain does not include the site.
The DS (background) hazard uses the NSHM 2022 GMCM logic tree, as in
`empirical_gmm_hazard.py`. The site Vs30, Z1.0 and Z2.5 come from the IMDB.
CyberShake geom is mixed with the empirical RotD50.
"""

import json
from pathlib import Path
from typing import Annotated

import hazard_core as hc
import numpy as np
import pandas as pd
import typer
from imdb import IMDB

import common

IMDB_FFP = Path("/Users/claudy/dev/work/data/gm_datasets/cs25p6_imdb.duckdb")
COMPONENT = "geom"


def main(
    output_ffp: Annotated[Path, typer.Argument(help="Output CSV file.")],
    site_id: str = "CCCC",
    imdb_ffp: Path = IMDB_FFP,
) -> None:
    """Compute the NSHM 2010 CyberShake fault and empirical DS hazard at one site.

    Parameters
    ----------
    output_ffp : Path
        The output CSV file. Rows are (rupture set, period), columns are the
        IMLs (g), values are the annual exceedance rates. The "total" rupture
        set is the sum of all fault and DS rupture sets. The run settings are saved next to
        it, with a .json suffix.
    site_id : str
        The IMDB site ID.
    imdb_ffp : Path
        The IMDB with the simulated ground motions.
    """
    fault_erf_df = common.read_fault_erf()
    filters = {"site_ids": [site_id], "kind": "simulated", "component": COMPONENT}
    with IMDB(imdb_ffp) as db:
        missing = fault_erf_df.index.difference(db.get_events().index)
        site = db.get_sites().loc[site_id]
        psa_df = db.get_psa(periods=common.PERIODS, **filters).join(
            db.get_records(**filters)["event_id"]
        )
    print(f"Ignored {len(missing)} faults without simulations: {list(missing)}")
    print(f"{psa_df['event_id'].nunique()} simulated faults at {site_id}")

    hazard = {}
    # As in the empirical GMM hazard, volcanic faults are in the active shallow set.
    tect_types = fault_erf_df["tectonic_type"].replace({"VOLCANIC": "ACTIVE_SHALLOW"})
    for tect_type, tect_erf_df in fault_erf_df.groupby(tect_types):

        def gm_pred_fn(
            df: pd.DataFrame, fault_names: pd.Index = tect_erf_df.index
        ) -> tuple[np.ndarray, np.ndarray]:
            return (
                df[[str(p) for p in common.PERIODS]].to_numpy(),
                fault_names.get_indexer(df["event_id"]),
            )

        rupture_set = hc.RuptureSet(
            (1 / tect_erf_df["recur_int_median"]).to_numpy()[None, :],
            psa_df.loc[psa_df["event_id"].isin(tect_erf_df.index)],
        )
        tect_hazard = hc.compute_nonparametric_hazard(
            rupture_set, gm_pred_fn, common.IMLS
        )
        for period, period_hazard in zip(common.PERIODS, tect_hazard[0], strict=True):
            hazard[(f"fault_{tect_type}", period)] = period_hazard

    site_loc = np.array([site["lat"], site["lon"], 0.0])
    ds_erf_df = common.read_ds_erf()
    ds_rupture_df = common.get_ds_rupture_df(
        ds_erf_df, common.read_ds_background(), site_loc
    ).assign(rate=-np.log1p(-ds_erf_df["annual_rec_prob"]))
    # The IMDB has no backarc flag, so use the non-backarc default.
    hazard |= common.get_hazard(
        "ds",
        ds_rupture_df,
        vs30=float(site["vs30"]),
        z1pt0=float(site["z1p0"]),
        z2pt5=float(site["z2p5"]),
        backarc=False,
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
                "site_id": site_id,
                "lat": float(site["lat"]),
                "lon": float(site["lon"]),
                "vs30": float(site["vs30"]),
                "z1pt0_km": float(site["z1p0"]),
                "z2pt5_km": float(site["z2p5"]),
                "backarc": False,
                "im": "pSA",
                "iml_units": "g",
                "component": COMPONENT,
                "ds_component": "rotd50",
                "ds_gmm": "NSHM 2022 GMCM logic tree, moment-matched to one "
                "ln-normal (gm_models.run_nshm2022), untruncated",
                "max_rrup_km": common.MAX_RRUP,
                "imdb": imdb_ffp.name,
                "fault_erf": common.FAULT_ERF_FFP.name,
                "ds_erf": common.DS_ERF_FFP.name,
                "ds_background": common.DS_BACKGROUND_FFP.name,
                "n_simulated_faults_at_site": int(psa_df["event_id"].nunique()),
                "ignored_faults": list(missing),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    typer.run(main)
