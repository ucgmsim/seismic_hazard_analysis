"""Compute the NSHM 2022 hazard per tectonic type with the NSHM 2022 GMCM logic tree."""

import json
import time
from pathlib import Path
from typing import Annotated

import gm_models as gmm
import hazard_core as hc
import numpy as np
import pandas as pd
import typer

import nshm_2022 as nshm


def main(
    db_ffp: Annotated[Path, typer.Argument(help="NSHMDB file.")],
    output_ffp: Annotated[Path, typer.Argument(help="Output CSV file name stem.")],
    lat: float = -43.5381,
    lon: float = 172.6474,
    vs30: float = 180.7414,
    z1pt0: Annotated[float, typer.Option(help="Z1.0 in km.")] = 0.337,
    z2pt5: Annotated[float, typer.Option(help="Z2.5 in km.")] = 5.75,
    backarc: bool = False,
    periods: Annotated[list[float] | None, typer.Option(help="pSA periods.")] = None,
) -> None:
    """Compute the mean hazard of each tectonic type at one site.

    The hazard of a tectonic type is the hazard of its fault and DS sources. Each
    GMCM branch is predicted on its own. The mean hazard is the weighted mean over
    the source branches and the GMCM branches.

    Parameters
    ----------
    db_ffp : Path
        The NSHMDB file.
    output_ffp : Path
        The output CSV file. One file per tectonic type is written, with the
        type added to the name, e.g. out_active_shallow.csv. Rows are periods,
        columns are the IMLs (g), values are the annual exceedance rates. The
        run settings are saved in output_ffp with a .json suffix.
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
    periods : list[float], optional
        The pSA periods. Default: the periods of `nshm_2022.PERIODS`.
    """
    periods = periods or nshm.PERIODS
    site = np.array([lat, lon, 0.0])
    n_ruptures = {}
    for tect_type in (
        gmm.constants.TectType.ACTIVE_SHALLOW,
        gmm.constants.TectType.SUBDUCTION_INTERFACE,
        gmm.constants.TectType.SUBDUCTION_SLAB,
    ):
        name = tect_type.name.lower()
        start = time.perf_counter()
        faults, source_weights = nshm.read_faults(db_ffp, site, tect_type)
        faults_done = time.perf_counter()
        ds, _ = nshm.read_ds(db_ffp, site, tect_type)
        ds_done = time.perf_counter()
        rupture_set = hc.RuptureSet(
            np.hstack([faults.rates, ds.rates]),
            pd.concat([faults.ruptures, ds.ruptures], ignore_index=True),
        )
        hazard = nshm.get_mean_hazard(
            rupture_set,
            source_weights,
            tect_type,
            vs30,
            z1pt0,
            z2pt5,
            backarc,
            periods,
        )
        n_ruptures[name] = {"fault": len(faults.ruptures), "ds": len(ds.ruptures)}
        print(
            f"{name}: {n_ruptures[name]} ruptures, faults {faults_done - start:.1f} s, "
            f"DS {ds_done - faults_done:.1f} s, "
            f"hazard {time.perf_counter() - ds_done:.1f} s"
        )
        pd.DataFrame(
            hazard, index=pd.Index(periods, name="period"), columns=nshm.IMLS
        ).to_csv(output_ffp.with_name(f"{output_ffp.stem}_{name}.csv"))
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
                "n_ruptures": n_ruptures,
                "gmm": f"NSHM 2022 GMCM logic tree, each branch separate, truncated at {nshm.TRUNCATION_LEVEL} sigma",
                "db": db_ffp.name,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    typer.run(main)
