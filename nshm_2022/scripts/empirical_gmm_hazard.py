"""Compute the NSHM 2022 crustal fault hazard with the NSHM 2022 GMCM logic tree."""

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer

import nshm_2022 as nshm


def main(
    db_ffp: Annotated[Path, typer.Argument(help="NSHMDB file.")],
    output_ffp: Annotated[Path, typer.Argument(help="Output CSV file.")],
    lat: float = -43.5381,
    lon: float = 172.6474,
    vs30: float = 180.7414,
    z1pt0: Annotated[float, typer.Option(help="Z1.0 in km.")] = 0.337,
    z2pt5: Annotated[float, typer.Option(help="Z2.5 in km.")] = 5.75,
    backarc: bool = False,
    periods: Annotated[list[float] | None, typer.Option(help="pSA periods.")] = None,
) -> None:
    """Compute the mean hazard of the crustal fault ruptures at one site.

    Each GMCM branch is predicted on its own. The mean hazard is the weighted
    mean over the source branches and the GMCM branches.

    Parameters
    ----------
    db_ffp : Path
        The NSHMDB file.
    output_ffp : Path
        The output CSV file. Rows are periods, columns are the IMLs (g),
        values are the annual exceedance rates. The run settings are saved
        next to it, with a .json suffix.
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
    rupture_set, source_weights = nshm.read_crustal_faults(
        db_ffp, np.array([lat, lon, 0.0])
    )
    hazard = nshm.get_mean_hazard(
        rupture_set, source_weights, vs30, z1pt0, z2pt5, backarc, periods
    )
    df = pd.DataFrame(hazard, index=pd.Index(periods, name="period"), columns=nshm.IMLS)
    df.to_csv(output_ffp)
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
                "n_ruptures": len(rupture_set.ruptures),
                "gmm": "NSHM 2022 GMCM logic tree, each branch separate, untruncated",
                "db": db_ffp.name,
            },
            indent=2,
        )
    )

    print("wtf")


if __name__ == "__main__":
    typer.run(main)
