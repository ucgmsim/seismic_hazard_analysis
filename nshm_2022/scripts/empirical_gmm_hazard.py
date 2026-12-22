"""Compute the NSHM 2022 hazard per tectonic type with the NSHM 2022 GMCM logic tree."""

import time
from pathlib import Path
from typing import Annotated

import gm_models as gmm
import hazard_core as hc
import numpy as np
import pandas as pd
import typer
import xarray as xr

import nshm_2022 as nshm


def main(
    db_ffp: Annotated[Path, typer.Argument(help="NSHMDB file.")],
    output_ffp: Annotated[Path, typer.Argument(help="Output netCDF file.")],
    lat: float = -43.5381,
    lon: float = 172.6474,
    vs30: float = 180.7414,
    z1pt0: Annotated[float, typer.Option(help="Z1.0 in km.")] = 0.337,
    z2pt5: Annotated[float, typer.Option(help="Z2.5 in km.")] = 5.75,
    backarc: bool = False,
    periods: Annotated[list[float] | None, typer.Option(help="pSA periods.")] = None,
    n_imls: Annotated[
        int, typer.Option(min=2, help="IML count, log-spaced from 1e-4 to 5 g.")
    ] = len(nshm.IMLS),
) -> None:
    """Compute the mean hazard of each tectonic type, and the total, at one site.

    The hazard of a tectonic type is the hazard of its fault and DS sources. Each
    GMCM branch is predicted on its own. The mean hazard is the weighted mean over
    the source branches and the GMCM branches.

    Parameters
    ----------
    db_ffp : Path
        The NSHMDB file.
    output_ffp : Path
        The output netCDF file. The variable `hazard` has the annual exceedance
        rates with the dims (tect_type, period, iml), where tect_type includes
        "total" (the sum over the tectonic types) and iml is in g. The variables
        `n_fault_ruptures` and `n_ds_ruptures` have the rupture counts. The
        attributes have the run settings.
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
    n_imls : int
        The number of log-spaced IMLs between the minimum and maximum of
        `nshm_2022.IMLS`, for all periods. Default: the count of `nshm_2022.IMLS`.
    """
    periods = periods or nshm.PERIODS
    imls = np.geomspace(nshm.IMLS[0], nshm.IMLS[-1], n_imls)
    site = np.array([lat, lon, 0.0])
    names, hazards, n_fault, n_ds = [], [], [], []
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
            imls=imls,
        )
        names.append(name)
        hazards.append(hazard)
        n_fault.append(len(faults.ruptures))
        n_ds.append(len(ds.ruptures))
        print(
            f"{name}: {n_fault[-1]} fault and {n_ds[-1]} DS ruptures, faults {faults_done - start:.1f} s, "
            f"DS {ds_done - faults_done:.1f} s, "
            f"hazard {time.perf_counter() - ds_done:.1f} s"
        )
    # Annual exceedance rates add over the tectonic types.
    names.append("total")
    hazards.append(sum(hazards))
    n_fault.append(sum(n_fault))
    n_ds.append(sum(n_ds))
    hazard_ds = xr.Dataset(
        {
            "hazard": (("tect_type", "period", "iml"), np.stack(hazards)),
            "n_fault_ruptures": ("tect_type", n_fault),
            "n_ds_ruptures": ("tect_type", n_ds),
        },
        coords={"tect_type": names, "period": periods, "iml": imls},
        attrs={
            "lat": lat,
            "lon": lon,
            "vs30": vs30,
            # netCDF attributes cannot be bool.
            "vs30measured": 1,
            "z1pt0_km": z1pt0,
            "z2pt5_km": z2pt5,
            "backarc": int(backarc),
            "im": "pSA",
            "iml_units": "g",
            "gmm": f"NSHM 2022 GMCM logic tree, each branch separate, truncated at {nshm.TRUNCATION_LEVEL} sigma",
            "db": db_ffp.name,
        },
    )
    hazard_ds.to_netcdf(output_ffp, engine="h5netcdf")


if __name__ == "__main__":
    typer.run(main)
