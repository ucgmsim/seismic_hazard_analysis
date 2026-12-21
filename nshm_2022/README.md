# nshm-2022

Support for the NZ National Seismic Hazard Model 2022 (NSHM 2022) in probabilistic seismic hazard analysis (PSHA). The package reads the model from NSHMDB (the `nshmdb` package) and uses `hazard_core` for the hazard calculation. Step 1 covers the crustal fault ruptures only.

## Crustal fault hazard

`nshm_2022.read_crustal_faults(db_ffp, site)` reads the crustal fault ruptures, the rates of the 36 source logic tree branches (a missing rate is 0) and the branch weights. It computes the GMM inputs for the site with `source_modelling`. It removes ruptures beyond the NSHM maximum distance for active shallow crust: 0 km at Mw 4, 100 km at Mw 5, 200 km at Mw 6 and 300 km at Mw 9.5, with linear interpolation.

`nshm_2022.get_mean_hazard(...)` predicts each of the 21 GMCM branches of active shallow crust separately with `gm_models.run_nshm2022`. The mean hazard is the sum over the source branches and the GMCM branches of w_source × w_GMCM × hazard.

Run the script from this folder:

```
uv run python scripts/empirical_gmm_hazard.py nshmdb.db out.csv --lat -41.29 --lon 174.78 --vs30 400 --z1pt0 0.1 --z2pt5 0.5
```

The CSV has one row per period and one column per IML (g). The values are annual exceedance rates.

## Open issues

- DS sources will use point-source distances for now. OpenQuake uses finite ruptures (magnitude scaling relation, nodal planes, clipped to the seismogenic depth). Hazard near DS sources will differ from OpenQuake. Revisit later.
- `gm_models` uses a `sigma_mu` epsilon of 1.2815 for ASK_14, CY_14, CB_14, BSSA_14 and Br_13. A_22 and S_22 use 1.28155 (times 0.893). The NSHM v1.0.4 GMCM uses 1.28155. The difference is small.
- The GMM inputs of a rupture with more than one fault use the minimum Rrup and Rjb over the faults, and the multi-fault GC2 Rx and Ry0 (`source_modelling` warns that Ry0 is not well defined). The rupture dip, ztor, zbot and width are area weighted means over the fault sections, as in OpenQuake. The hypocentre depth is (minimum ztor + maximum zbot) / 2, which differs from OpenQuake (the middle of the section nearest the bounding box centre).
- Ruptures of the interface and slab components are not yet supported. Hikurangi fault sections have no dip direction in the NSHM files, and NSHMDB uses the direction 90 degrees clockwise from the trace.
- `source_modelling` warns "Fault planes are connected, but not in a line" for some crustal ruptures. `read_crustal_faults` hides this warning. The distances for these ruptures need a check.
- The period list has SA(0.01) and no PGA. The hazard of PGA is not computed.
