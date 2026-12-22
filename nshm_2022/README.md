# nshm-2022

Support for the NZ National Seismic Hazard Model 2022 (NSHM 2022) in probabilistic seismic hazard analysis (PSHA). The package reads the model from NSHMDB (the `nshmdb` package) and uses `hazard_core` for the hazard calculation. It computes the mean hazard of each of three tectonic types: active shallow crust, subduction interface and subduction slab. It does not combine the tectonic types.

## Source branches

Each tectonic type has its own source logic tree branches. The hazard of a source branch is the hazard of its fault sources plus the hazard of its DS (distributed seismicity) sources.

| Tectonic type | Source branches | Fault ruptures | DS rate sets |
|---|---|---|---|
| Active shallow crust | 36 crustal | crustal | 9, each shared by 4 branches |
| Subduction interface | 9 Hikurangi, with the Hikurangi weights | Hikurangi and coupled Puysegur | 9 Hikurangi and 3 Puysegur |
| Subduction slab | 1 slab | none | 1 |

A Hikurangi branch uses the Puysegur branch with the same `rate_scaling` rank. The Puysegur weights are not used.

## Functions

- `nshm_2022.read_faults(db_ffp, site, tect_type)` reads the fault ruptures, the rates of each source branch (a missing rate is 0) and the branch weights. It computes the GMM inputs for the site with `source_modelling`. The slab rupture set is empty.
- `nshm_2022.read_ds(db_ffp, site, tect_type)` reads the DS ruptures for the same source branches, in the same order. It merges the ruptures that have the same GMM inputs and adds their rates.
- `nshm_2022.get_mean_hazard(rupture_set, source_weights, tect_type, ...)` predicts each GMCM branch of the tectonic type separately with `gm_models.run_nshm2022`. The mean hazard is the sum over the source branches and the GMCM branches of w_source × w_GMCM × hazard. The ln IM distribution is truncated at 4 standard deviations, as in NSHM v1.0.4. Change this with the `truncation_level` argument. The `imls` argument sets the IMLs, with the shape (IML,) or (period, IML). The default is `nshm_2022.IMLS`.

To get the hazard of a tectonic type, join the fault and DS rupture sets: stack the rates along the rupture axis and concatenate the rupture DataFrames. See `scripts/empirical_gmm_hazard.py`.

## Maximum distance

Both readers remove the ruptures with Rrup beyond the maximum distance. The default is the NSHM v1.0.4 maximum distance. Give another one with the `max_distance_mw_km` argument, as (Mw, km) rows. The source is `maximum_distance` in `oq_config_nshm_v1.0.4.json` of the `nzshm-model` repository. Distances are interpolated linearly in Mw and are constant outside the Mw range.

| Tectonic type | (Mw, km) |
|---|---|
| Active shallow crust | (4, 0), (5, 100), (6, 200), (9.5, 300) |
| Subduction interface and slab | (5, 0), (6, 200), (10, 500) |

## DS point sources

A DS rupture is a point source at the hypocentre: repi is the great circle distance, rjb = ry0 = repi, rrup = sqrt(repi² + depth²) and rx = -repi (footwall side, so no hanging wall term). ztor and the hypocentre depth are the DS hypocentre depth. For crustal DS, zbot is the lower seismogenic depth, width is (zbot - depth) / sin(dip), and rake and dip come from the nodal plane. The Hikurangi and Puysegur DS sources use the interface GMCM, as in the NSHM source files.

## Script

Run the script from this folder:

```
uv run python scripts/empirical_gmm_hazard.py nshmdb.db out.nc --lat -41.29 --lon 174.78 --vs30 400 --z1pt0 0.1 --z2pt5 0.5
```

By default, each period has 100 log-spaced IMLs from 1e-4 g to 5 g. Change the count with `--n-imls`, for example `--n-imls 1000`.

The script writes one netCDF file. The variable `hazard` has the dims (`tect_type`, `period`, `iml`), where `tect_type` is `active_shallow`, `subduction_interface`, `subduction_slab` or `total` (the sum of the three). The variables `n_fault_ruptures` and `n_ds_ruptures` have the rupture counts, and the attributes have the run settings. The values of `hazard` are annual exceedance rates, and the IMLs are in g.
