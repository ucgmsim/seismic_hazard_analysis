# nshm2022

The New Zealand National Seismic Hazard Model 2022 (v1.0.4), built on
`hazard-core`.

This package builds one rupture set per source model component (crustal,
Hikurangi, Puysegur and slab) from the NSHM 2022 database. It defines the GMM
branches of each tectonic region type, enumerates the logic-tree combinations
with the NSHM coupling rules, and calculates the mean and fractile hazard
curves with the `hazard-core` statistics helpers.
