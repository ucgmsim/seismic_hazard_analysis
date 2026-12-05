"""Default IMTs, IMLs and the back-arc polygon of the NSHM 2022 hazard runs.

The NSHM v1.0.4 job config (``nzshm-model`` 0.16.0,
``HAZARD_CONFIG_JSON/oq_config_nshm_v1.0.4.json``) does not hold these values.
They come from the GNS run tooling and the stored production results:

- ``IMLS``: nzshm-runzi ``runzi/automation/run_oq_hazard.py`` (``era_levels``,
  commit 8035b20, 2023-02-23). The production realisations in
  toshi-hazard-store use the same 44 levels
  (``docs/migration/hazard_import_processing-may-2024.md``).
- ``IMTS``: toshi-hazard-store ``toshi_hazard_store/model/constraints.py``
  (``IntensityMeasureTypeEnum``). The production runs have 27 IMTs.
- ``BACKARC_POLYGON_WKT``: nzshm-common-py ``nzshm_common/geometry/geometry.py``
  (``BA_POLYGON_WKT``). nzshm-runzi sets ``backarc = 1`` for a site strictly
  inside the polygon (shapely ``Polygon.contains``), and 0 otherwise. The
  polygon covers the northwest North Island. The runs from 2023 onward use
  this polygon. The 2022 runs used pre-built site CSVs that we could not
  check, but their names ("backarc2") suggest the same polygon.

The runs did not set ``horiz_comp_to_geom_mean``, so the OQ default (False)
applied.
"""

# Intensity measure levels in g. The same 44 levels apply to every IMT.
IMLS = (
    0.0001, 0.0002, 0.0004, 0.0006, 0.0008,
    0.001, 0.002, 0.004, 0.006, 0.008,
    0.01, 0.02, 0.04, 0.06, 0.08,
    0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
    1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0,
    3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
)  # fmt: skip

# Intensity measure types: PGA and SA at 26 periods (s).
IMTS = ("PGA",) + tuple(
    f"SA({period})"
    for period in (
        0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
        1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.5, 10.0,
    )
)  # fmt: skip

# Back-arc polygon (lon, lat, WGS84). Sites strictly inside it are back-arc.
BACKARC_POLYGON_WKT = (
    "POLYGON ((177.2 -37.715, 176.2 -38.72, 175.375 -39.27, 174.25 -40, "
    "173.1 -39.183, 171.7 -34.76, 173.54 -33.22, 177.2 -37.715))"
)
