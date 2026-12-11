"""Calculate a hazard curve for a small synthetic model with hazard_core.

The model is the synthetic model of the core tests (see
``tests/synthetic_model.py``), but this script uses only the public API:

- One site.
- Two rupture sets in one tectonic region type (TRT):
  - ``fault``: one Mw 7.0 rupture on a vertical plane, 10 km from the site.
  - ``point``: one point source, 50 km from the site, with a truncated
    Gutenberg-Richter MFD from Mw 5.0 to 7.0 (b = 1.0).
- Two source branches for each rupture set (different total rates).
- Two GMM branches (a toy GMM with two values of ``c0``).

The steps are:

1. Define the site.
2. Build the rupture sets (geometry and rates).
3. Define the GMM branches.
4. Calculate the set curves of each rupture set with the core.
5. Combine the set curves over the logic tree and get the mean and the
   fractiles. The core has no logic-tree object: the model defines the
   combinations and the weights.

Run it from the ``hazard_core`` folder::

    uv run python examples/synthetic_hazard.py
"""

import dataclasses
import itertools

import numpy as np
import pyproj
from source_modelling.sources import Plane

from hazard_core import projection
from hazard_core.distances import Distances
from hazard_core.gmm import GMMResult
from hazard_core.kernel import rupture_set_curves
from hazard_core.ruptures import (
    CScalingMSR,
    FaultRuptures,
    PointRuptures,
    RuptureParameters,
    RuptureSet,
)
from hazard_core.site import Site

NZTM_TO_WGS84 = pyproj.Transformer.from_crs(2193, 4326)
INVESTIGATION_TIME = 50.0  # years
IMLS = np.geomspace(1e-4, 3.0, 40)  # PGA in g
TRUNCATION_LEVEL = 3.0  # GMM truncation, in standard deviations

# 1. The site. All core geometry is in NZTM, so we place the sources with
#    NZTM offsets from the site.
site_nztm = np.array([5_430_000.0, 1_760_000.0])  # (northing, easting) in m
site = Site(*NZTM_TO_WGS84.transform(*site_nztm), vs30=400.0, z1pt0=100.0, z2pt5=1.0)

# 2a. The fault rupture set. One vertical plane, 10 km east of the site, 40 km
#     long (north-south) and from 0 to 15 km depth. So rrup = 10 km.
#     The corners are NZTM (northing, easting, depth) in metres.
east = site_nztm[1] + 10e3
fault_plane = Plane(
    np.array(
        [
            [site_nztm[0] - 20e3, east, 0.0],
            [site_nztm[0] + 20e3, east, 0.0],
            [site_nztm[0] + 20e3, east, 15e3],
            [site_nztm[0] - 20e3, east, 15e3],
        ]
    )
)
fault_set = RuptureSet(
    trt="synthetic",
    # One rupture that uses section 0 (the plane).
    ruptures=(
        FaultRuptures.from_sections(
            [fault_plane], ruptures=[[0]], mag=np.array([7.0]), rake=np.array([0.0])
        ),
    ),
    # Rates have the shape (source branch, rupture).
    rates=np.array([[1e-3], [2e-3]]),
)
fault_branch_weights = np.array([0.6, 0.4])

# 2b. The point rupture set. The MFD is a doubly truncated Gutenberg-Richter
#     distribution in magnitude bins. Each bin gives one finite planar
#     rupture at the bin midpoint (the OpenQuake PointSource rule).
mmin, mmax, beta = 5.0, 7.0, np.log(10.0)
edges = np.linspace(mmin, mmax, 201)
mags = (edges[:-1] + edges[1:]) / 2.0
bin_probability = np.diff(
    (1.0 - np.exp(-beta * (edges - mmin))) / (1.0 - np.exp(-beta * (mmax - mmin)))
)
epicentre_lat, epicentre_lon = NZTM_TO_WGS84.transform(
    site_nztm[0], site_nztm[1] + 50e3
)
point_set = RuptureSet(
    trt="synthetic",
    ruptures=(
        PointRuptures.from_hypocentres(
            lat=epicentre_lat,
            lon=epicentre_lon,
            hypo_depth=10.0,
            mag=mags,
            # The geographic strike that points to NZTM north at the epicentre.
            strike=projection.nztm_factors(epicentre_lat, epicentre_lon)[0],
            dip=90.0,
            rake=0.0,
            area=CScalingMSR(4.0).median_area(mags, 0.0),
            aspect_ratio=1.3,
            upper_seismogenic_depth=0.0,
            lower_seismogenic_depth=20.0,
        ),
    ),
    # Total rate of each source branch times the probability of each bin.
    rates=np.array([[1e-2], [2e-2]]) * bin_probability,
)
point_branch_weights = np.array([0.5, 0.5])


# 3. The GMM branches. Any object with an ``evaluate`` method that matches
#    ``hazard_core.gmm.GroundMotionModel`` is a GMM. For real models, use
#    ``hazard_core.gmm.GmModelsGMM``. Here we use a toy GMM:
#    ln Y = c0 + (M - 6) - 1.2 ln(sqrt(rrup^2 + 6^2)), sigma = 0.6.
@dataclasses.dataclass(frozen=True)
class ToyGMM:
    """A toy GMM with one free coefficient, for the example."""

    c0: float

    def evaluate(
        self, ruptures: RuptureParameters, distances: Distances, site: Site, imt: str
    ) -> GMMResult:
        """Return the toy GMM mean and standard deviations.

        Parameters
        ----------
        ruptures : RuptureParameters
            The rupture parameters.
        distances : Distances
            The source-to-site distances.
        site : Site
            The site. The toy GMM does not use it.
        imt : str
            The intensity measure type. The toy GMM does not use it.

        Returns
        -------
        GMMResult
            The mean and standard deviations of ln Y.
        """
        ln_mean = (
            self.c0 + (ruptures.mag - 6.0) - 1.2 * np.log(np.hypot(distances.rrup, 6.0))
        )
        sigma = np.full_like(ln_mean, 0.6)
        return GMMResult(
            ln_mean=ln_mean, std_total=sigma, std_inter=sigma, std_intra=sigma
        )


gmms = [ToyGMM(0.44), ToyGMM(0.84)]
gmm_branch_weights = np.array([0.5, 0.5])

# 4. The set curves. Each has the shape (source branch, GMM branch, IML) and
#    holds annual exceedance rates.
fault_curves = rupture_set_curves(fault_set, site, gmms, "PGA", IMLS, TRUNCATION_LEVEL)
point_curves = rupture_set_curves(point_set, site, gmms, "PGA", IMLS, TRUNCATION_LEVEL)

# 5. The logic tree. Both rupture sets are in one TRT, so one combination uses
#    the same GMM branch for both sets: 2 x 2 x 2 = 8 combinations. The rates
#    of the rupture sets add. (Phase 4 adds core helpers for this step.)
combinations = list(
    itertools.product(
        range(len(fault_branch_weights)),
        range(len(point_branch_weights)),
        range(len(gmms)),
    )
)
rates = np.stack([fault_curves[f, g] + point_curves[p, g] for f, p, g in combinations])
weights = np.array(
    [
        fault_branch_weights[f] * point_branch_weights[p] * gmm_branch_weights[g]
        for f, p, g in combinations
    ]
)
mean_rate = weights @ rates

# Weighted fractiles of the rates at each IML: sort the combinations by rate,
# then take the first combination where the cumulative weight reaches q.
# (A simple step rule. Phase 4 adds the toshi-hazard-post rule.)
order = np.argsort(rates, axis=0)
sorted_rates = np.take_along_axis(rates, order, axis=0)
cumulative_weight = np.cumsum(weights[order], axis=0)
fractiles = {
    q: np.take_along_axis(
        sorted_rates, np.argmax(cumulative_weight >= q, axis=0)[None], axis=0
    )[0]
    for q in (0.1, 0.5, 0.9)
}

print(f"Site: lat {site.lat:.4f}, lon {site.lon:.4f}")
print(f"{'PGA (g)':>10} {'mean rate':>12} {'p10':>12} {'p50':>12} {'p90':>12}")
for i in range(0, len(IMLS), 3):
    print(
        f"{IMLS[i]:10.4f} {mean_rate[i]:12.3e} {fractiles[0.1][i]:12.3e}"
        f" {fractiles[0.5][i]:12.3e} {fractiles[0.9][i]:12.3e}"
    )

# The PGA with a 10% probability of exceedance in 50 years, by log-log
# interpolation of the mean curve. The Poisson rate of this PoE is
# -ln(1 - 0.1) / 50. np.interp needs increasing x values, and log needs
# rates above zero.
positive = mean_rate > 0.0
pga = np.exp(
    np.interp(
        np.log(-np.log(1.0 - 0.1) / INVESTIGATION_TIME),
        np.log(mean_rate[positive][::-1]),
        np.log(IMLS[positive][::-1]),
    )
)
print(f"\nPGA at 10% in {INVESTIGATION_TIME:.0f} years: {pga:.3f} g")
