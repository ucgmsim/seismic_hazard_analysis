"""A small synthetic hazard model, with a reference hazard calculation.

The model is the second consumer of the core API. See the plan design rule
"A second consumer from the start".
The model has two rupture sets in one tectonic region type (TRT):

- ``fault``: one characteristic rupture (Mw 7.0) at rrup = 10 km.
- ``point``: one point source with a doubly truncated Gutenberg-Richter MFD
  (Mw 5.0 to 7.0, b = 1.0). Each magnitude is a finite planar rupture.

Each rupture set has two source branches. The TRT has two GMM branches. Both
rupture sets are in one TRT, so a combination uses the same GMM branch for
both rupture sets. This gives 2 x 2 x 2 = 8 combinations.

The point-source rupture geometry follows the plan design rule "No shortcuts".
The core must use the same rule. The rule has these steps:

1. The epicentre is 50 km from the site. The hypocentre depth is 10 km. The
   seismogenic depths are 0 km (upper) and 20 km (lower).
2. The plane is vertical (dip 90) and strike-slip. The site is on the line
   through the epicentre, perpendicular to the strike. So the length has no
   effect on rrup.
3. The area is ``A = 10 ** (M - 4.0)`` km2 (NSHM ``CScalingMSR``, C = 4.0).
   The aspect ratio (length / width) is 1.3.
4. The width is ``W = sqrt(A / aspect_ratio)``. If W is more than the
   seismogenic thickness, clip W to the thickness and set ``L = A / W``. The
   area stays the same. This is the rule of OpenQuake ``PointSource``.
5. The plane is centred on the hypocentre, so ``ztor = hypo_depth - W / 2``.
   If ``ztor`` is less than the upper seismogenic depth, set it to that
   depth. If ``ztor + W`` is more than the lower seismogenic depth, set
   ``ztor`` to ``lower_depth - W``.
6. ``rrup = sqrt(50 ** 2 + ztor ** 2)``.

The toy GMM is ``ln Y = c0 + c1 (M - 6) - c2 ln(sqrt(R^2 + h^2))``, with a
constant sigma and a truncated normal distribution. The GMM branches change
``c0`` only.

The reference calculation integrates the hazard integral numerically with
``scipy.integrate.quad``. It does not use the core. The core results must
agree with it (phase 3 gate). Only the test helpers at the end of the module
use the core.
"""

import numpy as np
import pyproj
from scipy import integrate, special

from hazard_core import projection
from hazard_core.ruptures import CScalingMSR, PointRuptures

TRUNCATION_LEVEL = 3.0
GMM_SIGMA = 0.6
GMM_C1 = 1.0
GMM_C2 = 1.2
GMM_H = 6.0
GMM_BRANCH_C0 = np.array([0.44, 0.84])
GMM_BRANCH_WEIGHTS = np.array([0.5, 0.5])

FAULT_MAGNITUDE = 7.0
FAULT_RRUP = 10.0
FAULT_RATES = np.array([1e-3, 2e-3])
FAULT_WEIGHTS = np.array([0.6, 0.4])

POINT_MMIN = 5.0
POINT_MMAX = 7.0
POINT_BETA = 1.0 * np.log(10.0)
POINT_EPICENTRAL_DISTANCE = 50.0
POINT_HYPO_DEPTH = 10.0
POINT_USD = 0.0
POINT_LSD = 20.0
POINT_ASPECT_RATIO = 1.3
POINT_MSR_C = 4.0
POINT_RATES = np.array([1e-2, 2e-2])
POINT_WEIGHTS = np.array([0.5, 0.5])

IMLS = np.geomspace(1e-4, 3.0, 40)


def point_rrup(magnitude: np.ndarray | float) -> np.ndarray:
    """Return the rrup of the point-source rupture of each magnitude.

    The geometry rule is in the module docstring.

    Parameters
    ----------
    magnitude : np.ndarray or float
        Moment magnitude.

    Returns
    -------
    np.ndarray
        Rupture distance in km, with the shape of ``magnitude``.
    """
    width = np.minimum(
        np.sqrt(10.0 ** (np.asarray(magnitude) - POINT_MSR_C) / POINT_ASPECT_RATIO),
        POINT_LSD - POINT_USD,
    )
    ztor = np.clip(POINT_HYPO_DEPTH - width / 2.0, POINT_USD, POINT_LSD - width)
    return np.hypot(POINT_EPICENTRAL_DISTANCE, ztor)


def exceedance_probability(
    ln_iml: np.ndarray, magnitude: float, distance: np.ndarray | float, gmm_branch: int
) -> np.ndarray:
    """Return the probability that the toy GMM exceeds each IML.

    The distribution is a normal distribution in ln Y, truncated at
    ``TRUNCATION_LEVEL`` standard deviations on both sides.

    Parameters
    ----------
    ln_iml : np.ndarray
        Natural log of the intensity measure levels.
    magnitude : float
        Moment magnitude.
    distance : np.ndarray or float
        Rupture distance in km.
    gmm_branch : int
        Index of the GMM branch.

    Returns
    -------
    np.ndarray
        The exceedance probability at each IML.
    """
    ln_mean = (
        GMM_BRANCH_C0[gmm_branch]
        + GMM_C1 * (magnitude - 6.0)
        - GMM_C2 * np.log(np.hypot(distance, GMM_H))
    )
    epsilon = (ln_iml - ln_mean) / GMM_SIGMA
    phi_t = special.ndtr(TRUNCATION_LEVEL)
    return np.clip((phi_t - special.ndtr(epsilon)) / (2.0 * phi_t - 1.0), 0.0, 1.0)


def reference_set_curves() -> dict[str, np.ndarray]:
    """Calculate the set curves of both rupture sets by direct integration.

    Returns
    -------
    dict[str, np.ndarray]
        The set curves of each rupture set, keyed by rupture set name. Each
        array has the shape (source branch, GMM branch, IML) and holds annual
        exceedance rates.
    """
    ln_imls = np.log(IMLS)
    n_gmm = len(GMM_BRANCH_C0)
    fault_unit = np.stack(
        [
            exceedance_probability(ln_imls, FAULT_MAGNITUDE, FAULT_RRUP, g)
            for g in range(n_gmm)
        ]
    )
    # Unit-rate hazard of the point source: the integral over magnitude of the
    # truncated Gutenberg-Richter density times the exceedance probability.
    point_unit = np.array(
        [
            [
                integrate.quad(
                    lambda m, ln_iml=ln_iml, g=g: (
                        POINT_BETA
                        * np.exp(-POINT_BETA * (m - POINT_MMIN))
                        / (1.0 - np.exp(-POINT_BETA * (POINT_MMAX - POINT_MMIN)))
                        * exceedance_probability(np.array(ln_iml), m, point_rrup(m), g)
                    ),
                    POINT_MMIN,
                    POINT_MMAX,
                    epsabs=1e-14,
                    epsrel=1e-10,
                )[0]
                for ln_iml in ln_imls
            ]
            for g in range(n_gmm)
        ]
    )
    return {
        "fault": FAULT_RATES[:, None, None] * fault_unit[None],
        "point": POINT_RATES[:, None, None] * point_unit[None],
    }


def reference_combinations(
    set_curves: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate the 8 logic-tree combinations of the synthetic model.

    Both rupture sets use the same GMM branch in a combination, because they
    are in one TRT.

    Parameters
    ----------
    set_curves : dict[str, np.ndarray]
        The set curves from :func:`reference_set_curves`.

    Returns
    -------
    rates : np.ndarray
        The annual exceedance rates of each combination, with the shape
        (combination, IML).
    weights : np.ndarray
        The weight of each combination. The weights sum to 1.
    """
    return (
        (set_curves["fault"][:, None] + set_curves["point"][None]).reshape(
            -1, len(IMLS)
        ),
        (
            FAULT_WEIGHTS[:, None, None]
            * POINT_WEIGHTS[None, :, None]
            * GMM_BRANCH_WEIGHTS
        ).ravel(),
    )


_TO_WGS84 = pyproj.Transformer.from_crs(2193, 4326)


def nztm_to_lat_lon(northing_easting: np.ndarray) -> np.ndarray:
    """Convert NZTM coordinates to WGS84 latitude and longitude.

    Parameters
    ----------
    northing_easting : np.ndarray
        The NZTM ``(northing, easting)`` in metres, with a last axis of
        length 2.

    Returns
    -------
    np.ndarray
        The ``(lat, lon)`` in degrees, with the shape of ``northing_easting``.
    """
    lat, lon = _TO_WGS84.transform(northing_easting[..., 0], northing_easting[..., 1])
    return np.stack([lat, lon], axis=-1)


def synthetic_point_ruptures(
    epicentre_nztm: np.ndarray,
    mag: np.ndarray,
    dip: float = 90.0,
    hypo_depth: float = POINT_HYPO_DEPTH,
) -> PointRuptures:
    """Build the core point-source ruptures of the synthetic point source.

    The ruptures use the MSR, aspect ratio and seismogenic depths of the
    synthetic model. The strike is NZTM north at the epicentre.

    Parameters
    ----------
    epicentre_nztm : np.ndarray
        The NZTM ``(northing, easting)`` of the epicentre in metres.
    mag : np.ndarray
        Moment magnitude of each rupture.
    dip : float
        Dip in degrees.
    hypo_depth : float
        Hypocentre depth in km.

    Returns
    -------
    PointRuptures
        One rupture for each magnitude.
    """
    lat, lon = nztm_to_lat_lon(epicentre_nztm)
    return PointRuptures.from_hypocentres(
        lat=lat,
        lon=lon,
        hypo_depth=hypo_depth,
        mag=mag,
        strike=projection.nztm_factors(lat, lon)[0],
        dip=dip,
        rake=0.0,
        area=CScalingMSR(POINT_MSR_C).median_area(mag, 0.0),
        aspect_ratio=POINT_ASPECT_RATIO,
        upper_seismogenic_depth=POINT_USD,
        lower_seismogenic_depth=POINT_LSD,
    )
