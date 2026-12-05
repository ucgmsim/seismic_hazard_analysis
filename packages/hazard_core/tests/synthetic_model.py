"""A small synthetic hazard model, with a reference hazard calculation.

The model is the second consumer of the core API (plan section 4.1, rule 5).
The model has two rupture sets in one tectonic region type (TRT):

- ``fault``: one characteristic rupture (Mw 7.0) at rrup = 10 km.
- ``point``: one point source with a doubly truncated Gutenberg-Richter MFD
  (Mw 5.0 to 7.0, b = 1.0) at a hypocentral distance of about 51 km.

Each rupture set has two source branches. The TRT has two GMM branches. Both
rupture sets are in one TRT, so a combination uses the same GMM branch for
both rupture sets. This gives 2 x 2 x 2 = 8 combinations.

The toy GMM is ``ln Y = c0 + c1 (M - 6) - c2 ln(sqrt(R^2 + h^2))``, with a
constant sigma and a truncated normal distribution. The GMM branches change
``c0`` only.

The reference calculation integrates the hazard integral numerically with
``scipy.integrate.quad``. It does not use the core. The core results must
agree with it (phase 3 gate).
"""

import itertools

import numpy as np
from scipy import integrate, special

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
POINT_RHYPO = float(np.hypot(50.0, 10.0))
POINT_RATES = np.array([1e-2, 2e-2])
POINT_WEIGHTS = np.array([0.5, 0.5])

IMLS = np.geomspace(1e-4, 3.0, 40)


def exceedance_probability(
    ln_iml: np.ndarray, magnitude: float, distance: float, gmm_branch: int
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
    distance : float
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
                        * exceedance_probability(np.array(ln_iml), m, POINT_RHYPO, g)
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
    combinations = list(
        itertools.product(
            range(len(FAULT_RATES)),
            range(len(POINT_RATES)),
            range(len(GMM_BRANCH_C0)),
        )
    )
    return (
        np.stack(
            [
                set_curves["fault"][f, g] + set_curves["point"][p, g]
                for f, p, g in combinations
            ]
        ),
        np.array(
            [
                FAULT_WEIGHTS[f] * POINT_WEIGHTS[p] * GMM_BRANCH_WEIGHTS[g]
                for f, p, g in combinations
            ]
        ),
    )
