"""The site of a hazard calculation."""

import dataclasses
from collections.abc import Mapping

import numpy as np

from hazard_core import projection


@dataclasses.dataclass(frozen=True)
class Site:
    """A site, with its location and the site parameters of the GMMs.

    The standard site parameters are Vs30, Z1.0 and Z2.5. A model package
    puts other parameters (for example ``backarc``) in ``extras``. The GMM
    backend passes these on by name and does not interpret them.

    Attributes
    ----------
    lat : float
        Latitude in degrees (WGS84).
    lon : float
        Longitude in degrees (WGS84).
    vs30 : float
        Time-averaged shear-wave velocity of the top 30 m, in m/s.
    z1pt0 : float
        Depth to the 1.0 km/s shear-wave velocity horizon, in metres.
    z2pt5 : float
        Depth to the 2.5 km/s shear-wave velocity horizon, in km.
    extras : Mapping[str, float | bool]
        Model-specific site parameters, for example ``vs30measured`` and
        ``backarc``.
    """

    lat: float
    lon: float
    vs30: float
    z1pt0: float
    z2pt5: float
    extras: Mapping[str, float | bool] = dataclasses.field(default_factory=dict)

    @property
    def nztm(self) -> np.ndarray:
        """np.ndarray: The NZTM ``(northing, easting, depth)`` of the site in metres, with depth 0."""
        return np.append(projection.to_nztm(self.lat, self.lon), 0.0)
