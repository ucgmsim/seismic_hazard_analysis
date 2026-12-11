"""Point-source ruptures as finite planar ruptures.

Each point-source rupture (one magnitude, one nodal plane and one hypocentre
depth) is a finite rectangular plane. The geometry follows the rules of the
OpenQuake ``PointSource`` (``openquake.hazardlib.geo.surface.planar``, with
the hypocentre at the rupture centre):

1. The area comes from the magnitude scaling relation (MSR):
   ``A = msr.median_area(mag, rake)``.
2. The width is ``W = sqrt(A / aspect_ratio)`` and the length is
   ``L = A / W``.
3. If ``W`` is more than the down-dip thickness of the seismogenic layer,
   ``(lower - upper) / sin(dip)``, the width is set to that value. The
   area does not change.
4. The plane is centred on the hypocentre. If the top is above the upper
   seismogenic depth, the plane moves down along its dip until the top is
   at the upper depth. Otherwise, if the bottom is below the lower
   seismogenic depth, the plane moves up until the bottom is at the lower
   depth. The hypocentre depth of the rupture does not change.

The core builds the planes with array operations in NZTM coordinates. At
each epicentre, it converts the strike from a geographic bearing to an NZTM
bearing, and it multiplies the horizontal lengths by the NZTM scale factor.
The corners then agree with corners from geodesic moves (as in OpenQuake),
to about 1e-4 of the rupture length. The depths do not change.
"""

import dataclasses
from typing import Self

import numpy as np
import numpy.typing as npt

from hazard_core import projection
from hazard_core.ruptures.parameters import RuptureParameters


@dataclasses.dataclass(frozen=True)
class CScalingMSR:
    """The relation ``log10(A) = mag - c`` (OpenQuake ``CScalingMSR``).

    Attributes
    ----------
    c : float
        The scaling constant.
    """

    c: float

    def median_area(self, mag: npt.ArrayLike, rake: npt.ArrayLike) -> np.ndarray:
        """Return the median rupture area.

        Parameters
        ----------
        mag : npt.ArrayLike
            Moment magnitude.
        rake : npt.ArrayLike
            Rake in degrees. The relation does not use it.

        Returns
        -------
        np.ndarray
            The median rupture area in km2.
        """
        return np.broadcast_to(
            10.0 ** (np.asarray(mag) - self.c),
            np.broadcast_shapes(np.shape(mag), np.shape(rake)),
        )


@dataclasses.dataclass(frozen=True)
class PointMSR:
    """A constant area of 1e-4 km2 (OpenQuake ``PointMSR``)."""

    def median_area(self, mag: npt.ArrayLike, rake: npt.ArrayLike) -> np.ndarray:
        """Return the median rupture area.

        Parameters
        ----------
        mag : npt.ArrayLike
            Moment magnitude. The relation does not use it.
        rake : npt.ArrayLike
            Rake in degrees. The relation does not use it.

        Returns
        -------
        np.ndarray
            The area 1e-4 km2 for each rupture.
        """
        return np.full(np.broadcast_shapes(np.shape(mag), np.shape(rake)), 1e-4)


@dataclasses.dataclass(frozen=True)
class PointRuptures:
    """Point-source ruptures, each a finite plane.

    Attributes
    ----------
    plane_bounds : np.ndarray
        The corners of each plane, shape ``(n_rupture, 4, 3)``, NZTM
        ``(northing, easting, depth)`` in metres. The order is that of
        ``source_modelling.sources.Plane.bounds``: top left, top right,
        bottom right, bottom left (along strike, with the dip to the right).
    parameters : RuptureParameters
        The GMM rupture parameters.
    """

    plane_bounds: np.ndarray
    parameters: RuptureParameters

    def __post_init__(self) -> None:
        """Check the shapes.

        Raises
        ------
        ValueError
            If the shape of ``plane_bounds`` does not agree with the number
            of ruptures.
        """
        if self.plane_bounds.shape != (len(self.parameters), 4, 3):
            raise ValueError("plane_bounds must have the shape (n_rupture, 4, 3).")

    def __len__(self) -> int:
        """Return the number of ruptures.

        Returns
        -------
        int
            The number of ruptures.
        """
        return len(self.parameters)

    @classmethod
    def from_hypocentres(
        cls,
        lat: npt.ArrayLike,
        lon: npt.ArrayLike,
        hypo_depth: npt.ArrayLike,
        mag: npt.ArrayLike,
        strike: npt.ArrayLike,
        dip: npt.ArrayLike,
        rake: npt.ArrayLike,
        area: npt.ArrayLike,
        aspect_ratio: npt.ArrayLike,
        upper_seismogenic_depth: npt.ArrayLike,
        lower_seismogenic_depth: npt.ArrayLike,
    ) -> Self:
        """Build one planar rupture for each hypocentre.

        Give one value per rupture for each argument, or values that
        broadcast to that shape. To expand a point source, repeat its values
        for each magnitude, nodal plane and hypocentre depth.

        Parameters
        ----------
        lat : npt.ArrayLike
            Epicentre latitude in degrees (WGS84).
        lon : npt.ArrayLike
            Epicentre longitude in degrees (WGS84).
        hypo_depth : npt.ArrayLike
            Hypocentre depth in km.
        mag : npt.ArrayLike
            Moment magnitude.
        strike : npt.ArrayLike
            Strike in degrees clockwise from true north.
        dip : npt.ArrayLike
            Dip in degrees.
        rake : npt.ArrayLike
            Rake in degrees.
        area : npt.ArrayLike
            Rupture area in km2, for example from
            ``CScalingMSR.median_area``.
        aspect_ratio : npt.ArrayLike
            Rupture length divided by rupture width.
        upper_seismogenic_depth : npt.ArrayLike
            Upper seismogenic depth in km.
        lower_seismogenic_depth : npt.ArrayLike
            Lower seismogenic depth in km.

        Returns
        -------
        Self
            The point-source ruptures.

        Raises
        ------
        ValueError
            If a hypocentre is outside its seismogenic layer.
        """
        # The projection uses lat and lon before they broadcast to all
        # ruptures, so it runs once for each epicentre.
        lat, lon = np.broadcast_arrays(
            np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
        )
        (
            convergence,
            scale,
            hypo_depth,
            mag,
            strike,
            dip,
            rake,
            area,
            aspect_ratio,
            usd,
            lsd,
        ) = np.broadcast_arrays(
            *projection.nztm_factors(lat, lon),
            *(
                np.asarray(value, dtype=np.float64)
                for value in (
                    hypo_depth,
                    mag,
                    strike,
                    dip,
                    rake,
                    area,
                    aspect_ratio,
                    upper_seismogenic_depth,
                    lower_seismogenic_depth,
                )
            ),
        )
        if np.any(hypo_depth < usd) or np.any(hypo_depth > lsd):
            raise ValueError("A hypocentre is outside its seismogenic layer.")
        sin_dip, cos_dip = np.sin(np.radians(dip)), np.cos(np.radians(dip))

        width = np.minimum(np.sqrt(area / aspect_ratio), (lsd - usd) / sin_dip)
        length = area / width

        half_height = width * sin_dip / 2.0
        top, bottom = hypo_depth - half_height, hypo_depth + half_height
        vertical_shift = np.clip(0.0, usd - top, lsd - bottom)
        ztor, zbot = top + vertical_shift, bottom + vertical_shift

        # Unit vectors along strike and down dip, in NZTM (northing, easting).
        bearing = np.radians(strike - convergence)
        along_strike = np.stack([np.cos(bearing), np.sin(bearing)], axis=-1)
        down_dip = np.stack([-np.sin(bearing), np.cos(bearing)], axis=-1)
        # Horizontal moves in km to NZTM metres, with the scale factor at the
        # epicentre. The plane moves along its dip, so the horizontal move is
        # the vertical move times cos(dip) / sin(dip).
        scale = scale * projection.M_PER_KM
        centre = (
            projection.to_nztm(lat, lon)
            + (vertical_shift * cos_dip / sin_dip * scale)[..., None] * down_dip
        )
        half_length = (length * scale / 2.0)[..., None] * along_strike
        half_projected_width = (width * cos_dip * scale / 2.0)[..., None] * down_dip
        corners = np.stack(
            [
                centre - half_length - half_projected_width,
                centre + half_length - half_projected_width,
                centre + half_length + half_projected_width,
                centre - half_length + half_projected_width,
            ],
            axis=-2,
        )
        depths = np.stack([ztor, ztor, zbot, zbot], axis=-1) * projection.M_PER_KM
        return cls(
            plane_bounds=np.concatenate([corners, depths[..., None]], axis=-1).reshape(
                -1, 4, 3
            ),
            parameters=RuptureParameters(
                mag=mag.ravel(),
                rake=rake.ravel(),
                dip=dip.ravel(),
                ztor=ztor.ravel(),
                zbot=zbot.ravel(),
                width=width.ravel(),
                hypo_depth=hypo_depth.ravel(),
            ),
        )
