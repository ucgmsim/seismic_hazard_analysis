"""Multi-section fault ruptures, stored as arrays.

A fault rupture is a list of sections. A section is a list of planes in
trace order, as a ``source_modelling`` ``Fault``. Many ruptures share a
section, so the geometry is stored once per plane. Two compressed sparse
row (CSR) indices connect the parts:

- ``section_planes`` gives the planes of each section.
- ``rupture_sections`` and ``section_index`` give the sections of each
  rupture.

All coordinates are NZTM ``(northing, easting, depth)`` in metres, as in
``source_modelling``.
"""

import dataclasses
import functools
from collections.abc import Sequence
from typing import Self

import numpy as np
from source_modelling import gc2_distances
from source_modelling.sources import Fault, Plane

from hazard_core.ruptures.parameters import RuptureParameters

_M_TO_KM = 1e-3


def _check_offsets(offsets: np.ndarray, size: int, name: str) -> None:
    """Check a CSR offset array.

    Parameters
    ----------
    offsets : np.ndarray
        The offsets to check.
    size : int
        The required last offset.
    name : str
        The name of the offsets, for the error message.

    Raises
    ------
    ValueError
        If the offsets do not start at 0, do not end at ``size``, or do not
        increase strictly.
    """
    if (
        offsets.ndim != 1
        or len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != size
        or np.any(np.diff(offsets) <= 0)
    ):
        raise ValueError(
            f"{name} must increase strictly from 0 to {size}, with no empty rows."
        )


@dataclasses.dataclass(frozen=True)
class GC2Traces:
    """The site-independent GC2 geometry of each rupture.

    The GC2 coordinates (Spudich and Chiou 2015) depend on the full rupture
    trace: the section order, the nominal strike and the reversal of
    discordant sections. These values do not depend on the site, so the core
    calculates them once per rupture set. Each segment is the top edge of
    one plane.

    Attributes
    ----------
    segment_plane : np.ndarray
        The plane of each rupture segment, in rupture order.
    segment_offsets : np.ndarray
        CSR offsets of the segments of each rupture, shape
        ``(n_rupture + 1,)``.
    reversed : np.ndarray
        True if the section of the segment is discordant, so that the
        segment runs against its stored direction.
    u_origin : np.ndarray
        The U coordinate of the start of each segment (after reversal), in
        metres (equation 12).
    u_min : np.ndarray
        The minimum U coordinate of the rupture trace, in metres.
    u_max : np.ndarray
        The maximum U coordinate of the rupture trace, in metres.
    """

    segment_plane: np.ndarray
    segment_offsets: np.ndarray
    reversed: np.ndarray
    u_origin: np.ndarray
    u_min: np.ndarray
    u_max: np.ndarray


@dataclasses.dataclass(frozen=True)
class FaultRuptures:
    """Multi-section fault ruptures.

    Attributes
    ----------
    plane_bounds : np.ndarray
        The corners of each plane, shape ``(n_plane, 4, 3)``, in the order of
        ``source_modelling.sources.Plane.bounds``: top left, top right,
        bottom right, bottom left (along strike, with the dip to the right).
    section_planes : np.ndarray
        CSR offsets of the planes of each section, shape
        ``(n_section + 1,)``. The planes of a section are consecutive and in
        trace order.
    section_index : np.ndarray
        The section of each rupture section, in rupture order.
    rupture_sections : np.ndarray
        CSR offsets into ``section_index`` of the sections of each rupture,
        shape ``(n_rupture + 1,)``.
    mag : np.ndarray
        Moment magnitude of each rupture.
    rake : np.ndarray
        Rake of each rupture in degrees.
    """

    plane_bounds: np.ndarray
    section_planes: np.ndarray
    section_index: np.ndarray
    rupture_sections: np.ndarray
    mag: np.ndarray
    rake: np.ndarray

    def __post_init__(self) -> None:
        """Check the shapes and the indices.

        Raises
        ------
        ValueError
            If an array has the wrong shape or an index is out of range.
        """
        if self.plane_bounds.ndim != 3 or self.plane_bounds.shape[1:] != (4, 3):
            raise ValueError("plane_bounds must have the shape (n_plane, 4, 3).")
        _check_offsets(self.section_planes, len(self.plane_bounds), "section_planes")
        _check_offsets(
            self.rupture_sections, len(self.section_index), "rupture_sections"
        )
        if np.any(self.section_index < 0) or np.any(
            self.section_index >= len(self.section_planes) - 1
        ):
            raise ValueError("section_index has a section that does not exist.")
        if self.mag.shape != (len(self),) or self.rake.shape != (len(self),):
            raise ValueError("mag and rake must have one value per rupture.")

    @classmethod
    def from_sections(
        cls,
        sections: Sequence[Fault | Plane],
        ruptures: Sequence[Sequence[int]],
        mag: np.ndarray,
        rake: np.ndarray,
    ) -> Self:
        """Build the ruptures from ``source_modelling`` sections.

        Parameters
        ----------
        sections : Sequence[Fault | Plane]
            The sections. A ``Fault`` gives its planes in trace order.
        ruptures : Sequence[Sequence[int]]
            The indices into ``sections`` of the sections of each rupture.
        mag : np.ndarray
            Moment magnitude of each rupture.
        rake : np.ndarray
            Rake of each rupture in degrees.

        Returns
        -------
        Self
            The fault ruptures.
        """
        planes = [
            section.planes if isinstance(section, Fault) else [section]
            for section in sections
        ]
        return cls(
            plane_bounds=np.stack(
                [plane.bounds for section in planes for plane in section]
            ).astype(np.float64),
            section_planes=np.cumulative_sum(
                [len(section) for section in planes], include_initial=True
            ),
            section_index=np.concatenate(
                [np.asarray(r, dtype=np.int64) for r in ruptures]
            ),
            rupture_sections=np.cumulative_sum(
                [len(r) for r in ruptures], include_initial=True
            ),
            mag=np.asarray(mag, dtype=np.float64),
            rake=np.asarray(rake, dtype=np.float64),
        )

    def __len__(self) -> int:
        """Return the number of ruptures.

        Returns
        -------
        int
            The number of ruptures.
        """
        return len(self.rupture_sections) - 1

    @property
    def trace_lengths(self) -> np.ndarray:
        """np.ndarray: The length of the top edge of each plane, in metres."""
        return np.linalg.norm(
            self.plane_bounds[:, 1, :2] - self.plane_bounds[:, 0, :2], axis=-1
        )

    @functools.cached_property
    def _segments(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Expand the sections of each rupture to their planes.

        Returns
        -------
        segment_plane : np.ndarray
            The plane of each rupture segment, in rupture order.
        segment_position : np.ndarray
            The position in ``section_index`` of the section of each segment.
        segment_offsets : np.ndarray
            CSR offsets of the segments of each rupture.
        """
        counts = np.diff(self.section_planes)[self.section_index]
        starts = np.cumulative_sum(counts, include_initial=True)
        segment_position = np.repeat(np.arange(len(self.section_index)), counts)
        segment_plane = (
            self.section_planes[self.section_index][segment_position]
            + np.arange(starts[-1])
            - starts[segment_position]
        )
        return segment_plane, segment_position, starts[self.rupture_sections]

    @functools.cached_property
    def parameters(self) -> RuptureParameters:
        """RuptureParameters: The GMM rupture parameters.

        The dip, width, ztor and zbot of a rupture are the area-weighted means
        over its planes, as in the OpenQuake ``MultiSurface``. The hypocentre
        depth is the mean of ztor and zbot.
        """
        bounds = self.plane_bounds
        segment_plane, _, segment_offsets = self._segments
        width = np.linalg.norm(bounds[:, 3] - bounds[:, 0], axis=-1)
        area = 0.5 * np.linalg.norm(
            np.cross(bounds[:, 2] - bounds[:, 0], bounds[:, 1] - bounds[:, 3]),
            axis=-1,
        )
        plane_values = np.stack(
            [
                np.degrees(
                    np.arcsin(np.abs(bounds[:, 3, 2] - bounds[:, 0, 2]) / width)
                ),
                width * _M_TO_KM,
                bounds[:, 0, 2] * _M_TO_KM,
                bounds[:, 3, 2] * _M_TO_KM,
            ]
        )
        weights = area[segment_plane]
        dip, rupture_width, ztor, zbot = np.add.reduceat(
            plane_values[:, segment_plane] * weights, segment_offsets[:-1], axis=1
        ) / np.add.reduceat(weights, segment_offsets[:-1])
        return RuptureParameters(
            mag=self.mag,
            rake=self.rake,
            dip=dip,
            ztor=ztor,
            zbot=zbot,
            width=rupture_width,
            hypo_depth=(ztor + zbot) / 2.0,
        )

    @functools.cached_property
    def gc2(self) -> GC2Traces:
        """GC2Traces: The site-independent GC2 geometry of each rupture.

        The nominal strike, the reversal of discordant sections and the U
        origins follow ``source_modelling.gc2_distances``
        (``strike_corrected_traces`` and ``multi_trace_u_origins``).

        Raises
        ------
        ValueError
            If the nominal strike of a rupture has zero length.
        """
        trace_lengths = self.trace_lengths
        section_starts = self.plane_bounds[self.section_planes[:-1], 0, :2]
        section_ends = self.plane_bounds[self.section_planes[1:] - 1, 1, :2]
        reversed_sections = np.zeros(len(self.section_index), dtype=np.bool_)
        section_shift = np.zeros(len(self.section_index))
        for start, end in zip(
            self.rupture_sections[:-1], self.rupture_sections[1:], strict=True
        ):
            sections = self.section_index[start:end]
            starts, ends = section_starts[sections], section_ends[sections]
            p_origin, p_end = gc2_distances.trial_strike_vector(
                np.concatenate((starts, ends))
            )
            directions = ends - starts
            corrected = gc2_distances.strike_corrected_directions(
                directions,
                (p_end - p_origin) / np.linalg.norm(p_end - p_origin),
            )
            b_hat = corrected.sum(axis=0)
            if np.isclose(np.linalg.norm(b_hat), 0.0):
                raise ValueError("A rupture has a nominal strike of zero length.")
            b_hat /= np.linalg.norm(b_hat)
            if np.dot(p_end - p_origin, b_hat) < 0:
                p_origin = p_end
            is_reversed = np.any(corrected != directions, axis=1)
            reversed_sections[start:end] = is_reversed
            section_shift[start:end] = (
                np.where(is_reversed[:, None], ends, starts) - p_origin
            ) @ b_hat

        # The distance along the section from its stored start to the start
        # of each plane.
        cumulative = np.cumulative_sum(trace_lengths, include_initial=True)
        section_of_plane = np.repeat(
            np.arange(len(self.section_planes) - 1), np.diff(self.section_planes)
        )
        before = (
            cumulative[:-1] - cumulative[self.section_planes[:-1]][section_of_plane]
        )
        section_lengths = np.add.reduceat(trace_lengths, self.section_planes[:-1])

        segment_plane, segment_position, segment_offsets = self._segments
        segment_reversed = reversed_sections[segment_position]
        u_origin = section_shift[segment_position] + np.where(
            segment_reversed,
            section_lengths[self.section_index[segment_position]]
            - before[segment_plane]
            - trace_lengths[segment_plane],
            before[segment_plane],
        )
        return GC2Traces(
            segment_plane=segment_plane,
            segment_offsets=segment_offsets,
            reversed=segment_reversed,
            u_origin=u_origin,
            u_min=np.minimum.reduceat(u_origin, segment_offsets[:-1]),
            u_max=np.maximum.reduceat(
                u_origin + trace_lengths[segment_plane], segment_offsets[:-1]
            ),
        )
