"""The rupture set: the unit of work of the core."""

import dataclasses
import functools

import numpy as np

from hazard_core.occurrence import OccurrenceModel, Poisson
from hazard_core.ruptures.faults import FaultRuptures
from hazard_core.ruptures.parameters import RuptureParameters
from hazard_core.ruptures.points import PointRuptures


@dataclasses.dataclass(frozen=True)
class RuptureSet:
    """A group of ruptures in one tectonic region type (TRT).

    The rupture set stores the geometry once. All its source branches use
    this geometry. Only the rupture rates change between the source branches.

    Attributes
    ----------
    trt : str
        The tectonic region type. The core does not interpret it.
    ruptures : tuple[FaultRuptures | PointRuptures, ...]
        The blocks of ruptures. The rupture order of the set is the order of
        the blocks, then the order in each block.
    rates : np.ndarray
        The annual rate of each rupture in each source branch, shape
        ``(n_source_branch, n_rupture)``.
    occurrence : OccurrenceModel
        The temporal occurrence model. The default is Poisson.
    """

    trt: str
    ruptures: tuple[FaultRuptures | PointRuptures, ...]
    rates: np.ndarray
    occurrence: OccurrenceModel = dataclasses.field(default_factory=Poisson)

    def __post_init__(self) -> None:
        """Check the rate matrix and the occurrence model.

        Raises
        ------
        ValueError
            If the rate matrix does not have one column per rupture, if a
            rate is negative or not finite, or if the occurrence model does
            not agree with the rate matrix.
        """
        if self.rates.ndim != 2 or self.rates.shape[1] != len(self):
            raise ValueError(
                f"rates must have the shape (n_source_branch, {len(self)}),"
                f" not {self.rates.shape}."
            )
        if not np.all(np.isfinite(self.rates)) or np.any(self.rates < 0):
            raise ValueError("rates must be finite and not negative.")
        self.occurrence.check(*self.rates.shape)

    def __len__(self) -> int:
        """Return the number of ruptures.

        Returns
        -------
        int
            The number of ruptures in all blocks.
        """
        return sum(len(block) for block in self.ruptures)

    @functools.cached_property
    def parameters(self) -> RuptureParameters:
        """RuptureParameters: The GMM rupture parameters of all ruptures, in rupture order."""
        return RuptureParameters.concatenate(
            [block.parameters for block in self.ruptures]
        )
