"""A base class for structures of arrays with one value per rupture."""

import dataclasses
from collections.abc import Sequence
from typing import Self

import numpy as np


@dataclasses.dataclass(frozen=True)
class RuptureArrays:
    """A structure of 1-D arrays, all with one value per rupture.

    Subclasses are frozen dataclasses whose fields are all 1-D arrays of the
    same length.
    """

    def __post_init__(self) -> None:
        """Check that all fields are 1-D arrays of the same length.

        Raises
        ------
        ValueError
            If a field is not 1-D, or if the fields have different lengths.
        """
        shapes = {np.shape(getattr(self, f.name)) for f in dataclasses.fields(self)}
        if len(shapes) > 1 or any(len(shape) != 1 for shape in shapes):
            raise ValueError(
                f"{type(self).__name__} fields must be 1-D arrays of one length,"
                f" not shapes {sorted(shapes)}."
            )

    def __len__(self) -> int:
        """Return the number of ruptures.

        Returns
        -------
        int
            The number of ruptures.
        """
        return len(getattr(self, dataclasses.fields(self)[0].name))

    def take(self, index: np.ndarray) -> Self:
        """Return the values of a subset of the ruptures.

        Parameters
        ----------
        index : np.ndarray
            Integer indices or a boolean mask of the ruptures to keep.

        Returns
        -------
        Self
            A new structure with the selected ruptures only.
        """
        return type(self)(
            **{f.name: getattr(self, f.name)[index] for f in dataclasses.fields(self)}
        )

    @classmethod
    def concatenate(cls, parts: Sequence[Self]) -> Self:
        """Join the ruptures of several structures, in order.

        Parameters
        ----------
        parts : Sequence[Self]
            The structures to join.

        Returns
        -------
        Self
            A new structure with the ruptures of all parts.
        """
        return cls(
            **{
                f.name: np.concatenate([getattr(part, f.name) for part in parts])
                for f in dataclasses.fields(cls)
            }
        )
