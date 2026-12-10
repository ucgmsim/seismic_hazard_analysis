"""Temporal occurrence models: from rupture rates to set curves.

An occurrence model combines the rupture rates ``R[b, r]`` of a rupture set
with the exceedance probabilities ``P[r, l]`` of one GMM branch. The result
is the set curve ``Λ[b, l]`` in annual rates. For a non-Poisson model, the
rate is the Poisson-equivalent rate ``-ln(PNE) / T``, where PNE is the
probability of no exceedance in the investigation time ``T``. So the set
curves of independent rupture sets add, for all models.
"""

import dataclasses
from typing import Protocol

import numpy as np
import scipy.sparse


class OccurrenceModel(Protocol):
    """A temporal occurrence model of a rupture set."""

    def check(self, n_source_branch: int, n_rupture: int) -> None:
        """Check that the model agrees with the shape of the rate matrix.

        Parameters
        ----------
        n_source_branch : int
            The number of source branches.
        n_rupture : int
            The number of ruptures.
        """
        ...

    def set_curves(
        self, rates: np.ndarray, index: np.ndarray, poe: np.ndarray
    ) -> np.ndarray:
        """Return the set curves of one GMM branch.

        Parameters
        ----------
        rates : np.ndarray
            The rate matrix of the rupture set, shape
            ``(n_source_branch, n_rupture)``.
        index : np.ndarray
            The ruptures that ``poe`` gives values for. All other ruptures do
            not exceed any IML.
        poe : np.ndarray
            The exceedance probability of each rupture in ``index`` at each
            IML, shape ``(len(index), n_iml)``.

        Returns
        -------
        np.ndarray
            The annual rates, shape ``(n_source_branch, n_iml)``.
        """
        ...


@dataclasses.dataclass(frozen=True)
class Poisson:
    """Each rupture occurs as an independent Poisson process."""

    def check(self, n_source_branch: int, n_rupture: int) -> None:
        """Check that the model agrees with the shape of the rate matrix.

        A Poisson model fits all shapes.

        Parameters
        ----------
        n_source_branch : int
            The number of source branches.
        n_rupture : int
            The number of ruptures.
        """

    def set_curves(
        self, rates: np.ndarray, index: np.ndarray, poe: np.ndarray
    ) -> np.ndarray:
        """Return the set curves ``Λ[b, l] = R[b, :] @ P[:, l]``.

        Parameters
        ----------
        rates : np.ndarray
            The rate matrix of the rupture set, shape
            ``(n_source_branch, n_rupture)``.
        index : np.ndarray
            The ruptures that ``poe`` gives values for.
        poe : np.ndarray
            The exceedance probability of each rupture in ``index`` at each
            IML, shape ``(len(index), n_iml)``.

        Returns
        -------
        np.ndarray
            The annual rates, shape ``(n_source_branch, n_iml)``.
        """
        return rates[:, index] @ poe


@dataclasses.dataclass(frozen=True)
class NegativeBinomial:
    """Negative binomial (NB) occurrence of groups of ruptures.

    The number of events in a group in the investigation time ``T`` has an NB
    distribution with the mean ``μ T`` and the dispersion ``α``. The mean
    rate of a group is the sum of the rates of its ruptures:
    ``μ = Σ_{r in group} R[b, r]``. Each event is one rupture of the group,
    with the probability ``R[b, r] / μ``. The probability of no exceedance
    is the probability generating function of the NB distribution at
    ``1 - p_grp``, where ``p_grp = Σ_r R[b, r] P[r, l] / μ``. This gives the
    exact closed form of the infinite series::

        -ln PNE = (1 / α) ln(1 + α μ T p_grp)

    The model package defines the groups. For example, a group can be one
    point source, one magnitude bin or one rupture. Ruptures that are in no
    group are Poisson ruptures.

    Attributes
    ----------
    group : np.ndarray
        The group of each rupture of the set, from 0. The value -1 marks a
        Poisson rupture.
    dispersion : np.ndarray
        The dispersion ``α`` of each group in each source branch, shape
        ``(n_source_branch, n_group)``. All values must be positive.
    investigation_time : float
        The investigation time ``T`` in years.
    """

    group: np.ndarray
    dispersion: np.ndarray
    investigation_time: float = 1.0

    def __post_init__(self) -> None:
        """Check the groups and the dispersions.

        Raises
        ------
        ValueError
            If a group number is less than -1, if the dispersion matrix does
            not have one column per group, or if a dispersion or the
            investigation time is not positive.
        """
        if self.group.ndim != 1 or np.any(self.group < -1):
            raise ValueError("group must be a 1-D array of values from -1.")
        if (
            self.dispersion.ndim != 2
            or self.dispersion.shape[1] != self.group.max() + 1
        ):
            raise ValueError(
                "dispersion must have the shape (n_source_branch, n_group)."
            )
        if not np.all(self.dispersion > 0) or not self.investigation_time > 0:
            raise ValueError(
                "The dispersions and the investigation time must be positive."
            )

    def check(self, n_source_branch: int, n_rupture: int) -> None:
        """Check that the model agrees with the shape of the rate matrix.

        Parameters
        ----------
        n_source_branch : int
            The number of source branches.
        n_rupture : int
            The number of ruptures.

        Raises
        ------
        ValueError
            If there is not one group value per rupture, or not one row of
            dispersions per source branch.
        """
        if len(self.group) != n_rupture or len(self.dispersion) != n_source_branch:
            raise ValueError(
                "The NB groups and dispersions do not agree with the rate matrix."
            )

    def set_curves(
        self, rates: np.ndarray, index: np.ndarray, poe: np.ndarray
    ) -> np.ndarray:
        """Return the set curves, with the exact NB rate for each group.

        Parameters
        ----------
        rates : np.ndarray
            The rate matrix of the rupture set, shape
            ``(n_source_branch, n_rupture)``.
        index : np.ndarray
            The ruptures that ``poe`` gives values for.
        poe : np.ndarray
            The exceedance probability of each rupture in ``index`` at each
            IML, shape ``(len(index), n_iml)``.

        Returns
        -------
        np.ndarray
            The Poisson-equivalent annual rates ``-ln(PNE) / T``, shape
            ``(n_source_branch, n_iml)``.
        """
        group = self.group[index]
        poisson = group < 0
        n_branch, n_group = self.dispersion.shape
        # The Poisson-equivalent rate of each group, μ p_grp, as one sparse
        # product: row b * n_group + k holds R[b, r] for the ruptures of k.
        grouped = index[~poisson]
        group_rates = scipy.sparse.csr_array(
            (
                rates[:, grouped].ravel(),
                (
                    (np.arange(n_branch)[:, None] * n_group + group[~poisson]).ravel(),
                    np.tile(np.arange(len(grouped)), n_branch),
                ),
            ),
            shape=(n_branch * n_group, len(grouped)),
        )
        mean_exceedances = (group_rates @ poe[~poisson]).reshape(n_branch, n_group, -1)
        alpha_t = self.dispersion[:, :, None] * self.investigation_time
        return rates[:, index[poisson]] @ poe[poisson] + np.sum(
            np.log1p(alpha_t * mean_exceedances) / alpha_t, axis=1
        )
