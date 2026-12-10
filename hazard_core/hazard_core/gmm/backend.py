"""The ``gm_models`` GMM backend.

The backend calls the ``gm_models._core`` array API directly. It takes the
GMM settings (model, inputs constructor, fixed inputs and options) from the
``gm_models.Model`` objects, so it supports every ``gm_models`` model.
"""

import dataclasses
import functools
import inspect
import re

import gm_models
import numpy as np
from gm_models import _core, constants

from hazard_core.distances import Distances
from hazard_core.gmm.base import GMMResult
from hazard_core.ruptures import RuptureParameters
from hazard_core.site import Site

# Inputs that are not rupture, distance or standard site parameters, and
# their values if the site extras do not give them. These are the
# ``gm_models`` defaults.
_OPTIONAL_INPUTS: dict[str, float | bool] = {
    "vs30measured": False,
    "is_aftershock": False,
    "xvf": 0.0,
}
# Inputs that the Rust models take as boolean arrays.
_BOOLEAN_INPUTS = {"backarc", "vs30measured", "is_aftershock"}
_RUPTURE_INPUTS = {field.name for field in dataclasses.fields(RuptureParameters)}
_DISTANCE_INPUTS = {field.name for field in dataclasses.fields(Distances)}
_SITE_INPUTS = {"vs30", "z1pt0", "z2pt5"}
_SA_PATTERN = re.compile(r"SA\((?P<period>[0-9.eE+-]+)\)")
_SCALAR_IMTS = {"PGA": _core.IM.PGA, "PGV": _core.IM.PGV, "CAV": _core.IM.CAV}
_MODELS: dict[str, gm_models.Model] = {
    name: model
    for name in gm_models.__all__
    if isinstance(model := getattr(gm_models, name), gm_models.Model)
}


def core_im(imt: str) -> _core.IM:
    """Convert an IMT name to a ``gm_models._core`` IM.

    Parameters
    ----------
    imt : str
        The IMT: ``"PGA"``, ``"PGV"``, ``"CAV"`` or ``"SA(period)"``.

    Returns
    -------
    _core.IM
        The ``gm_models._core`` IM.

    Raises
    ------
    ValueError
        If the IMT is not supported.
    """
    if imt in _SCALAR_IMTS:
        return _SCALAR_IMTS[imt]()
    if match := _SA_PATTERN.fullmatch(imt):
        return _core.IM.SA(period=float(match["period"]))
    raise ValueError(f"The IMT {imt!r} is not supported.")


@dataclasses.dataclass(frozen=True)
class GmModelsGMM:
    """One GMM branch of a ``gm_models`` model.

    A model has at most one type of epistemic branch. Most models take a
    ``sigma_mu_epsilon``, the number of standard deviations of the
    epistemic uncertainty of the mean. A_22 and S_22 take an asymmetric
    ``branch`` instead.

    Attributes
    ----------
    model : str
        The ``gm_models`` model name, for example ``"ASK_14"``.
    tect_type : str
        The ``gm_models`` tectonic type, for example ``"ACTIVE_SHALLOW"``.
    sigma_mu_epsilon : float or None
        The epistemic ``sigma_mu_epsilon``, for the models that have it. None
        gives 0 (the central branch).
    branch : str or None
        The epistemic branch (``"LOWER"``, ``"CENTRAL"`` or ``"UPPER"``), for
        A_22 and S_22. None gives ``"CENTRAL"``.
    modified_sigma : bool or None
        True to use the NZ NSHM 2022 modified sigma, for the models that
        have it. None gives True, as in ``gm_models``.
    """

    model: str
    tect_type: str
    sigma_mu_epsilon: float | None = None
    branch: str | None = None
    modified_sigma: bool | None = None

    def __post_init__(self) -> None:
        """Check the model, the tectonic type and the settings.

        Raises
        ------
        ValueError
            If the model or the tectonic type does not exist, or a setting
            does not apply to the model.
        """
        if self.model not in _MODELS:
            raise ValueError(f"gm_models has no model {self.model!r}.")
        model = _MODELS[self.model]
        if self.tect_type not in model.inputs:
            raise ValueError(
                f"{self.model} does not support the tectonic type {self.tect_type!r}."
            )
        if (
            self.sigma_mu_epsilon is not None
            and model.epistemic is not constants.SIGMA_MU_EPSILON
        ):
            raise ValueError(f"{self.model} does not take sigma_mu_epsilon.")
        if self.branch is not None and model.epistemic is not constants.CORE_BRANCHES:
            raise ValueError(f"{self.model} does not take an epistemic branch.")
        if self.modified_sigma is not None and not model.modified_sigma:
            raise ValueError(f"{self.model} has no modified sigma.")

    @functools.cached_property
    def _settings(self) -> list[object]:
        """list[object]: The epistemic and modified-sigma arguments of the Rust model."""
        model = _MODELS[self.model]
        settings: list[object] = []
        if model.epistemic is constants.SIGMA_MU_EPSILON:
            settings.append(self.sigma_mu_epsilon or 0.0)
        elif model.epistemic is constants.CORE_BRANCHES:
            settings.append(
                constants.CORE_BRANCHES[
                    constants.EpistemicBranch(self.branch or "CENTRAL")
                ]
            )
        if model.modified_sigma:
            settings.append(
                True if self.modified_sigma is None else self.modified_sigma
            )
        return settings

    def evaluate(
        self,
        ruptures: RuptureParameters,
        distances: Distances,
        site: Site,
        imt: str,
    ) -> GMMResult:
        """Return the ln mean and the standard deviations for each rupture.

        Parameters
        ----------
        ruptures : RuptureParameters
            The rupture parameters.
        distances : Distances
            The distances from each rupture to the site.
        site : Site
            The site. ``z1pt0`` is in metres, as the Rust models take it.
        imt : str
            The intensity measure type, for example ``"PGA"`` or
            ``"SA(1.0)"``.

        Returns
        -------
        GMMResult
            The ln mean and the standard deviations of each rupture.

        Raises
        ------
        ValueError
            If the model needs an input that the arguments do not give.
        """
        model = _MODELS[self.model]
        constructor = model.inputs[constants.TectType(self.tect_type)]
        n = len(ruptures)
        inputs = []
        for name in inspect.signature(constructor).parameters:
            if name in model.fixed:
                value = np.full(n, model.fixed[name])
            elif name in _RUPTURE_INPUTS:
                value = getattr(ruptures, name)
            elif name in _DISTANCE_INPUTS:
                value = getattr(distances, name)
            elif name in _SITE_INPUTS:
                value = np.full(n, getattr(site, name))
            elif name in site.extras or name in _OPTIONAL_INPUTS:
                value = np.full(n, site.extras.get(name, _OPTIONAL_INPUTS.get(name)))
            else:
                raise ValueError(
                    f"{self.model} needs the input {name!r}. Give it in the site extras."
                )
            inputs.append(
                np.ascontiguousarray(
                    value, dtype=np.bool_ if name in _BOOLEAN_INPUTS else np.float64
                )
            )
        result = model.core(
            constructor(*inputs), core_im(imt), *self._settings, **model.options
        )
        return GMMResult(
            ln_mean=result.ln_mean,
            std_total=result.std_total,
            std_inter=result.std_inter,
            std_intra=result.std_intra,
        )
