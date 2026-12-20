"""General probabilistic seismic hazard analysis (PSHA) core."""

from .hazard import RuptureSet, compute_nonparametric_hazard, compute_parametric_hazard

__all__ = ["RuptureSet", "compute_nonparametric_hazard", "compute_parametric_hazard"]
