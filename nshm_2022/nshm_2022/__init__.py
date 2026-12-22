"""NZ NSHM 2022 support for probabilistic seismic hazard analysis (PSHA).

`read_faults` and `read_ds` read the fault and distributed seismicity ruptures
of one tectonic type for a site, and `get_mean_hazard` computes their mean hazard
with `hazard_core`.
"""

from .ds import read_ds
from .faults import read_faults
from .hazard import IMLS, PERIODS, TRUNCATION_LEVEL, get_mean_hazard, weighted_mean
from .model import build_rates

__all__ = [
    "IMLS",
    "PERIODS",
    "TRUNCATION_LEVEL",
    "build_rates",
    "get_mean_hazard",
    "read_ds",
    "read_faults",
    "weighted_mean",
]
