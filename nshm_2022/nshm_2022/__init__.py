"""NZ NSHM 2022 support for probabilistic seismic hazard analysis (PSHA).

`read_crustal_faults` reads the crustal fault ruptures for a site and
`get_mean_hazard` computes their mean hazard with `hazard_core`.
"""

from .crustal_faults import (
    IMLS,
    PERIODS,
    build_rates,
    get_mean_hazard,
    read_crustal_faults,
    weighted_mean,
)

__all__ = [
    "IMLS",
    "PERIODS",
    "build_rates",
    "get_mean_hazard",
    "read_crustal_faults",
    "weighted_mean",
]
