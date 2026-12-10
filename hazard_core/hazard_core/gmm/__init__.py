"""The GMM interface and the ``gm_models`` backend."""

from hazard_core.gmm.backend import GmModelsGMM, core_im
from hazard_core.gmm.base import GMMResult, GroundMotionModel

__all__ = ["GMMResult", "GmModelsGMM", "GroundMotionModel", "core_im"]
