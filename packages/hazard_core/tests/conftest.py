"""Shared fixtures for the hazard_core tests."""

import numpy as np
import pytest

from . import synthetic_model as sm


@pytest.fixture(scope="session")
def reference_set_curves() -> dict[str, np.ndarray]:
    """Return the reference set curves of the synthetic model."""
    return sm.reference_set_curves()
