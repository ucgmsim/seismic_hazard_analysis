"""Checks of the NSHM 2022 default IMTs and IMLs."""

from nshm2022.config import defaults


def test_imls() -> None:
    assert len(defaults.IMLS) == 44
    assert list(defaults.IMLS) == sorted(set(defaults.IMLS))


def test_imts() -> None:
    assert len(defaults.IMTS) == 27
    assert defaults.IMTS[0] == "PGA"
    assert defaults.IMTS[-1] == "SA(10.0)"
