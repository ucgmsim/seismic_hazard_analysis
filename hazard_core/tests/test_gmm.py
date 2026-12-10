"""Phase 2 gate: the gm_models backend agrees with direct gm_models calls."""

import itertools

import gm_models
import numpy as np
import pandas as pd
import pytest
from gm_models import _core, constants

from hazard_core.distances import Distances
from hazard_core.gmm import GmModelsGMM, GroundMotionModel, core_im
from hazard_core.ruptures import RuptureParameters
from hazard_core.site import Site

N = 200
IMTS = ["PGA", "SA(0.1)", "SA(0.5)", "SA(1.0)", "SA(3.0)", "SA(10.0)"]

# The 10 models of the NSHM 2022 GMCM and their tectonic types.
NSHM_MODELS = {
    "S_22": ["ACTIVE_SHALLOW"],
    "A_22": ["ACTIVE_SHALLOW", "SUBDUCTION_INTERFACE", "SUBDUCTION_SLAB"],
    "ASK_14": ["ACTIVE_SHALLOW"],
    "BSSA_14": ["ACTIVE_SHALLOW"],
    "CB_14": ["ACTIVE_SHALLOW"],
    "CY_14": ["ACTIVE_SHALLOW"],
    "Br_13": ["ACTIVE_SHALLOW"],
    "AG_20": ["SUBDUCTION_INTERFACE", "SUBDUCTION_SLAB"],
    "P_21": ["SUBDUCTION_INTERFACE", "SUBDUCTION_SLAB"],
    "K_20": ["SUBDUCTION_INTERFACE", "SUBDUCTION_SLAB"],
}


@pytest.fixture(scope="module")
def inputs() -> tuple[RuptureParameters, Distances]:
    rng = np.random.default_rng(10)
    ztor = rng.uniform(0.0, 15.0, N)
    width = rng.uniform(2.0, 30.0, N)
    dip = rng.uniform(15.0, 90.0, N)
    zbot = ztor + width * np.sin(np.radians(dip))
    rrup = rng.uniform(1.0, 300.0, N)
    rjb = rrup * rng.uniform(0.5, 1.0, N)
    return (
        RuptureParameters(
            mag=rng.uniform(5.0, 8.5, N),
            rake=rng.uniform(-180.0, 180.0, N),
            dip=dip,
            ztor=ztor,
            zbot=zbot,
            width=width,
            hypo_depth=(ztor + zbot) / 2.0,
        ),
        Distances(
            rrup=rrup,
            rjb=rjb,
            rx=rjb * rng.uniform(-1.0, 1.0, N),
            ry0=rjb * rng.uniform(0.0, 1.0, N),
        ),
    )


SITES = [
    Site(-41.0, 174.0, 250.0, 300.0, 2.0, {"vs30measured": True, "backarc": False}),
    Site(-38.0, 176.0, 760.0, 40.0, 0.6, {"vs30measured": False, "backarc": True}),
]


def direct_run(
    name: str,
    tect_type: str,
    ruptures: RuptureParameters,
    distances: Distances,
    site: Site,
    imt: str,
    **kwargs: object,
) -> np.ndarray:
    """Run the model through the gm_models DataFrame API (Z1.0 in km)."""
    df = pd.DataFrame(
        {
            **{
                field: getattr(ruptures, field)
                for field in ruptures.__dataclass_fields__
            },
            **{
                field: getattr(distances, field)
                for field in distances.__dataclass_fields__
            },
            "vs30": site.vs30,
            "z1pt0": site.z1pt0 / 1e3,
            "z2pt5": site.z2pt5,
            **site.extras,
        }
    )
    if imt == "PGA":
        ds = getattr(gm_models, name).run(
            constants.TectType(tect_type), df, "PGA", **kwargs
        )
    else:
        period = float(imt[3:-1])
        ds = (
            getattr(gm_models, name)
            .run(constants.TectType(tect_type), df, "pSA", [period], **kwargs)
            .isel(period=0)
        )
    return np.stack(
        [ds[v].to_numpy() for v in ("ln_mean", "std_total", "std_inter", "std_intra")]
    )


def branch_settings(name: str) -> list[tuple[dict[str, object], dict[str, object]]]:
    """Pairs of (backend settings, gm_models run arguments) for each branch."""
    model = getattr(gm_models, name)
    pairs = []
    for branch in constants.EpistemicBranch:
        if model.epistemic is constants.SIGMA_MU_EPSILON:
            ours: dict[str, object] = {
                "sigma_mu_epsilon": constants.SIGMA_MU_EPSILON[branch]
            }
        else:
            ours = {"branch": str(branch)}
        for modified_sigma in [True, False] if model.modified_sigma else [None]:
            backend: dict[str, object] = dict(ours)
            direct: dict[str, object] = {"epistemic_branch": branch}
            if modified_sigma is not None:
                backend["modified_sigma"] = modified_sigma
                direct["modified_sigma"] = modified_sigma
            pairs.append((backend, direct))
    return pairs


@pytest.mark.parametrize(
    ("name", "tect_type"),
    [(name, tect_type) for name, types in NSHM_MODELS.items() for tect_type in types],
)
def test_backend_agrees_with_gm_models(
    inputs: tuple[RuptureParameters, Distances], name: str, tect_type: str
) -> None:
    ruptures, distances = inputs
    for (backend, direct), site, imt in itertools.product(
        branch_settings(name), SITES, IMTS
    ):
        gmm: GroundMotionModel = GmModelsGMM(
            name,
            tect_type,
            **backend,  # ty: ignore[invalid-argument-type]
        )
        result = gmm.evaluate(ruptures, distances, site, imt)
        expected = direct_run(name, tect_type, ruptures, distances, site, imt, **direct)
        np.testing.assert_array_equal(
            np.stack(
                [result.ln_mean, result.std_total, result.std_inter, result.std_intra]
            ),
            expected,
            err_msg=f"{name} {tect_type} {backend} {imt}",
        )


@pytest.mark.parametrize("name", ["ASK_14", "BSSA_14", "CY_14", "CB_14", "Br_13"])
def test_sigma_mu_epsilon_moves_the_mean(
    inputs: tuple[RuptureParameters, Distances], name: str
) -> None:
    # The NSHM uses sigma_mu_epsilon = +-1.28155. The mean must move up for
    # the upper branch and down for the lower branch, and sigma must not change.
    ruptures, distances = inputs
    results = [
        GmModelsGMM(name, "ACTIVE_SHALLOW", sigma_mu_epsilon=epsilon).evaluate(
            ruptures, distances, SITES[0], "SA(1.0)"
        )
        for epsilon in (-1.28155, 0.0, 1.28155)
    ]
    assert np.all(results[0].ln_mean < results[1].ln_mean)
    assert np.all(results[1].ln_mean < results[2].ln_mean)
    np.testing.assert_array_equal(results[0].std_total, results[2].std_total)


def test_settings_are_checked() -> None:
    with pytest.raises(ValueError, match="no model"):
        GmModelsGMM("NOT_A_MODEL", "ACTIVE_SHALLOW")
    with pytest.raises(ValueError, match="tectonic type"):
        GmModelsGMM("ASK_14", "SUBDUCTION_SLAB")
    with pytest.raises(ValueError, match="sigma_mu_epsilon"):
        GmModelsGMM("S_22", "ACTIVE_SHALLOW", sigma_mu_epsilon=1.0)
    with pytest.raises(ValueError, match="epistemic branch"):
        GmModelsGMM("ASK_14", "ACTIVE_SHALLOW", branch="UPPER")
    with pytest.raises(ValueError, match="modified sigma"):
        GmModelsGMM("ASK_14", "ACTIVE_SHALLOW", modified_sigma=True)


def test_missing_site_extra_is_an_error(
    inputs: tuple[RuptureParameters, Distances],
) -> None:
    site = Site(-41.0, 174.0, 400.0, 100.0, 1.0)
    with pytest.raises(ValueError, match="backarc"):
        GmModelsGMM("P_21", "SUBDUCTION_SLAB").evaluate(*inputs, site, "PGA")


def test_core_im() -> None:
    assert isinstance(core_im("PGA"), _core.IM.PGA)
    sa = core_im("SA(0.75)")
    assert isinstance(sa, _core.IM.SA)
    assert sa.period == 0.75
    with pytest.raises(ValueError, match="not supported"):
        core_im("SA0.1")
