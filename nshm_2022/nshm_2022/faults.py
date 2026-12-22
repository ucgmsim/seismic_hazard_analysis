"""Read the NSHM 2022 fault ruptures for one site."""

import warnings
from pathlib import Path

import gm_models as gmm
import hazard_core as hc
import numpy as np
import pandas as pd
from nshmdb.read import NSHMDB
from source_modelling import sources

from . import model


def read_faults(
    db_ffp: Path,
    site: np.ndarray,
    tect_type: gmm.constants.TectType,
    max_distance_mw_km: np.ndarray | None = None,
) -> tuple[hc.RuptureSet[pd.DataFrame], np.ndarray]:
    """Read the fault ruptures and the GMM inputs for one site.

    Ruptures beyond the maximum distance are removed. The slab has no fault
    sources, so its rupture set is empty.

    Parameters
    ----------
    db_ffp : Path
        The NSHMDB file.
    site : np.ndarray
        The site (lat, lon, depth), depth in metres.
    tect_type : gmm.constants.TectType
        The tectonic type.
    max_distance_mw_km : np.ndarray, optional
        The maximum distance as (Mw, km) rows, with the shape (n, 2).
        Default: the NSHM v1.0.4 value of the tectonic type.

    Returns
    -------
    rupture_set : hc.RuptureSet[pd.DataFrame]
        The rates of the source branches and the ruptures, with OpenQuake column
        names. Distances are in km. rx and ry0 are only given for active shallow
        crust, because the subduction GMMs do not use them.
    source_weights : np.ndarray
        The weight of each source branch, with the shape (source branch,).
    """
    if max_distance_mw_km is None:
        max_distance_mw_km = model.MAX_DISTANCE_MW_KM[tect_type]
    with NSHMDB(db_ffp) as db:
        parts, source_weights = model.read_source_branches(db, tect_type)
        rupture_ids = np.concatenate(
            [
                db.ruptures(component=component)["fault_rupture_id"].to_numpy()
                for component in model.COMPONENTS[tect_type]
            ]
        )
        rate_df = pd.concat(
            [
                db.ruptures(branch_id=int(branch_id)).assign(branch_id=branch_id)[
                    ["branch_id", "fault_rupture_id", "rate"]
                ]
                for branch_id in parts["branch_id"].unique()
            ]
        )
        rows = []
        keep = np.zeros(len(rupture_ids), dtype=bool)
        # Ruptures share fault sections, so compute each section only once.
        # fault_section_id -> (planes, area in km^2, rrup in m, rjb in m)
        sections: dict[int, tuple[list[sources.Plane], float, float, float]] = {}
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "Fault planes are connected", category=UserWarning
            )
            warnings.filterwarnings(
                "ignore", "Ry0 is not well-defined", category=RuntimeWarning
            )
            for i, rupture_id in enumerate(rupture_ids):
                rupture = db.rupture(int(rupture_id))
                for s in rupture.sections:
                    if s.fault_section_id not in sections:
                        planes = s.planes
                        sections[s.fault_section_id] = (
                            planes,
                            sum(p.area for p in planes),
                            float(min(p.rrup_distance(site) for p in planes)),
                            float(min(p.rjb_distance(site) for p in planes)),
                        )
                _, areas, rrups, rjbs = zip(
                    *(sections[s.fault_section_id] for s in rupture.sections)
                )
                rrup = min(rrups) / 1000
                keep[i] = model.within_max_distance(
                    max_distance_mw_km, rupture.magnitude, rrup
                )
                if not keep[i]:
                    continue
                # Area weighted means over the sections, as in OpenQuake MultiSurface.
                dip, ztor, zbot = np.array(
                    [(s.dip, s.upper_depth, s.lower_depth) for s in rupture.sections]
                ).T
                width = (zbot - ztor) / np.sin(np.radians(dip))
                rows.append(
                    {
                        "mag": rupture.magnitude,
                        "rake": rupture.rake,
                        "dip": np.average(dip, weights=areas),
                        "ztor": np.average(ztor, weights=areas),
                        "zbot": np.average(zbot, weights=areas),
                        "width": np.average(width, weights=areas),
                        "hypo_depth": (ztor.min() + zbot.max()) / 2,
                        "rrup": rrup,
                        "rjb": min(rjbs) / 1000,
                    }
                )
                if tect_type != model.TectType.ACTIVE_SHALLOW:
                    continue
                # The same as `rupture.faults`, but from the cached planes.
                faults: list[sources.Fault | sources.Plane] = [
                    sources.Fault(
                        [p for s in part for p in sections[s.fault_section_id][0]]
                    )
                    for part in rupture.fault_parts.values()
                ]
                # ponytail: GC2 Rx of all faults, not of the nearest fault.
                rows[-1]["rx"] = (
                    sources.multi_fault_rx_ry_distance(faults, site[None])[0].item()
                    / 1000
                )
                rows[-1]["ry0"] = float(sources.ry0_distance(faults, site[:2])) / 1000
    rupture_df = pd.DataFrame(rows, index=rupture_ids[keep])
    rates = model.build_source_rates(
        rate_df,
        parts["source_idx"].to_numpy(),
        parts["branch_id"].to_numpy(),
        rupture_ids,
    )
    return hc.RuptureSet(rates[:, keep], rupture_df), source_weights
