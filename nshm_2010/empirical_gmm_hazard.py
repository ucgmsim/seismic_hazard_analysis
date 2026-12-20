"""Compute the NSHM 2010 hazard with the NZ NSHM 2022 empirical GMM logic tree.

As in CyberShake NZ v25.6 (CS200), the GMMs come from the NSHM 2022 GMCM logic
tree (Bradley et al. 2024), run with `gm_models.run_nshm2022` (pSA only).
"""

import common


def main() -> None:
    """Compute the NSHM 2010 empirical GMM hazard."""
    ds_erf_df = common.read_ds_erf()
    fault_erf_df = common.read_fault_erf()


if __name__ == "__main__":
    main()
