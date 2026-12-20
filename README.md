# seismic_hazard_analysis

- `hazard_core`: a general PSHA core (a uv project). It calculates hazard curves for one rupture set at a time and has no model knowledge. See `hazard_core/README.md`.
- `nshm_2010`: an example that computes the NZ NSHM 2010 hazard at one site with the NSHM 2022 empirical GMM logic tree. It is a uv standalone script, not a package.

`hazard_core` never imports a model package. An import-linter contract enforces this rule.

## hazard_core: set up and checks

In `hazard_core`, run:

```bash
uv sync --all-groups
uv run ruff check
uv run ruff format --check
uv run ty check
uv run deptry .
uvx npdlint check
uv run pytest
uv run lint-imports
```

CI runs the shared `ucgmsim/meta-ci-action` workflow and import-linter for `hazard_core`.

## nshm_2010: run

In `nshm_2010`, run:

```bash
uv run --script empirical_gmm_hazard.py hazard.csv --lat -43.5381 --lon 172.6474 --vs30 180.7 --z1pt0 0.337 --z2pt5 5.75 --no-backarc
```

The script header lists the dependencies. `gm_models`, `source_modelling` and `hazard_core` come from local paths next to this repository. `gm_models` is not an editable install, so after a change to it, add `--reinstall-package ucgmsim-gmm`.

The output CSV has one row for each (rupture set, period) and one column for each IML (g). The values are annual exceedance rates. The `total` rupture set is the sum of all rupture sets. A JSON file with the same name holds the run settings.
