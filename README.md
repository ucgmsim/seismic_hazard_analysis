# seismic_hazard_analysis

Two independent uv projects:

- `packages/hazard_core`: a general PSHA core. It calculates hazard curves for
  one rupture set at a time and has no model knowledge.
- `packages/nshm2022`: the NZ NSHM 2022 (v1.0.4) hazard model, built on
  `hazard_core`.

`hazard_core` never imports a model package. An import-linter contract
enforces this rule.

## Set up and checks

Each package has its own lock file and environment. `nshm2022` uses the core
from the same commit through a uv path source. In each package directory, run:

```bash
uv sync --all-groups
uv run ruff check
uv run ruff format --check
uv run ty check
uv run deptry .
uvx npdlint check
uv run pytest
```

In `packages/hazard_core`, also run `uv run lint-imports`.

CI runs the shared `ucgmsim/meta-ci-action` workflow once for each package,
plus import-linter.
