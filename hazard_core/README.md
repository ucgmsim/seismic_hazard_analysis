# hazard-core

A general probabilistic seismic hazard analysis (PSHA) core.

The core calculates annual exceedance rates for one rupture set at a time:
`Λ[source_branch, gmm_branch, iml]`. It has no logic-tree object. A model
package defines the rupture sets, the combinations of set curves and the
weights. The core gives stateless helpers that calculate weighted statistics
over these combinations.

The core never imports a model package. An import-linter contract in CI
enforces this rule.
