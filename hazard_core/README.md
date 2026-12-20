# hazard-core

A general probabilistic seismic hazard analysis (PSHA) core. It calculates hazard curves for one rupture set at a time. It has no model knowledge: the model package gives the ruptures, the rates and the GMM.

## API

- `RuptureSet[R]`: the annual rates of the ruptures, with the shape (source branch, rupture), and the rupture data `ruptures` of any type `R`. The core does not read `ruptures`, it only passes it to the GMM function. Creating a `RuptureSet` raises a `ValueError` if the rates are not 2D, finite and >= 0.
- `compute_parametric_hazard(rupture_set, gm_pred_fn, imls)`: calculates the hazard curves with a parametric GMM.
  - `gm_pred_fn(ruptures)` returns the ln IM mean and the total standard deviation, each with the shape (GMM branch, rupture, IM). Bind the site parameters into it with a closure or `functools.partial`.
  - `imls` has the shape (IML,) for the same levels for all IMs, or (IM, IML).
  - The result is the annual exceedance rates, with the shape (source branch, GMM branch, IM, IML).
  - The ln IM has a normal distribution. The optional `truncation_level` truncates it at that many standard deviations on both sides. The default `None` gives no truncation.
  - Invalid inputs raise a `ValueError`. Examples are wrong shapes, NaN values, negative rates, std <= 0, IML <= 0 and truncation_level <= 0.
- `compute_nonparametric_hazard(rupture_set, gm_pred_fn, imls)`: calculates the hazard curves from IM samples, e.g. simulation realisations.
  - `gm_pred_fn(ruptures)` returns the IM values (linear units), with the shape (sample, IM), and the rupture index of each sample, with the shape (sample,). The number of samples can be different for each rupture.
  - Each sample of a rupture has equal weight, so P(IM > iml | rupture) is the fraction of its samples above iml. A rupture without samples does not contribute.
  - The result has the shape (source branch, IM, IML). There is no GMM branch axis.
  - Invalid inputs raise a `ValueError`, as for `compute_parametric_hazard`.

## Example

```python
import numpy as np
import hazard_core as hc

rupture_set = hc.RuptureSet(rates, rupture_df)  # rates: (source branch, rupture)


def gm_pred_fn(df):
    ...  # run the GMM for the site
    return ln_mean, std  # each (GMM branch, rupture, IM)


hazard = hc.compute_parametric_hazard(
    rupture_set, gm_pred_fn, np.geomspace(1e-4, 5.0, 100)
)
```

`nshm_2010/empirical_gmm_hazard.py` and `nshm_2010/cybershake_hazard.py` in the repository root are full examples. For large rupture sets, call the function on chunks of ruptures and add up the results. The chunks can run in threads if the GMM releases the GIL.
