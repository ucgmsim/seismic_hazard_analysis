# hazard-core

A general probabilistic seismic hazard analysis (PSHA) core. It calculates hazard curves for one rupture set at a time. It has no model knowledge: the model package gives the ruptures, the rates and the GMM.

The calculation has two steps:

1. Calculate P(IM > iml | rupture) for each rupture. Disaggregation also uses this result.
2. Aggregate: sum rate × P(IM > iml | rupture) over the ruptures, to get the hazard curves.

The caller gives all ruptures in one `RuptureSet`. The core splits them into chunks along the rupture axis. The results are lazy dask arrays, chunked along the rupture axis. Call `.compute()` on them, or `dask.compute(...)` on many of them together. The default dask scheduler uses threads, so the GMM function must be thread-safe. If it releases the GIL, the chunks run in parallel.

## API

- `RuptureSet[R]`: all ruptures. It has the annual rates of the ruptures, with the shape (source branch, rupture), and the rupture data `ruptures` of type `R`. `R` must be `Sliceable`: it has `__len__` and `__getitem__(slice)`, with one item per rupture. A list, an `np.ndarray` and a `pd.DataFrame` are `Sliceable`. The core does not read `ruptures`. It slices it into chunks, and passes each chunk to the GMM function. An object with an `iloc` attribute (e.g. a `pd.DataFrame`) is sliced with `iloc`, so the chunks are by position, whatever the index. Creating a `RuptureSet` raises a `ValueError` if the rates are not 2D, finite and >= 0, or if the number of ruptures and rates differ.
- Chunking: each compute function has an optional `chunk_size`, the number of ruptures per chunk. The default `None` lets dask pick the size from its `array.chunk-size` config. The `gm_pred_fn` gets one chunk of `ruptures` at a time.
- `compute_parametric_excd_prob(rupture_set, gm_pred_fn, imls, *, n_gmm_branches, n_ims, truncation_level=None, chunk_size=None)`: calculates P(IM > iml | rupture) with a parametric GMM.
  - `gm_pred_fn(ruptures)` takes one chunk of the `ruptures`. It returns the ln IM mean and the total standard deviation, each with the shape (GMM branch, rupture, IM). Bind the site parameters into it with a closure or `functools.partial`.
  - `imls` has the shape (IML,) for the same levels for all IMs, or (IM, IML).
  - `n_gmm_branches` and `n_ims` give the shape that `gm_pred_fn` returns. Dask needs the shape to plan the computation, before it runs `gm_pred_fn`.
  - The result has the shape (rupture, GMM branch, IM, IML).
  - The ln IM has a normal distribution. The optional `truncation_level` truncates it at that many standard deviations on both sides. The default `None` gives no truncation.
  - Invalid inputs raise a `ValueError`. Invalid IMLs (e.g. IML <= 0) and truncation_level <= 0 raise at the call. Invalid `gm_pred_fn` outputs (e.g. a wrong shape, NaN values or std <= 0) raise on compute.
- `compute_nonparametric_excd_prob(rupture_set, gm_pred_fn, imls, *, n_ims, chunk_size=None)`: calculates P(IM > iml | rupture) from IM samples, e.g. simulation realisations.
  - `ruptures` has one item per rupture, e.g. a list with the sample DataFrame of each rupture. `gm_pred_fn(ruptures)` takes one chunk of it. It returns the IM values (linear units), with the shape (sample, IM), and the index of the rupture in the chunk (not in the whole set) of each sample, with the shape (sample,). The number of samples can be different for each rupture.
  - Each sample of a rupture has equal weight, so P(IM > iml | rupture) is the fraction of its samples above iml. A rupture without samples has P = 0.
  - The result has the shape (rupture, IM, IML). There is no GMM branch axis.
  - Invalid inputs raise a `ValueError`, as for `compute_parametric_excd_prob`.
- `aggregate_hazard(rupture_set, excd_prob)`: calculates the annual exceedance rates. The shape is (source branch, GMM branch, IM, IML) for the parametric case, and (source branch, IM, IML) for the nonparametric case.

## Example

```python
import numpy as np
import hazard_core as hc

# One RuptureSet for all ruptures, rates: (source branch, rupture).
rupture_set = hc.RuptureSet(rupture_df["rate"].to_numpy()[None, :], rupture_df)


def gm_pred_fn(df):
    ...  # run the GMM for the site, df is one chunk of rupture_df
    return ln_mean, std  # each (GMM branch, rupture, IM)


excd_prob = hc.compute_parametric_excd_prob(
    rupture_set, gm_pred_fn, np.geomspace(1e-4, 5.0, 100), n_gmm_branches=1, n_ims=9
)
hazard = hc.aggregate_hazard(rupture_set, excd_prob).compute()
```

`nshm_2010/empirical_gmm_hazard.py` and `nshm_2010/cybershake_hazard.py` in the repository root are full examples.
