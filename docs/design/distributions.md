# Distributions and statistics

Every orientation distribution is a class with the same interface, registered
under a short name. Which model is for which data is on
[Theory → Distributions](../theory/distributions.md).

## Common interface

Create a distribution from its parameters, sample it, and fit it back:

```pycon
>>> from apsg import *
>>> true = dist_kent(lin(120, 40), lin(30, 0), kappa=40, beta=15)
>>> l = true.rvs(150, rng=7, feature=lin)      # LineationSet
>>> d = dist_kent.fit(l)                       # or l.fit("kent")
>>> d.params
{'mean': ..., 'major': ..., 'kappa': 35.75..., 'beta': 12.66...}
```

- `pdf(x)`, `logpdf(x)` and `loglik(data)` accept a feature, a feature set or an
  array of vectors.
- `rvs(n, rng=None, feature=None)` returns a feature set. `rng` is an integer seed
  or a `numpy.random.Generator`; without it, the seed comes from numpy's global
  state, so `np.random.seed()` makes samples reproducible.
- `fit(data, method=...)` is a class method. `fit_info` holds the sample size, the
  log-likelihood, whether the solver converged and the statistics used.
  `FeatureSet.fit(name)` does the same, finding the model by class or short name.
- `mean`, `params` describe the fitted model; `type(d)(**d.params)` rebuilds it.
- `mean_confidence(level=0.95)` and `kappa_confidence()` give regions and intervals.
- `aic(data)`, `bic(data)` and `to_json()`.

Fitting a model of vectorial data to axial data warns and fits the data flipped
into one hemisphere (`halfspace()`), which is only adequate for clustered data.

## Generating samples

`random(n, model=..., **params)` takes the model as an instance, a class or a
name, and each set also has a `random_<name>()` method with the model's
parameters:

```pycon
>>> linset.random(50)                                  # uniform axes
>>> linset.random(50, model="watson", mean=lin(120, 30), kappa=10)
>>> linset.random_watson(50, mean=lin(120, 30), kappa=10)   # the same
>>> folset.random_bingham(50, mean=lin(120, 30), major=lin(30, 0),
...                       kappa_major=-2, kappa_minor=-20)
```

| set | `random_<name>()` |
|---|---|
| `vec2set` | `vonmises`, `wrapped_normal`, `wrapped_cauchy`, `cardioid`, `jones_pewsey` |
| `dir2set` | the above and `axial_vonmises` |
| `vecset` | `fisher`, `kent`, `esag` |
| `linset`, `folset` | the above and `watson`, `bingham`, `acg` |
| `pairset`, `faultset` | `lisle` (faults get a random sense) |
| `rotationset` | `matrix_fisher` |

Without a model, `random()` samples the uniform distribution. `uniform_sfs(n)`
and `uniform_gss(n)` give evenly spread, not random, vectors on the sphere.

## Plotting a distribution

`StereoNet.density()` contours the density of a distribution and
`StereoNet.confidence()` with `method="kent"` or `"esag"` draws the
confidence ellipse of the mean of the fitted model:

```pycon
>>> s = StereoNet()
>>> s.point(l)
>>> s.density(dist_kent.fit(l), levels=5)
>>> s.confidence(l, method="kent", color="r")
>>> s.show()
```

The density is shown in multiples of uniform distribution, for the axis a point
of the net stands for, i.e. a direction and its antipode combined. For a
distribution of axes it is `4 pi f(x)`. `StereoGrid.apply_distribution()`
computes the same values on a grid, which, unlike `apply_func()`, can be
saved. `RosePlot.density()` plots circular distributions in the same units as
`RosePlot.pdf()`:

```pycon
>>> d = dir2set.from_directions([12, 18, 195, 23, 7, 190, 15])
>>> r = RosePlot()
>>> r.pdf(d)
>>> r.density(d.fit("axial_vonmises"), fc="none", ec="r")
>>> r.show()
```

## Hypothesis tests

Sets and distributions have test methods (uniformity, common mean, equal
concentration, goodness of fit, symmetry). Each returns a `TestResult` with
`statistic`, `p_value`, `df`, `critical`, `source` and `reject()`. See
[Theory → Hypothesis tests](../theory/hypothesis-tests.md).

## Weights and mixtures

`weights=` (one non-negative number per datum) is accepted by `ortensor()`, the
statistics methods and the Fisher, Watson and Bingham fits; other fits raise
rather than ignore it. `BinghamMixture` describes several fracture sets and is
fitted by expectation–maximisation; `Vector3Set.cluster_bingham()` assigns data to
the sets.

## Where do I find…?

| I need… | Look at |
|---|---|
| the list of models and their names | [Theory → Distributions](../theory/distributions.md#overview) |
| to add a model | `apsg.feature._distributions`: set `name` and implement the density, sampler and fit |
| a confidence ellipse on a stereonet | `StereoNet.confidence()` |
