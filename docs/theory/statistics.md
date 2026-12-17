# Spherical statistics

## Mean direction and spread (vectors)

For $n$ unit vectors the resultant and mean resultant length are

$$\mathbf R=\sum_i \mathbf x_i,\qquad \bar R=\lVert\mathbf R\rVert/n\in[0,1].$$

The mean direction is $\mathbf R/\lVert\mathbf R\rVert$. $\bar R$ near 1 means a
tight cluster; a small $\bar R$ does **not** prove uniformity, since two opposite
clusters give $\bar R=0$.

## Precision and confidence (Fisher)

`fisher_statistics()` reports Fisher's precision and the maximum-likelihood
concentration:

$$k=\frac{n-1}{n-R},\qquad \coth\kappa-\frac1\kappa=\bar R .$$

The half-angle $\alpha$ of the confidence cone about the mean (Fisher 1953) is

$$\cos\alpha = 1-\frac{n-R}{R}\left(\left(\frac1{1-P}\right)^{1/(n-1)}-1\right)$$

for confidence level $P$ (0.95 gives the familiar α95). It assumes a Fisher
distributed sample and a reasonably high concentration. Before APSG 2.1, `k` was
the maximum-likelihood estimate.

## Axial data: the orientation tensor

For axes, adding vectors is meaningless. The orientation tensor

$$\mathbf T=\frac1n\sum_i\mathbf x_i\mathbf x_i^{\mathsf T}$$

is unchanged by reversing any $\mathbf x_i$. Its eigenvalues
$E_1\ge E_2\ge E_3$ sum to 1. The first eigenvector is the mean axis of a
cluster; the last is the pole of a girdle (for example the fold axis from poles
to bedding). Note that textbooks order eigenvalues in different ways. APSG
always uses the largest first. See [Fabric and eigenvalues](fabric.md).

`R()` of an axial set is the principal axis of $\mathbf T$, scaled by the length
of the resultant after turning all axes to its side.

## Confidence regions

| Data | Region | Method |
|---|---|---|
| vectors | circular cone | Fisher; bootstrap |
| vectors, elliptical | ellipse | Kent, ESAG |
| axes | cone about the mean or girdle pole | Watson |
| axes | ellipse of an eigenvector | Bingham (large sample) |
| tensors | ellipses of principal axes | Jelínek, tensor bootstrap |

The bootstrap resamples the data and needs no distribution, but it is
unreliable for very small samples. A confidence region describes the uncertainty
of the **mean**, not the scatter of the data.

## Weights and sampling bias

Lines and planes parallel to a borehole or outcrop are under-sampled. Terzaghi
weights correct this (see [Distributions](distributions.md#weighted-data-and-mixtures));
confidence regions then use the effective sample size
$(\sum w)^2/\sum w^2$.

## Circular descriptive statistics

`Vector2Set` has the descriptive statistics of MJ and F93; for a `Direction2Set`
they are computed from the doubled angles, with angles halved:

| method | statistic | source |
|----|----|----|
| `R(mean=True)`, `var()` | mean resultant, circular variance `1 - Rbar` | MJ (2.2.4), (2.3.3) |
| `csd()` | circular standard deviation `sqrt(-2 ln Rbar)` | MJ (2.3.11) |
| `angular_deviation()` | `sqrt(2 (1 - Rbar))` | MJ (2.3.12) |
| `circular_dispersion()` | `(1 - rho2) / (2 Rbar^2)` | MJ sec. 2.3.4 |
| `moment(p)`, `skewness()`, `kurtosis()` | trigonometric moments | MJ (2.4.2)-(2.4.13) |
| `median()` | circular median | F93 sec. 2.3.2 |

## Rose diagrams

`RosePlot` shows circular data as a histogram on a circle. Some choices affect how
it reads:

- **Bars**: the number of data per bin (`bins`, default 36), or with
  `density=True` the density, which integrates to 1 and makes sets of different
  size comparable. Features are weighted by their magnitude.
- **Axial data**: a `Direction` is an axis, so every datum is drawn in both
  $\theta$ and $\theta+180^\circ$ and the diagram is symmetric (a semicircular rose
  would carry the same information). The statistics of axial data, in contrast, use
  doubled angles (see below). For vectors only the measured direction is drawn.
- **Area or radius**: the eye reads the *area* of a petal, but a bar of length $r$
  has area growing as $r^2$, which exaggerates the dominant bins. `scaled=True` plots
  $r\propto\sqrt n$, the equal-area rose (Borradaile 2003, sec. 9.2), so that the area
  is proportional to the value.
- **Bin width and origin**: the shape of a histogram depends on both, and a
  maximum can appear or vanish when the bins shift (Borradaile 2003, sec. 9.2).
  Try several `bins` before interpreting a peak, or use `pdf()`.
- **Smoothed density**: `pdf()` replaces the histogram by a von Mises kernel density
  estimate, $\hat f(\theta)=\frac1n\sum_i w_i\,\frac{e^{\kappa\cos(\theta-\theta_i)}}{2\pi I_0(\kappa)}$
  (`kappa`, default 250). A large $\kappa$ follows the data closely; a small one
  smooths. The result does not depend on the bin origin. `density(dist)` draws a
  fitted [distribution](distributions.md) in the same units.
- **Mean and confidence**: `muci()` adds the mean direction and its confidence
  interval, from Fisher's method or the bootstrap, weighted like the bars.

## References

- Borradaile, G.J. (2003). *Statistics of Earth Science Data*. Springer.
- Fisher, R.A. (1953). Dispersion on a sphere. *Proceedings of the Royal Society
  A* 217, 295–305.
- Fisher, N.I. (1993). *Statistical Analysis of Circular Data*. Cambridge
  University Press. (F93)
- Fisher, N.I., Lewis, T., Embleton, B.J.J. (1987). *Statistical Analysis of
  Spherical Data*. Cambridge University Press. (FLE)
- Mardia, K.V., Jupp, P.E. (2000). *Directional Statistics*. Wiley. (MJ)
- Scheidegger, A.E. (1965). On the statistics of the orientation of bedding
  planes, grain axes, and similar sedimentological data. *U.S. Geological Survey
  Professional Paper* 525-C, 164–167.
