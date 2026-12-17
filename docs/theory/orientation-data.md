# Orientation data

## Four kinds of data

The kind of data decides which statistics are valid.

| Kind | One observation | Examples | APSG |
|---|---|---|---|
| vectorial | a directed line **x** | remanence, palaeocurrent, slip with sense | `Vector2`, `Vector3` |
| axial | the pair ±**x** | lineation, pole to foliation | `Direction`, `Lineation`, `Foliation` |
| frame | several perpendicular axes measured together | foliation with its lineation, fault | `Pair`, `Fault`, `Rotation3` |
| tensor | a frame plus three magnitudes | susceptibility, stress, strain | `Ellipsoid`, `Stress3`, `OrientationTensor3` |

The arithmetic mean of 1° and 359° is 180° although the obvious mean is 0°: angles
need directional statistics. For axes, x and −x are the same observation, so the
methods must be antipodally symmetric (Mardia and Jupp 2000; Lisle 1989).

## Coordinates

Unit vectors are stored in a north–east–down frame,

$$\mathbf x=(\cos p\cos t,\ \cos p\sin t,\ \sin p)$$

for a line of trend $t$ and plunge $p$. A plane is stored as its unit normal: for
dip direction $d$ and dip $\delta$ the pole has trend $d+180^\circ$ and plunge
$90^\circ-\delta$.

## Angles and products

For vectors $\cos\theta = \mathbf a\cdot\mathbf b$. For axes APSG takes
$|\mathbf a\cdot\mathbf b|$, so angles lie between 0° and 90°. The cross product
gives the line of intersection of two planes, or the plane containing two lines.

## Projections

A stereonet shows one hemisphere. For a direction at angle $\theta$ from the
vertical, the radius on the net is

| Net | Radius (primitive = 1) | Preserves |
|---|---|---|
| Schmidt (equal area) | $\sqrt2\,\sin(\theta/2)$ | area, so densities are comparable |
| Wulff (equal angle) | $\tan(\theta/2)$ | angles, so circles stay circles |

Use the Schmidt net for densities and contouring, the Wulff net for geometric
constructions.

## Density contouring

`StereoNet.contour()` estimates the density of axes on the sphere and shows it as
**standard deviations above the value expected for a uniform distribution**, so
a level of 3 means 3σ whichever method computed it and values are comparable
between plots. Axes and their antipodes are the same observation, so the density
is folded onto the displayed hemisphere. Two methods are available (`method=`):

- `"kamb"`, the exponential Kamb method (Kamb 1959; Vollmer 1995). Each datum
  $\mathbf x_i$ contributes a kernel $\exp\left(k\,(|\mathbf x_i\cdot\mathbf g|-1)\right)$
  at a grid point $\mathbf g$. The kernel concentration is
  $k=2(1+n/\sigma^2)$, so the `sigma` argument (default 3) sets the smoothing and
  the kernel narrows as $n$ grows. The summed counts are divided by Vollmer's
  normalizer $\sqrt{n(k/2-1)}/k$, which gives unit standard deviation under
  uniformity, and the mean `sigma` is subtracted, giving a Z statistic with mean 0.
- `"sph"` (default), a spherical-harmonic expansion of the density of axes. Only
  even degrees up to `n_max` enter, since odd ones vanish for axes. Coefficients are
  tapered by a Lanczos factor $\operatorname{sinc}(\ell/(n_\max+1))$ to suppress ringing
  near concentrated peaks, and the density is normalized to a mean of 1. Its
  deviation from 1 is divided by the standard deviation under uniformity,
  $\sqrt{\sum_\ell \operatorname{sinc}^2(\ell/(n_\max+1))(2\ell+1)/n}$. By default `n_max`
  is chosen to match the angular resolution of the Kamb kernel for the same `sigma`.

Both are density estimates, not tests: a peak above 3σ shows a concentration only
when the sample is independent and the axes are not biased by the sampling
direction (see [Spherical statistics](statistics.md#weights-and-sampling-bias)).
Contour densities on the Schmidt net, where equal areas mean equal counts under
uniformity; on a Wulff net the same density looks distorted.

## Frames and rotations

A foliation with its lineation is a *frame* of three orthogonal axes. Reversing
either axis gives the same pair, so a pair is not one rotation but four. Lisle's
(1989) tensor and the `Lisle` distribution respect this (see
[Distributions](distributions.md#pairs-and-faults)). A directed frame is a
rotation in SO(3), described by `Rotation3` and the matrix Fisher distribution.

## References

- Lisle, R.J. (1989). The statistical analysis of orthogonal orientation data.
  *Journal of Geology* 97, 360–364.
- Kamb, W.B. (1959). Ice petrofabric observations from Blue Glacier, Washington,
  in relation to theory and experiment. *Journal of Geophysical Research* 64,
  1891–1909.
- Mardia, K.V., Jupp, P.E. (2000). *Directional Statistics*. Wiley.
- Vollmer, F.W. (1995). C program for automatic contouring of spherical orientation
  data using a modified Kamb method. *Computers & Geosciences* 21, 31–49.
- Fisher, N.I., Lewis, T., Embleton, B.J.J. (1987). *Statistical Analysis of
  Spherical Data*. Cambridge University Press.
