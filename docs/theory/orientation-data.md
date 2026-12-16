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

## Frames and rotations

A foliation with its lineation is a *frame* of three orthogonal axes. Reversing
either axis gives the same pair, so a pair is not one rotation but four. Lisle's
(1989) tensor and the `Lisle` distribution respect this (see
[Distributions](distributions.md#pairs-and-faults)). A directed frame is a
rotation in SO(3), described by `Rotation3` and the matrix Fisher distribution.

## References

- Lisle, R.J. (1989). The statistical analysis of orthogonal orientation data.
  *Journal of Geology* 97, 360–364.
- Mardia, K.V., Jupp, P.E. (2000). *Directional Statistics*. Wiley.
- Fisher, N.I., Lewis, T., Embleton, B.J.J. (1987). *Statistical Analysis of
  Spherical Data*. Cambridge University Press.
