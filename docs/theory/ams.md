# Anisotropy of magnetic susceptibility

The magnetic susceptibility of a rock depends on the direction of the applied
field. It is a symmetric second-rank tensor with principal values
$k_1\ge k_2\ge k_3$, which reflect the fabric of the magnetic grains.

## Parameters (Jelínek 1981)

With $\eta_i=\ln k_i$ and $\eta$ their mean:

| Parameter | Definition |
|---|---|
| lineation | $L=k_1/k_2$ |
| foliation | $F=k_2/k_3$ |
| degree | $P=k_1/k_3$ |
| corrected degree | $P_j=\exp\sqrt{2\sum(\eta_i-\eta)^2}$ |
| shape | $T=(2\eta_2-\eta_1-\eta_3)/(\eta_1-\eta_3)$: −1 prolate, +1 oblate |

The principal values are used directly. Borradaile (2003) centres $P_j$ on the
logarithm of the arithmetic mean instead, which gives a different number.

## Statistics of a site

Tensors are normalised by their mean before averaging.

- **Linear perturbation** (Jelínek 1978, after Hext 1963): mean tensor, confidence
  intervals of the eigenvalues and ellipses of the principal axes, and a test of
  isotropy. It assumes small, normally distributed errors.
- **Bootstrap** (Constable and Tauxe 1990): resamples the tensors and collects the
  eigenvectors and eigenvalues of each mean. No normality assumption, but for few
  specimens the percentile regions cover the true axis less often than their level.
  The histograms of eigenvalues show the shape class: well separated eigenvalues
  mean a triaxial fabric, two overlapping ones a prolate or oblate one.
- **One specimen**: the standard error of the instrument can be propagated by
  adding normal noise to the six tensor components.
- **Comparing sites** (`compare()`): Hotelling's $T^2$ of the difference of the
  five deviatoric components with a pooled covariance, or a permutation test.

## Grain models

For uniaxial grains with transverse susceptibility $K$ and anisotropy
$\Delta=K_\mathrm{axis}-K_\mathrm{transverse}$, the rock tensor is

$$\mathbf k=K\mathbf I+\Delta\mathbf T,$$

where $\mathbf T$ is the orientation tensor of the grain axes ($\Delta>0$ prolate,
$\Delta<0$ oblate).

A rigid non-interacting grain turns in a homogeneous flow like a material line
carried by the pseudo-velocity-gradient $K_g\mathbf E+\mathbf W$ (Willis 1977),
with $\mathbf E$ and $\mathbf W$ the rate of deformation and the spin. For
spheroids of axial ratio $r$ Jeffery's (1922) coefficient is
$K_g=\pm(r^2-1)/(r^2+1)$: a needle ($K_g=1$) is a passive line, a sphere
($K_g=0$) only rotates with the spin. Starting from uniformly oriented grains, the
density after the pseudo-displacement $\mathbf D_W$ is March's (1932), an angular
central Gaussian distribution (`ACG.from_displacement`).

With growing strain the lineation of the fabric can **switch** direction, earlier
for shorter grains (Ježek 2026). `jeffery_evolution` integrates rigid ellipsoids
with three different semi-axes, which do not return to their orientation after a
fixed strain.

For a rock with one kind of uniaxial grain of known anisotropy, the AMS ellipsoid
converts into the orientation tensor of the grains (Hrouda and Schulmann 1990).
The method is not for magnetite, whose grains are triaxial.

## References

- Borradaile, G.J. (2003). *Statistics of Earth Science Data*. Springer.
- Constable, C., Tauxe, L. (1990). *Journal of Geophysical Research* 95, 8383–8395.
- Hext, G.R. (1963). *Biometrika* 50, 353–373.
- Hrouda, F., Schulmann, K. (1990). *Physics of the Earth and Planetary Interiors*
  63, 71–77.
- Jeffery, G.B. (1922). *Proceedings of the Royal Society of London A* 102, 161–179.
- Jelínek, V. (1978). *Studia Geophysica et Geodaetica* 22, 50–62.
- Jelínek, V. (1981). *Tectonophysics* 79, T63–T67.
- Ježek, J. (2026). *Studia Geophysica et Geodaetica* 70, 5.
- March, A. (1932). *Zeitschrift für Kristallographie* 81, 285–297.
- Willis, D.G. (1977). *Geological Society of America Bulletin* 88, 883–894.
