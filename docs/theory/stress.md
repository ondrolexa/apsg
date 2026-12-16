# Stress and fault slip

## Traction and stress

The traction $\mathbf t$ on a plane with unit normal $\mathbf n$ follows from the
Cauchy stress tensor, $\mathbf t=\boldsymbol\sigma\,\mathbf n$. The tensor is
symmetric, so it has three real principal stresses on orthogonal axes.

## Sign convention

APSG stores stress in the mechanical convention (tension positive) and reads and
prints it according to `apsg_conf.stress_convention`; the default is the
geological one, **compression positive**, so that
$\sigma_1\ge\sigma_2\ge\sigma_3$ with $\sigma_1$ the most compressive
(`sigma1dir`). `Stress3.cauchy()` always returns the physical, tension-positive
traction.

The stress splits into the mean stress $\sigma_m=\mathrm{tr}\,\boldsymbol\sigma/3$
and the deviator. Mean stress changes volume; the deviator changes shape.

## Stress on a plane and the Mohr circle

`normal_stress()` and `shear_stress()` give the components of $\mathbf t$ on a
plane. In the $\sigma_1$–$\sigma_3$ plane, with $\theta$ the angle between the
plane normal and $\sigma_1$,

$$\sigma_n=\frac{\sigma_1+\sigma_3}2+\frac{\sigma_1-\sigma_3}2\cos2\theta,\qquad
\tau=\frac{\sigma_1-\sigma_3}2\sin2\theta.$$

`slip_tendency()` is $\tau/\sigma_n$ (with fluid pressure $p_f$, the effective
normal stress); it is `nan` for a plane in tension. `dilation_tendency()` measures
how favourably a plane opens.

## Stress regimes

Because the Earth's surface carries no shear stress, one principal stress is
close to vertical. Anderson's (1951) classes are:

| Regime | Vertical stress | Faults |
|---|---|---|
| normal | $\sigma_1$ | dip about 60° |
| strike-slip | $\sigma_2$ | near vertical |
| thrust | $\sigma_3$ | dip about 30° |

This holds for newly formed faults in isotropic rock. Most faulting reactivates
older surfaces, where the slip direction, not the fault attitude, carries the
information.

## Slip from stress and stress from slip

The **Wallace–Bott hypothesis** (Wallace 1951; Bott 1959) says slip occurs in the
direction of the largest resolved shear stress. `Stress3.fault(n)` predicts it for
any plane.

Slip directions are unchanged by $\boldsymbol\sigma\to a\boldsymbol\sigma+b\mathbf I$
($a>0$). Fault-slip data therefore give only a **reduced** tensor: the three axis
directions and the stress ratio

$$R=\frac{\sigma_2-\sigma_3}{\sigma_1-\sigma_3}\in[0,1]$$

(`stress_ratio`, `stress.from_ratio`; the same as Bishop's $\phi$). $R=0$ is
uniaxial compression, $R=1$ uniaxial extension. Other conventions exist, so check
which one a paper uses.

The hypothesis is an approximation: it assumes one homogeneous stress and
non-interacting faults, and slip data alone cannot separate stress from strain
rate. Treat a result from a few faults, or a mixture of phases, with caution.

## Graphical analysis

| Tool | Method | Note |
|---|---|---|
| `Fault.p`, `.t` | P and T axes at 45° to the slip vector in the movement plane | these are strain-rate axes, not necessarily σ1 and σ3 |
| `StereoNet.dihedra()` | right dihedra (Angelier and Mechler 1977) | overlapping quadrants narrow the range of σ1 and σ3 |
| `StereoNet.hoeppner()` | tangent-lineation (Hoeppner) plot | arrows at fault poles show movement |
| `StereoNet.beachball()` | nodal planes of a stress tensor | through σ2 at 45° to σ1 and σ3 |

## References

- Anderson, E.M. (1951). *The Dynamics of Faulting*. Oliver and Boyd.
- Angelier, J., Mechler, P. (1977). Sur une méthode graphique de recherche des
  contraintes principales. *Bulletin de la Société Géologique de France* 19,
  1309–1318.
- Bott, M.H.P. (1959). The mechanics of oblique slip faulting. *Geological
  Magazine* 96, 109–117.
- Wallace, R.E. (1951). Geometry of shearing stress and relation to faulting.
  *Journal of Geology* 59, 118–130.
- Twiss, R.J., Unruh, J.R. (1998). Analysis of fault slip inversions. *Journal of
  Geophysical Research* 103, 12205–12222.
