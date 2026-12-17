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

## Slip and dilation tendency

With fluid pressure $p_f$ the effective stress is $\boldsymbol\sigma-p_f\mathbf I$
(compression positive), `Stress3.effective()`. On a plane with effective normal
stress $\sigma_n'$ and shear stress $\tau$:

$$T_s=\frac{\tau}{\sigma_n'}\quad(\text{Morris et al. 1996}),\qquad
T_d=\frac{\sigma_1'-\sigma_n'}{\sigma_1'-\sigma_3'}\quad(\text{Ferrill et al. 1999}).$$

`slip_tendency()` is the ratio of shear to normal stress, which a Coulomb
criterion compares with the friction coefficient: planes with the highest $T_s$
slip first. It is defined for planes in compression only; for a plane in tension
(or with zero normal stress) friction does not hold it and the method returns
`nan`. `dilation_tendency()` runs from 0 for a plane carrying $\sigma_1$ to 1 for
a plane carrying $\sigma_3$, and measures how favourably a plane opens. It is
`nan` when $\sigma_1=\sigma_3$. Both are properties of the stress and the plane
only; they need absolute magnitudes, which fault-slip inversion cannot give.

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

## Stress inversion

`FaultSet.stress_inversion()` finds the reduced tensor that best explains a set of
faults under the Wallace–Bott hypothesis. A fault has a unit normal $\mathbf n$
and a unit slip vector $\mathbf s$ (the sense of slip is the sign of $\mathbf s$).
The unknowns are the three orientation angles of the principal axes and $R$: four
numbers, since magnitude and mean stress are lost (see above). The result is
returned as a deviatoric `Stress3`; the magnitudes only fix a scale.

**Michael (1984)**, `method="michael"` (default). For a deviatoric tensor the
predicted shear is $\boldsymbol\sigma\mathbf n-(\mathbf n\cdot\boldsymbol\sigma\mathbf n)\mathbf n$,
linear in the five independent components. Michael sets it equal to $\mathbf s$
itself, three equations per fault, and solves the system by least squares. This
assumes the **same shear magnitude on every fault**, which is not true in general
(the shear stress varies with the plane), so the result is biased for faults of
widely differing orientation. It is fast, and needs a system of rank 5, which
means at least three faults of sufficiently different orientation.

**Angelier (1984)**, `method="angelier"`. The function to minimize is the sum over
faults of $\sin^2(\alpha_i/2)$, where $\alpha_i$ is the angle between the observed
slip $\mathbf s_i$ and the *direction* of the predicted shear
$\hat{\boldsymbol\tau}_i$. Because $|\hat{\boldsymbol\tau}_i-\mathbf s_i|^2=4\sin^2(\alpha_i/2)$,
this is a least-squares problem in unit vectors, and it makes no assumption on
shear magnitudes. It uses the sense of slip: a fault slipping the wrong way costs
more than one slipping at a right angle. The misfit has several local minima, so
APSG evaluates it on 1000 uniformly distributed orientations times ten values of
$R$ (seeded, so the same data always give the same answer), refines the twelve best
candidates by bounded least squares (the stress ratio stays within $[0,1]$) and
keeps the best. At least four distinct faults are needed: the pair $(\mathbf n,\mathbf s)$
is unchanged when both are reversed, so repeated faults count once. It is slower
(about a second for ten faults).

| | Michael | Angelier |
|---|---|---|
| solution | linear least squares | grid search and refinement |
| shear magnitude | assumed equal | not assumed |
| speed | instant | about a second |
| use | first look, many bootstrap samples | final answer, strongly varying orientations |

**Conditioning.** Fault normals that cluster in a narrow range, or a near
conjugate set, constrain the tensor poorly: the condition number of Michael's
system is about 2–3 for ten or more randomly oriented faults and above 10 when the
normals cluster within a few degrees. APSG warns above 10 (using that system for
both methods) and raises `ValueError` when the data cannot determine a tensor.

**Checking the result.** `FaultSet.angular_misfit()` gives, per fault, the angle in
degrees between observed slip and predicted shear direction. A mean of a few
degrees to about 10° is typical for good data; large values for individual faults
point to a different phase of deformation or a misread slip sense. Data with a
mean misfit of tens of degrees are not explained by one stress: separate the faults
before inverting, and do not read the result as a tensor.

**Bootstrap.** `bootstrap=True` inverts $n$ resamples of the faults and returns a
`Stress3Set`; its spread (axes in a stereonet, $R$ as a histogram) shows how well
the data constrain the answer. Resamples that cannot determine a tensor, such as
those with too few different faults, are drawn again.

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
- Angelier, J. (1984). Tectonic analysis of fault slip data sets. *Journal of
  Geophysical Research* 89(B7), 5835–5848.
- Bott, M.H.P. (1959). The mechanics of oblique slip faulting. *Geological
  Magazine* 96, 109–117.
- Ferrill, D.A., Winterle, J., Wittmeyer, G., Sims, D., Colton, S., Armstrong, A.,
  Morris, A.P. (1999). Stressed rock strains groundwater at Yucca Mountain, Nevada.
  *GSA Today* 9(5), 1–8.
- Michael, A.J. (1984). Determination of stress from slip data: faults and folds.
  *Journal of Geophysical Research* 89(B13), 11517–11526.
- Morris, A., Ferrill, D.A., Henderson, D.B. (1996). Slip-tendency analysis and fault
  reactivation. *Geology* 24, 275–278.
- Wallace, R.E. (1951). Geometry of shearing stress and relation to faulting.
  *Journal of Geology* 59, 118–130.
- Twiss, R.J., Unruh, J.R. (1998). Analysis of fault slip inversions. *Journal of
  Geophysical Research* 103, 12205–12222.
