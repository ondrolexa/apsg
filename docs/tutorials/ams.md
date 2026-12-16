# Anisotropy of magnetic susceptibility

**You will learn** to work with AMS specimens and sites, rotate them, run group statistics, read instrument files and model magnetic fabrics.

!!! info "Background"
    The parameters, statistics and grain models: [Theory → AMS](../theory/ams.md).

`apsg.ams` handles anisotropy of magnetic susceptibility (AMS). It is not imported by
`from apsg import *`, so we import it separately.

The tutorial has two parts:

1. **Data and statistics**: specimens and sites with core orientation and bedding, coordinate systems, parameters of Jelinek (1981), the mean tensor of a site with the confidence regions of its axes (Jelinek, 1978) and tables.
2. **Grain models**: how a population of grains turns in a flow and what susceptibility tensor it gives, the March/Willis model of preferred orientation (Willis, 1977; Jezek and Hrouda, 2002).

```python
import io

import matplotlib.pyplot as plt
import numpy as np

from apsg import *
from apsg import data
from apsg.ams import *
```

## The data

The examples use an **artificial** data set, `ams_two_sites`: 26 specimens of two sites, made with the grain models of the second part. Site `AM1` has oblate (flattened) paramagnetic grains in flattening strain, site `AM2` has prolate magnetite grains in a transpression. Every specimen has its core orientation (azimuth and hade) and the bedding of the site, the way they would come from an AGICO Kappabridge file and field notes. `data.load` gives a dictionary of `AMSSite` objects.

```python
sites = data.load('ams_two_sites')
sites
```

<!-- output -->
``` { .text .output }
{'AM1': AMSSite AM1: 14 specimens, 'AM2': AMSSite AM2: 12 specimens}
```
<!-- /output -->

## Specimens

An `AMSSpecimen` holds a susceptibility tensor in core coordinates, the bulk
susceptibility `bulk`, the standard error, the core orientation and the bedding.
`params()` gives the [Jelínek parameters](../theory/ams.md#parameters-jelinek-1981).

```python
s = sites['AM2']['AM2-1']
print(s)
s.params()
```

<!-- output -->
``` { .text .output }
AMSSpecimen AM2-1: k_mean = 0.02206
{'k_mean': 0.02206143, 'L': 1.1184590426400387, 'F': 1.009956442536023, 'P': 1.1295949158269794, 'Pj': 1.1449418977844472, 'T': -0.8373990159540211, 'U': -0.8463451675941407}
```
<!-- /output -->

The tensor is rotated to other coordinate systems by `tensor_in()` and `ellipsoid()`: `'specimen'` (the core), `'geographic'` (x north, y east, z down) and `'tectonic'` (geographic, with the bedding restored to horizontal). The orientation of the core uses the convention of the paleomagnetic module (`azimuth` and `hade` of the core axis); the bedding is given as dip direction and dip.

```python
for coords in ('specimen', 'geographic', 'tectonic'):
    k = s.ellipsoid(coords).eigenlins()
    print(f'{coords:10}', ', '.join(str(lin) for lin in k))
```

<!-- output -->
``` { .text .output }
specimen   L:313/21, L:127/69, L:222/2
geographic L:262/9, L:24/73, L:170/14
tectonic   L:81/0, L:179/87, L:351/3
```
<!-- /output -->

## Sites

An `AMSSite` is a list of specimens. `table()` gives the parameters of every specimen with the directions of the principal axes in the chosen coordinates, as a `DataFrame`.

```python
am1, am2 = sites['AM1'], sites['AM2']
am2.table('tectonic').round(3).head()
```

<!-- output -->
``` { .text .output }
    name  k_mean      L      F      P     Pj  ...   k1_azi  k1_inc   k2_azi  k2_inc   k3_azi  \
0  AM2-1   0.022  1.118  1.010  1.130  1.145  ...   80.549   0.470  179.130  86.853  350.523
1  AM2-2   0.024  1.094  1.011  1.106  1.117  ...   82.135   0.654  348.160  80.645  172.243
2  AM2-3   0.022  1.111  1.008  1.120  1.134  ...   81.337   2.718  285.780  87.015  171.395
3  AM2-4   0.025  1.098  1.011  1.110  1.121  ...   84.100   4.825  223.662  83.671  353.754
4  AM2-5   0.025  1.103  1.015  1.119  1.131  ...  257.706   0.045  167.460  79.702  347.714

   k3_inc
0   3.111
1   9.331
2   1.233
3   4.086
4  10.297

[5 rows x 14 columns]
```
<!-- /output -->

`tensors()` returns the normalised tensors (each divided by its mean) as an `EllipsoidSet`, which is what the statistics and plots of APSG work with. `AMSStereoPlot` shows the principal axes of the specimens (squares $k_1$, triangles $k_2$, circles $k_3$) in geographic and in tectonic coordinates, the latter with the bedding restored to horizontal. The foliation pole $k_3$ of the oblate site would be vertical there; the prolate site `AM2` has a horizontal lineation.

```python
AMSStereoPlot(am2, coords='both', ellipses=None).show()
```

<!-- output -->

![AM2](../images/tutorials/ams-1.png)
<!-- /output -->

### Mean tensor and confidence regions

`mean()` gives the mean of the normalised tensors with confidence intervals of its
eigenvalues and ellipses of its axes ([Jelínek 1978](../theory/ams.md#statistics-of-a-site)).
`StereoNet.confidence()` draws the same regions, and `anisotropy_test` tests isotropy.

```python
m = am2.mean('tectonic')
m['eigenvalues'], m['shape'], m['anisotropy_test']
```

<!-- output -->
``` { .text .output }
(array([1.06995463, 0.96987619, 0.96016918]), {'L': 1.1031868226202874, 'F': 1.0101096826223985, 'P': 1.1143396912701908, 'Pj': 1.127075646688326, 'T': -0.8141745145970875, 'U': -0.8231640734710607}, TestResult(Jelinek anisotropy: statistic=2793, p_value=2.922e-08))
```
<!-- /output -->

```python
es = am2.tensors('tectonic')
AMSStereoPlot(am2).show()
```

<!-- output -->

![AM2](../images/tutorials/ams-2.png)
<!-- /output -->

### Bootstrap

`bootstrap()` resamples the specimens instead, without assuming normal errors, and
returns the bootstrapped eigenvalues and eigenvectors, the 95 % regions of the axes
and intervals of $P_j$ and $T$.

```python
boot = am2.bootstrap('tectonic', n_resamples=2000, rng=1)
print(boot)
print(boot.intervals.round(4))
boot.parameter_intervals()['Pj'], boot.parameter_intervals()['T']
```

<!-- output -->
``` { .text .output }
TensorBootstrap(n=12, n_resamples=2000, level=0.95)
[[1.0647 1.0749]
 [0.967  0.9728]
 [0.9579 0.9628]]
((np.float64(1.1172299084992194), np.float64(1.1363591615565272)), (np.float64(-0.8484128702609023), np.float64(-0.7754990703721434)))
```
<!-- /output -->

`AMSStereoPlot(ellipses='bootstrap')` draws the specimen axes with the bootstrap regions of the mean tensor (`StereoNet.confidence(method='bootstrap_tensor')`). The eigenvalues of `AM2` are well separated, so the regions are close to the linearised ones.

```python
AMSStereoPlot(am2, ellipses='bootstrap', n=2000).show()
```

<!-- output -->

![AM2](../images/tutorials/ams-3.png)
<!-- /output -->

`BootstrapPlot` shows the bootstrapped axes with their regions and histograms of the
eigenvalues:

```python
BootstrapPlot(am2, n=2000, rng=1).show()
```

<!-- output -->

![Bootstrap AM2](../images/tutorials/ams-4.png)
<!-- /output -->

The bootstrap also gives the uncertainty of **one specimen** from the standard error of the instrument (`std_error`): normal noise is added to the six tensor components and the simulated tensors are normalised and rotated to the chosen coordinates.

```python
spec_boot = am2['AM2-1'].bootstrap('tectonic', rng=2)
[tuple(round(g, 2) for g in e['gamma']) for e in spec_boot.ellipses]
```

<!-- output -->
``` { .text .output }
[(1.69, 1.33), (22.74, 1.71), (22.74, 1.32)]
```
<!-- /output -->

### Comparing sites

`compare()` tests whether two sites have the same mean tensor, with
`method='hotelling'` or `'permutation'`. `AM1` and `AM2` differ, two halves of one site
do not:

```python
print(am1.compare(am2, 'tectonic'))
print(am1.compare(am2, 'tectonic', method='permutation', rng=0))
AMSSite(am2[::2]).compare(AMSSite(am2[1::2]), 'tectonic')
```

<!-- output -->
``` { .text .output }
TestResult(Jelinek two-sample tensor: statistic=2715, p_value=7.465e-20)
TestResult(Jelinek two-sample tensor (permutation): statistic=2715, p_value=0.0004998)
TestResult(Jelinek two-sample tensor: statistic=17.75, p_value=0.192)
```
<!-- /output -->

### Shape and degree of anisotropy

The two sites differ in the type of fabric. `PjTPlot` is the Jelinek diagram of the corrected degree $P_j$ against the shape $T$ of every specimen, one colour per site: `AM1` is oblate (foliated), `AM2` is prolate (lineated). `PTPlot` uses $P = k_1/k_3$ instead.

```python
PjTPlot(sites, coords='tectonic', mean=True).show()
```

<!-- output -->

![Figure 5](../images/tutorials/ams-5.png)
<!-- /output -->

`LFPlot` is the Flinn-type diagram of the lineation $L = k_1/k_2$ against the foliation $F = k_2/k_3$, with the line $L = F$ separating prolate from oblate fabrics.

```python
LFPlot(sites, coords='tectonic').show()
```

<!-- output -->

![Figure 6](../images/tutorials/ams-6.png)
<!-- /output -->

### Reading and writing tables

`to_csv()` writes a site as one table, the columns are the six independent components of the tensor in the order of AGICO files (`k11 k22 k33 k12 k23 k13`), the bulk susceptibility, the orientation of the core and the bedding. `read_csv()` and `from_dataframe()` read such tables, with several sites distinguished by the column `site`, and accept the usual alternative column names (`specimen`, `km`, `sigma`, `dip_direction`, ...). Other columns are kept in `meta`.

```python
print(am1.to_csv()[:450])
back = read_csv(io.StringIO(am1.to_csv()))
back
```

<!-- output -->
``` { .text .output }
site,name,k11,k22,k33,k12,k23,k13,bulk,std_error,azimuth,hade,dip_direction,dip,frame
AM1,AM1-1,0.988471,1.011507,1.000022,-0.009903,0.00644,0.021605,0.00014747,0.0015,97.7,18.2,130.0,35.0,specimen
AM1,AM1-2,1.011303,1.006035,0.982662,0.001014,0.017685,-0.005461,0.00017013,0.0015,1.5,20.6,130.0,35.0,specimen
AM1,AM1-3,1.009389,1.003247,0.987363,-0.00355,0.01828,0.0041,0.00013352,0.0015,19.2,25.9,130.0,35.0,specimen
AM1,AM1-4,1.010781,1.002556,0.9
{'AM1': AMSSite AM1: 14 specimens}
```
<!-- /output -->

### Reading instrument files

Reports of the SUFAR program and tables exported by Anisoft are read by `read_ams()`. A report (`.asc`) holds one page per specimen with the core orientation, the mean susceptibility, the standard errors and the normed tensor in specimen coordinates; a table (`.txt`) has the tensors in geographic coordinates, or, in the shortest export, only the principal directions and the ratios $L$ and $F$, from which the tensor is rebuilt. Binary `.ams` files have to be exported to text in Anisoft first. `AMSSite.split()` groups the specimens of one table into sites by their names, for example `GC13_4` into site `GC13`.

<!-- no-exec -->
```python
site = read_ams('HK10C.ASC')
sites = read_ams('M162-AMS.txt', site=lambda name: name.split('_')[0])
```

## Grain models

The susceptibility of a rock is the average of that of its grains; for uniaxial grains
$\mathbf k=K\mathbf I+\Delta\mathbf T$ ([grain models](../theory/ams.md#grain-models)).
`ams_from_orientation()` evaluates it for an orientation tensor, a distribution or a set
of axes, `ams_from_grains()` for a mixture of populations.

$$ \mathbf{k} = K\,\mathbf{I} + \Delta\,\mathbf{T}, $$

where $\mathbf{T}$ is the orientation tensor of the grain axes (trace 1). $\Delta > 0$ for prolate and $\Delta < 0$ for oblate grains. `ams_from_orientation()` evaluates this for an orientation tensor, a distribution or a set of axes, `ams_from_grains()` for a mixture of several populations.

The shape of a grain controls how it turns in a flow. `grain_K()` gives the kinematic
coefficient of a spheroid, from 1 for a needle to -1 for a plate:

```python
for kind, ratio in (('prolate', 1.5), ('prolate', 3), ('prolate', 10), ('oblate', 3), ('cylinder', 3 * np.sqrt(3))):
    print(f'{kind:9} {ratio:5.2f}  K = {grain_K(kind, ratio):6.3f}')
```

<!-- output -->
``` { .text .output }
prolate    1.50  K =  0.385
prolate    3.00  K =  0.800
prolate   10.00  K =  0.980
oblate     3.00  K = -0.800
cylinder   5.20  K =  0.800
```
<!-- /output -->

A needle ($K = 1$) is a passive line and follows the deformation, a sphere ($K = 0$) only rotates with the spin, and a plate has $K = -1$. The shape-controlled anisotropy of a grain follows from its intrinsic susceptibility and the demagnetising factors (`osborn_factors()`), for example magnetite with $k = 16.6$ SI:

```python
print(osborn_factors(1.2))
grain_anisotropy(16.6, 1.2)
```

<!-- output -->
``` { .text .output }
(np.float64(0.2861275724067227), np.float64(0.3569362137966387), np.float64(0.3569362137966387))
np.float64(1.204431505684816)
```
<!-- /output -->

### Fabric of grains in a flow

`VelocityGradient3.pseudo()` builds the pseudo-velocity-gradient of a grain and
`defgrad()` integrates it. `ACG.from_displacement()` then gives the distribution of the
grain axes (`kind='poles'` for the poles of plates), with an exact `ortensor()`.

As an example take a transpression: simple shear with shortening across the shear zone and extension along the vertical. We follow prolate grains of axial ratio 3 and make their AMS tensor with $K = 0.9$ and $\Delta = 0.3$.

```python
alpha = np.radians(10)
L = velgrad([[0, 1, 0], [0, -np.tan(alpha), 0], [0, 0, np.tan(alpha)]])
K = grain_K('prolate', 3)
Lg = L.pseudo(K)

for gamma in (1, 3, 6):
    D = Lg.defgrad(gamma)
    fabric = ACG.from_displacement(D)
    k = ams_from_orientation(fabric, K=0.9, delta=0.3)
    print(f'gamma = {gamma}: grain lineation {fabric.axes[0]}, AMS k1 {k.eigenlins()[0]}, T = {k.T:.2f}')
```

<!-- output -->
``` { .text .output }
gamma = 1: grain lineation L:206/0, AMS k1 L:206/0, T = 0.43
gamma = 3: grain lineation L:188/0, AMS k1 L:188/0, T = 0.45
gamma = 6: grain lineation L:0/90, AMS k1 L:0/90, T = 0.73
```
<!-- /output -->

The grains first align with the flow direction and, with growing strain, the extension in the vertical takes over: the lineation of the grain fabric (and the AMS) **switches** from horizontal to vertical. The switch comes earlier for shorter grains, because they turn faster in the shear (Jezek, 2026).

```python
gamma = np.linspace(0.05, 12, 240)
fig, ax = plt.subplots(figsize=(6, 3.6), layout='constrained')
for r in (1.5, 3, 10):
    Lr = L.pseudo(grain_K('prolate', r))
    plunge = [abs(ACG.from_displacement(Lr.defgrad(g)).axes[0].geo[1]) for g in gamma]
    ax.plot(gamma, plunge, label=f'r = {r}')
ax.set_xlabel('shear strain $\\gamma$')
ax.set_ylabel('plunge of the grain lineation')
ax.axhline(45, color='gray', lw=0.5)
ax.legend();
```

<!-- output -->

![Figure 7](../images/tutorials/ams-7.png)
<!-- /output -->

The distribution can also be sampled (`rvs()`), plotted with `StereoNet.density()` and, for real data, fitted (`linset.fit('acg')`), which estimates the scatter matrix of the pseudo-strain from measured axes.

```python
fabric = ACG.from_displacement(Lg.defgrad(3))
axes = fabric.rvs(500, rng=np.random.default_rng(1))
net = StereoNet(title='grain axes, gamma = 3')
net.contour(axes)
net.point(axes, alpha=0.3)
net.show()
```

<!-- output -->

![grain axes, gamma = 3](../images/tutorials/ams-8.png)
<!-- /output -->

### Flow models

`AMSModel` wraps this into a model of a rock: grain populations (`GrainPopulation`, with the shape, the susceptibilities and a weight) carried by a flow. `evolve()` gives the AMS at the chosen times as an `AMSEvolution`, with the table of the parameters and the orientation of $k_1$, and `switch()` finds the strain at which the lineation switches. `ModelPlot` shows the evolution of $P_j$, $T$ and the plunges.

```python
times = np.linspace(0, 12, 241)
models = {f'r = {r}': AMSModel(L, GrainPopulation('prolate', r)).evolve(times) for r in (1.5, 3, 10)}
print({name: ev.switch() for name, ev in models.items()})
ModelPlot(models, xlabel='shear strain').show()
```

<!-- output -->
``` { .text .output }
{'r = 1.5': 3.95, 'r = 3': 5.4, 'r = 10': 7.95}
```

![Figure 9](../images/tutorials/ams-9.png)
<!-- /output -->

The shape of grains in the flow also decides the type of the fabric: the same flow with oblate grains gives a foliation. Populations can be mixed, with their weights.

```python
mix = AMSModel(L, [GrainPopulation('prolate', 3, delta=0.2), GrainPopulation('oblate', 4, delta=-0.1, weight=0.5)])
mix.evolve(times).table().iloc[[40, 120, 240]].round(3)
```

<!-- output -->
``` { .text .output }
     time      L      F      P     Pj      T      U   k1_azi  k1_inc   k3_azi  k3_inc
40    2.0  1.013  1.029  1.042  1.044  0.397  0.389  195.455    -0.0  285.455     0.0
120   6.0  1.010  1.042  1.052  1.055  0.622  0.614    0.000    90.0  259.615    -0.0
240  12.0  1.074  1.011  1.086  1.094 -0.729 -0.739    0.000    90.0  302.890     0.0
```
<!-- /output -->

### Jeffery orbits

The model above treats spheroids. `jeffery_evolution()` integrates the rotation of rigid ellipsoids with **three different semi-axes** in the flow, after Jeffery (1922), for a sample of grains with random initial orientations. For a spheroid it gives the same fabric as the model above, up to the sampling error; a triaxial grain does not return to its orientation after a fixed strain, so its fabric differs from the spheroids' in the details.

```python
jeff = jeffery_evolution(L, [3, 1, 1], [1.3, 1, 1], times, n=600, rng=1)
tri = jeffery_evolution(L, [3, 2, 1], [1.3, 1.1, 1.0], times, n=600, rng=1)
ModelPlot({'spheroid': jeff, 'triaxial': tri}, xlabel='shear strain').show()
```

<!-- output -->

![Figure 10](../images/tutorials/ams-10.png)
<!-- /output -->

### From the AMS ellipsoid to the grain orientation

For one kind of uniaxial grain of known anisotropy, the AMS ellipsoid converts into the
orientation tensor of the grains (Hrouda and Schulmann 1990):

```python
k = ams_from_orientation(ACG.from_displacement(Lg.defgrad(3)), K=0.9, delta=0.3)
O = orientation_tensor_from_ams(k, Pc=1.2 / 0.9, kind='prolate')
O.eigenvalues(), ACG.from_displacement(Lg.defgrad(3)).ortensor().eigenvalues()
```

<!-- output -->
``` { .text .output }
(array([0.54797162, 0.40387259, 0.04815579]), array([0.54797162, 0.40387259, 0.04815579]))
```
<!-- /output -->

**Next:** [Configuration and more](configuration-and-more.md).
