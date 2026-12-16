# Configuration and more

**You will learn** to change settings, combine operators, invert fault slip for stress and cluster orientation data.

!!! info "Background"
    [Design → Plotting and configuration](../design/plotting.md) and
    [Theory → Stress and fault slip](../theory/stress.md).

## Settings
 The `apsg_conf` dictionary allows you to modify **APSG** settings.

```python
import numpy as np
from apsg import *
apsg_conf.figsize = (9, 7)
```

Some fun with cones...

```python
l1 = lin(110, 40)
l2 = lin(250, 40)
m = l1.slerp(l2, 0.5)
p = lin(l1.cross(l2))
```

```python
s = StereoNet()
```

```python
for t in np.linspace(1e-10, 1, 8):
    R = rotation.from_vectors_axis(l1, l2, m.slerp(p, t))
    a, ang = R.axisangle()
    s.cone(cone(a, l1, ang))
```

```python
for a in np.linspace(10,25,4):
    s.cone(cone(lin(315, 30), a), cone(lin(45, 30), a))
```

```python
s.show()
```

<!-- output -->

![Figure 1](../images/tutorials/configuration-and-more-1.png)
<!-- /output -->

## Operators, pairs and stress

Double cross products are allowed but not easy to understand.

For example ``p**l**p`` is interpreted as ``p**(l**p)``: a) ``l**p`` is plane defined by ``l`` and ``p`` normal b) intersection of this plane and ``p`` is calculated

```python
p = fol(250,40)
l = lin(160,25)
s = StereoNet()
s.great_circle(p, label='p')
s.point(p, label='p')
s.point(l, label='l')
s.great_circle(l**p, label='l**p')
s.point(p**l, label='p**l')
s.great_circle(l**p**l, label='l**p**l')
s.point(p**l**p, label='p**l**p')
s.show()
```

<!-- output -->

![Figure 2](../images/tutorials/configuration-and-more-2.png)
<!-- /output -->

``Pair`` class could be used to correct measurements of planar linear features which should spatially overlap

```python
pl = pair(250, 40, 160, 25)
pl.misfit
```

<!-- output -->
``` { .text .output }
18.889520432245405
```
<!-- /output -->

```python
s = StereoNet()
s.great_circle(fol(250, 40), color='b', label='Original')
s.point(lin(160, 25), color='b', label='Original')
s.great_circle(pl.fol, color='g', label='Corrected')
s.point(pl.lin, color='g', label='Corrected')
s.show()
```

<!-- output -->

![Figure 3](../images/tutorials/configuration-and-more-3.png)
<!-- /output -->

``StereoNet`` has a method ``arrow`` to draw arrow. Here is example of Hoeppner plot for variable fault orientation within given stress field

```python
R = rotation.from_pair(pair(180, 45, 240, 27))
S = stress([[8, 0, 0],[0, 5, 0],[0, 0, 1]]).transform(R)
d = vecset.uniform_gss(n=600)
d = d[~d.is_upper()]
s = StereoNet()
s.great_circle(*S.eigenfols(), lw=2)
s.point(S.sigma1dir, ms=10, color='red', label='Sig1')
s.point(S.sigma2dir, ms=10, color='k', label='Sig2')
s.point(S.sigma3dir, ms=10, color='green', label='Sig3')
for n in d:
    f = S.fault(n)
    if f.sense == 1:
        s.arrow(f.fvec, f.lvec, sense=f.sense, color='coral')
    else:
        s.arrow(f.fvec, f.lvec, sense=f.sense, color='skyblue')
s.show()
```

<!-- output -->

![Figure 4](../images/tutorials/configuration-and-more-4.png)
<!-- /output -->

The synthetic faults above can be inverted to estimate the stress that produced them,
with `stress_inversion` (Michael 1984). Slip data give only a
[reduced tensor](../theory/stress.md#slip-from-stress-and-stress-from-slip), so compare
the stress ratio `stress_ratio` rather than the tensor components. Michael's method
assumes the same shear stress on every fault; `method="angelier"` minimises the angular
misfit instead:

```python
fs = faultset([S.fault(n) for n in d])
sigma = fs.stress_inversion()
print(f"True stress ratio: {S.stress_ratio:.3f}")
print(f"Inverted stress ratio: {sigma.stress_ratio:.3f}")
sigma = fs.stress_inversion(method="angelier")
print(f"Angelier's misfit criterion: {sigma.stress_ratio:.3f}")
```

<!-- output -->
``` { .text .output }
True stress ratio: 0.571
Inverted stress ratio: 0.549
Angelier's misfit criterion: 0.571
```
<!-- /output -->

```python
s = StereoNet()
s.point(S.sigma1dir, ms=10, color='red', label=r'Original $\sigma_1$')
s.point(S.sigma2dir, ms=10, color='k', label=r'Original $\sigma_2$')
s.point(S.sigma3dir, ms=10, color='green', label=r'Original $\sigma_3$')
s.point(sigma.sigma1dir, marker="s", mec="w", color='red', label=r'Inverted $\sigma_1$')
s.point(sigma.sigma2dir, marker="s", mec="w", color='k', label=r'Inverted $\sigma_2$')
s.point(sigma.sigma3dir, marker="s", mec="w", color='green', label=r'Inverted $\sigma_3$')
s.show()
```

<!-- output -->

![Figure 5](../images/tutorials/configuration-and-more-5.png)
<!-- /output -->

For 2D problems, `stress2set` provides the same convenience shortcuts as `stressset` (its 3D counterpart used above):

```python
s1 = stress2.from_comp(xx=5, yy=1)
s2 = stress2.from_comp(xx=3, yy=2, xy=0.5)
ss = stress2set([s1, s2], name='field')
print(f"Mean stresses: {ss.mean_stress}")
print(f"Principal stresses: {ss.sigma1} {ss.sigma2}")
print(f"Maximum principal stress directions: {ss.sigma1dir.data}")
```

<!-- output -->
``` { .text .output }
Mean stresses: [3.  2.5]
Principal stresses: [5.         3.20710678] [1.         1.79289322]
Maximum principal stress directions: (Vector2(1, 0), Vector2(-0.924, -0.383))
```
<!-- /output -->

## ClusterSet class
``ClusterSet`` class provides access to **scipy** hierarchical clustering. Distance matrix is calculated as mutual angles of features within FeatureSet keeping axial and/or vectorial nature in mind. ``ClusterSet.elbow()`` method allows to explore explained variance versus number of clusters relation. Actual clustering is done by ``ClusterSet.cluster()`` method, using distance or maxclust criterion. The use of ``ClusterSet`` is explained in the following example. We generate some data and plot dendrogram:

```python
g1 = linset.random_fisher(mean=lin(45,30))
g2 = linset.random_fisher(mean=lin(320,56))
g3 = linset.random_fisher(mean=lin(150,40))
g = g1 + g2 + g3
cl = cluster(g)
cl.dendrogram(no_labels=True)
```

<!-- output -->

![Figure 6](../images/tutorials/configuration-and-more-6.png)
<!-- /output -->

Now we can explore evolution of within-groups variance versus number of clusters on Elbow plot (Note change in slope for three clusters)

```python
cl.elbow()
```

<!-- output -->

![Within-groups variance vs. number of clusters](../images/tutorials/configuration-and-more-7.png)
<!-- /output -->

Finally we can do clustering with chosen number of clusters and plot them

```python
cl.cluster(maxclust=3)
cl.R.data  # Restored centres of clusters
```

<!-- output -->
``` { .text .output }
(L:152/40, L:45/28, L:321/58)
```
<!-- /output -->

```python
s = StereoNet()
for gid, color in zip(range(3), ['orange', 'red', 'green']):
    s.point(cl.groups[gid], color=color, alpha=0.4, mec='none')
    s.point(cl.R[gid], ms=16, color=color, marker='*', label=True)
s.show()
```

<!-- output -->

![Figure 8](../images/tutorials/configuration-and-more-8.png)
<!-- /output -->

### Clusters from a mixture model
`ClusterSet` assigns every feature to exactly one cluster. For axes (`LineationSet` and `FoliationSet`) the `cluster_bingham` method fits a mixture of Bingham distributions (see the distributions tutorial) and keeps the soft memberships, so overlapping clusters of different shape are handled as well. The number of clusters can be given, or it is selected by the Bayesian information criterion when omitted. Using the data from above:

```python
bc = g.cluster_bingham(3, rng=0)
bc
```

<!-- output -->
``` { .text .output }
BinghamClusters: 3 clusters of sizes 99, 101, 100
```
<!-- /output -->

`groups`, `idx` and `responsibilities` give the assignment of the data and `to_dataframe` (also `to_csv` and `to_json`) the parameters of every cluster, e.g. as input for a DFN generator. Weights of the data, such as the Terzaghi weights of the distributions tutorial, can be passed with `weights`:

```python
bc.to_dataframe()[['weight', 'n', 'mean_azimuth', 'mean_inclination', 'kappa_major', 'kappa_minor', 'cone']].round(2)
```

<!-- output -->
``` { .text .output }
   weight    n  mean_azimuth  mean_inclination  kappa_major  kappa_minor  cone
0    0.33   99         44.91             28.55        -9.91       -10.32  3.35
1    0.33  101        319.31             57.57       -10.77       -11.70  3.23
2    0.33  100        151.75             39.89       -10.91       -15.30  3.04
```
<!-- /output -->

Data whose largest membership is below `threshold` stay unassigned (`idx` is -1), which marks the overlap of the clusters:

```python
bc = g.cluster_bingham(3, threshold=0.9, rng=0)
s = StereoNet()
for group, comp, color in zip(bc.groups, bc.mixture.components, ['orange', 'red', 'green']):
    s.point(group, color=color, alpha=0.4, mec='none')
    s.point(comp.mean, ms=16, color=color, marker='*')
if len(bc.unassigned):
    s.point(bc.unassigned, color='gray', marker='x')
s.show()
```

<!-- output -->

![Figure 9](../images/tutorials/configuration-and-more-9.png)
<!-- /output -->

**Next:** the [API reference](../api/index.md).
