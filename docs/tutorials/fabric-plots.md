# Fabric plots

**You will learn** to show the shape of orientation tensors and ellipsoids on Flinn, Ramsay, Vollmer and Hsu diagrams, one by one or as a path.

!!! info "Background"
    What the diagrams and parameters mean: [Theory → Fabric and eigenvalues](../theory/fabric.md).

```python
from apsg import *
```

## The four diagrams
Tensor objects (`ortensor`, `ellipsoid`) can be drawn by `FlinnPlot`, `RamsayPlot`,
`VollmerPlot` and `HsuPlot`.

```python
F = defgrad.from_comp(xx=1/1.1, zz=1.1)
g1 = linset.uniform_sfs(name='Uniform').transform(F)
Fp = defgrad.from_comp(xx=0.5, yy=0.5, zz=6)
g2 = linset.uniform_sfs(name='Cluster').transform(Fp @ F)
Fo = defgrad.from_comp(xx=2, yy=0.25, zz=2)
g3 = linset.uniform_sfs(name='Girdle').transform(Fo @ F)
```

```python
s = StereoNet()
s.point(g1, label=True)
s.point(g2, label=True)
s.point(g3, label=True)
s.show()
```

<!-- output -->

![Figure 1](../images/tutorials/fabric-plots-1.png)
<!-- /output -->

```python
s = FlinnPlot()
s.point(g1.ortensor(), label=g1.name)
s.point(g2.ortensor(), label=g2.name)
s.point(g3.ortensor(), label=g3.name)
s.show()
```

<!-- output -->

![Figure 2](../images/tutorials/fabric-plots-2.png)
<!-- /output -->

```python
s = RamsayPlot()
s.point(g1.ortensor(), label=g1.name)
s.point(g2.ortensor(), label=g2.name)
s.point(g3.ortensor(), label=g3.name)
s.show()
```

<!-- output -->

![Figure 3](../images/tutorials/fabric-plots-3.png)
<!-- /output -->

```python
s = VollmerPlot()
s.point(g1.ortensor(), label=g1.name)
s.point(g2.ortensor(), label=g2.name)
s.point(g3.ortensor(), label=g3.name)
s.show()
```

<!-- output -->

![Figure 4](../images/tutorials/fabric-plots-4.png)
<!-- /output -->

```python
s = HsuPlot()
s.point(g1.ortensor(), label=g1.name)
s.point(g2.ortensor(), label=g2.name)
s.point(g3.ortensor(), label=g3.name)
s.show()
```

<!-- output -->

![$\nu$](../images/tutorials/fabric-plots-5.png)
<!-- /output -->

All fabric plots have ``path`` method which accepts ``ellipsoidset`` or ``ortensorset`` objects, plotted as a line.

```python
F = defgrad.from_comp(xx=2, xy=2, yz=2, zz=0.5)
E = ellipsoid.from_defgrad(F)
L = velgrad.from_comp(xx=-2, zz=2)
Eevol = ellipsoidset([E.transform(L.defgrad(t/50)) for t in range(50)])
```

```python
r = FlinnPlot()
r.path(Eevol, marker='.')
r.point(E, color='r', marker='o')
r.show()
```

<!-- output -->

![Figure 6](../images/tutorials/fabric-plots-6.png)
<!-- /output -->

```python
r = RamsayPlot()
r.path(Eevol, marker='.')
r.point(E, color='r', marker='o')
r.show()
```

<!-- output -->

![Figure 7](../images/tutorials/fabric-plots-7.png)
<!-- /output -->

```python
ot = g1.ortensor()
otevol = ortensorset([g1.transform(L.defgrad(t/50)).ortensor() for t in range(50)])
f = VollmerPlot()
f.path(otevol, marker='.')
f.point(ot, color='r', marker='o')
f.show()
```

<!-- output -->

![Figure 8](../images/tutorials/fabric-plots-8.png)
<!-- /output -->

```python
r = HsuPlot()
r.path(Eevol, marker='.')
r.point(E, color='r', marker='o')
r.show()
```

<!-- output -->

![$\nu$](../images/tutorials/fabric-plots-9.png)
<!-- /output -->

**Next:** [Pandas](pandas.md).
