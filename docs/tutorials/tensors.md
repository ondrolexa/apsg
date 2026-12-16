# Tensors

**You will learn** to create deformation and velocity gradients, rotations, stress and strain ellipsoids and orientation tensors, and to get the mean of a set of tensors.

!!! info "Background"
    The equations: [Theory → Deformation](../theory/deformation.md), [Stress](../theory/stress.md) and
    [Fabric and eigenvalues](../theory/fabric.md). The class tree: [Design → Tensors](../design/tensors.md).

```python
from apsg import *
```

## Matrix like classes and tensors
**APSG** provides matrix-like classes to work with tensor quantities used commonly in structural geology analysis. It includes `DeformationGradient3` and `VelocityGradient3` for deformation and velocity gradient, `Stress3` for stress tensor, `Ellipsoid` for quadratic forms and `OrientationTensor3` for orientation tensor. All these classes support common matrix mathematical operations and provide basic methods and properties.

All matrix-like objects could be created either by passing nested list or tuple or providing individual components to class method `from_comp`

```python
F = defgrad([[2, 0, 1], [0, 1, 0], [0, 0, 0.5]])
F
```

<!-- output -->
``` { .text .output }
DeformationGradient3
[[2.  0.  1. ]
 [0.  1.  0. ]
 [0.  0.  0.5]]
```
<!-- /output -->

```python
F = defgrad.from_comp(xx=2, zz=0.5, xz=1)
F
```

<!-- output -->
``` { .text .output }
DeformationGradient3
[[2.  0.  1. ]
 [0.  1.  0. ]
 [0.  0.  0.5]]
```
<!-- /output -->

For multiplications of matrix or vectors we have to use matmul `@` operator

```python
v = vec('z') # unit-length vector in direction of axis z
u = F @ v
u
```

<!-- output -->
``` { .text .output }
Vector3(1, 0, 0.5)
```
<!-- /output -->

The ``I`` property returns the inverse matrix

```python
F.I @ u
```

<!-- output -->
``` { .text .output }
Vector3(0, 0, 1)
```
<!-- /output -->

To transpose matrix, we can use `T` property and for multiplication we have to use `@` operator

```python
F.T @ F
```

<!-- output -->
``` { .text .output }
DeformationGradient3
[[4.   0.   2.  ]
 [0.   1.   0.  ]
 [2.   0.   1.25]]
```
<!-- /output -->

```python
v @ F.T @ F @ v
```

<!-- output -->
``` { .text .output }
1.25
```
<!-- /output -->

Eigenvalues and eigenvectors are obtained with the methods `eigenvalues` and `eigenvectors`. Individual eigenvalues and eigenvectors could be accessed by properties `E1`, `E2`, `E3` and `V1`, `V2`, `V3`

#### Deformation gradient and rotations

The deformation gradient `DeformationGradient3` could describe distortion, dilation, and rigid-body rotation. All **APSG** features provide a `transform` method that applies the provided deformation gradient to them.

The rigid-body rotation `Rotation3` could be either extracted from the deformation gradient using the `R` method:

```python
R = F.R
R
```

<!-- output -->
``` { .text .output }
Rotation3
[[ 0.928  0.     0.371]
 [ 0.     1.     0.   ]
 [-0.371  0.     0.928]]
```
<!-- /output -->

or could be created by one of the `Rotation3` class methods like `from_axisangle`, defining axis of rotation and angle:

```python
R = rotation.from_axisangle(lin(120, 50), 60)
R
```

<!-- output -->
``` { .text .output }
Rotation3
[[ 0.552 -0.753  0.359]
 [ 0.574  0.655  0.492]
 [-0.605 -0.065  0.793]]
```
<!-- /output -->

`from_two_vectors`, where axis of rotation is perpendicular to both vectors and angle is angle of vectors

```python
R = rotation.from_two_vectors(lin(120, 50), lin(270, 80))
R
```

<!-- output -->
``` { .text .output }
Rotation3
[[ 0.938  0.074  0.339]
 [ 0.186  0.718 -0.671]
 [-0.294  0.692  0.66 ]]
```
<!-- /output -->

```python
lin(120, 50).transform(R)
```

<!-- output -->
``` { .text .output }
L:270/80
```
<!-- /output -->

or by `from_vectors_axis`, where `axis` does not need to be perpendicular to vectors. Note that rotation axis needs to be adjusted to provide correct rotation of vector.

```python
R = rotation.from_vectors_axis(lin(45,30), lin(135, 30), lin(90, 70))
R
```

<!-- output -->
``` { .text .output }
Rotation3
[[-0.393 -0.864  0.315]
 [ 0.864 -0.23   0.448]
 [-0.315  0.448  0.837]]
```
<!-- /output -->

```python
lin(45,30).transform(R)
```

<!-- output -->
``` { .text .output }
L:135/30
```
<!-- /output -->

```python
a, ang = R.axisangle()
print(lin(a), ang)
```

<!-- output -->
``` { .text .output }
L:90/70 113.11571469196133
```
<!-- /output -->

`from_two_pairs` method, to describe rotation between two coordinate systems. Note that pair defines the X axis as lineation vector and Z axis as foliation vector.

```python
p1 = pair(150, 60, 90, 40)
p2 = pair(45, 30, 10, 25)
R = rotation.from_two_pairs(p1, p2)
R
```

<!-- output -->
``` { .text .output }
Rotation3
[[-0.071  0.97   0.234]
 [-0.874 -0.174  0.453]
 [ 0.48  -0.173  0.86 ]]
```
<!-- /output -->

```python
p1.transform(R)
```

<!-- output -->
``` { .text .output }
P:45/30-10/25
```
<!-- /output -->

Quaternion and Euler angles representation could be obtained by `quat` and `euler` methods:

```python
R.quat()
```

<!-- output -->
``` { .text .output }
array([-0.24628826, -0.09662418, -0.72537752,  0.63547881])
```
<!-- /output -->

```python
R.euler('zxz')
```

<!-- output -->
``` { .text .output }
array([109.79936603,  30.68210123, 152.64165336])
```
<!-- /output -->

Similarly, rotation could be defined by class methods `from_quat` and `from_euler`:

```python
R = rotation.from_euler('zxz', [90, -20, -50])
lin(0, 50).transform(R)
```

<!-- output -->
``` { .text .output }
L:40/30
```
<!-- /output -->

```python
R = rotation.from_quat([0, 0, 1, 0.15])
lin(0, 50).transform(R)
```

<!-- output -->
``` { .text .output }
L:163/50
```
<!-- /output -->

### Velocity gradient

```python
L = velgrad.from_comp(xx=0.5, zz=-0.5, xz=0.3)
L
```

<!-- output -->
``` { .text .output }
VelocityGradient3
[[ 0.5  0.   0.3]
 [ 0.   0.   0. ]
 [ 0.   0.  -0.5]]
```
<!-- /output -->

`VelocityGradient3` describes an instantaneous flow, e.g. one increment of a progressive deformation. It provides `vorticity_vector`, `vorticity_scalar` and `kinematic_vorticity` (Wk) to characterize the amount of rotational vs. pure-shear flow:

```python
print(f"Vorticity vector: {L.vorticity_vector}")
print(f"Vorticity scalar: {L.vorticity_scalar}")
print(f"Kinematic vorticity number: {L.kinematic_vorticity}")
```

<!-- output -->
``` { .text .output }
Vorticity vector: Vector3(0, 0.3, 0)
Vorticity scalar: 0.3
Kinematic vorticity number: 0.2873478855663454
```
<!-- /output -->

For a sub-simple-shear flow (`kinematic_vorticity` < 1), `flow_apophyses` returns the three flow apophyses — directions along which a material line is instantaneously neither stretched nor rotated — ordered from attractor to repeller:

```python
L.flow_apophyses()
```

<!-- output -->
``` { .text .output }
(L:0/0, L:90/0, L:180/73)
```
<!-- /output -->

### Ellipsoid

In deformation analysis, the quadratic forms are represented by `Ellipsoid` class. It can be used to represent either ellipsoid objects or finite strain ellipsoid.

It provides additional methods and properties including ``S1``, ``S2`` and ``S3`` for principal stretches, Woodcock's `shape` and `strength`, `k`, `K`, `d` and `D` for Flinn's and Ramsay symmetries and intensities, `lode` for Lode's parameter etc. For more check documentation. Eigenvectors could be also represented by linear or planar features using properties `eigenlins` and `eigenfols`.

We can create `Ellipsoid` object similarly to `Matrix3` (note that only components of upper triangular part are available in `from_comp` method due to matrix symmetry), or you can use additional class methods `from_defgrad` and `from_stretch`.

```python
B = ellipsoid.from_defgrad(F)  # Finger deformation tensor
B
```

<!-- output -->
``` { .text .output }
Ellipsoid
[[5.   0.   0.5 ]
 [0.   1.   0.  ]
 [0.5  0.   0.25]]
(S1:2.25, S2:1, S3:0.445)
```
<!-- /output -->

In the above example, the left Cauchy-Green deformation tensor (Finger tensor) `B` represents finite strain ellipsoid resulting from deformation described by deformation gradient `F`. We can explore several parameters:

```python
print(f'Principal stretches: Sx={B.S1}, Sy={B.S2}, Sz={B.S3}')
print(f'Principal strain ratios: Rxy={B.Rxy}, Ryz={B.Ryz}')
print(f"Flinn's finite strain parameters: d={B.d}, k={B.k}")
print(f"Ramsay's finite strain parameters: d={B.D}, k={B.K}")
print(f"Woodcock's parameters: strength={B.strength}, shape={B.shape}")
print(f"Watterson's strain intensity: s{B.r}")
print(f"Nadai's natural octahedral unit shear: {B.goct}")
print(f"Nadai's natural octahedral unit strain: {B.eoct}")
print(f"Lode's parameter: {B.lode}")
```

<!-- output -->
``` { .text .output }
Principal stretches: Sx=2.2476790206496235, Sy=1.0, Sz=0.44490338291762865
Principal strain ratios: Rxy=2.2476790206496235, Ryz=2.2476790206496235
Flinn's finite strain parameters: d=1.7644845924910786, k=1.0
Ramsay's finite strain parameters: d=1.3118699860194973, k=1.0
Woodcock's parameters: strength=1.6197962748565002, shape=1.0
Watterson's strain intensity: s3.495358041299247
Nadai's natural octahedral unit shear: 1.3225581202197996
Nadai's natural octahedral unit strain: 1.14536893009174
Lode's parameter: 0.0
```
<!-- /output -->

Jelínek's (1981) corrected anisotropy degree `P_j` and shape parameter `T` are also available (`T` uses the same formula as `lode` above; note it shadows the generic `Matrix3.T` transpose property used for `F.T` earlier on this page — on an `Ellipsoid` instance, `.T` is this shape parameter instead):

```python
print(f"Jelínek's corrected anisotropy degree: {B.P_j}")
print(f"Jelínek's shape parameter: {B.T}")
```

<!-- output -->
``` { .text .output }
Jelínek's corrected anisotropy degree: 5.052060979868451
Jelínek's shape parameter: 0.0
```
<!-- /output -->

A planar section through the ellipsoid — e.g. what you'd actually measure on a given outcrop face — can be obtained with `section`, which intersects it with a plane and returns the resulting 2D `Ellipse`:

```python
B.section(fol(90, 90))
```

<!-- output -->
``` { .text .output }
Ellipse
[[0.25 0.5 ]
 [0.5  5.  ]]
(ar:5.05, ori:84.1)
```
<!-- /output -->

The inverse operation — recovering a deformation gradient that produces a measured strain ellipsoid/ellipse — is provided by `from_ellipsoid` (and `from_ellipse` for the 2D case). A symmetric strain ellipsoid alone can't pin down any rigid-body rotation that was also present, so this recovers the simplest coaxial solution, which is not necessarily equal to the original `F` but reproduces the same ellipsoid:

```python
F_recovered = defgrad.from_ellipsoid(B)
print(F_recovered)
print(ellipsoid.from_defgrad(F_recovered) == B)
```

<!-- output -->
``` { .text .output }
DeformationGradient3
[[2.228 0.    0.186]
 [0.    1.    0.   ]
 [0.186 0.    0.464]]
True
```
<!-- /output -->

```python
C = ellipsoid.from_defgrad(F, 'right')  # Green's deformation tensor
C
```

<!-- output -->
``` { .text .output }
Ellipsoid
[[4.   0.   2.  ]
 [0.   1.   0.  ]
 [2.   0.   1.25]]
(S1:2.25, S2:1, S3:0.445)
```
<!-- /output -->

```python
v @ C @ v
```

<!-- output -->
``` { .text .output }
1.25
```
<!-- /output -->

### Orientation tensor
`OrientationTensor3` class represents orientation tensor of set of vectors, linear or planar features. In addition to `Ellipsoid` methods and properties, it provides properties to describe orientation distribution, e.g. Vollmer's `P`, `G`, `R` and `B` indexes, `Intensity` for Lisle intensity index and `MAD` for approximate angular deviation.

```python
l = linset.random_fisher(mean=lin(120,40))
ot = l.ortensor()
# or
ot = ortensor.from_features(l)
ot
```

<!-- output -->
``` { .text .output }
OrientationTensor3
[[ 0.168 -0.203 -0.208]
 [-0.203  0.412  0.365]
 [-0.208  0.365  0.42 ]]
(S1:0.947, S2:0.231, S3:0.224)
```
<!-- /output -->

```python
ot.eigenvalues()
```

<!-- output -->
``` { .text .output }
array([0.89643143, 0.05354063, 0.05002795])
```
<!-- /output -->

```python
ot.eigenvectors()
```

<!-- output -->
``` { .text .output }
(Vector3(-0.37, 0.653, 0.661), Vector3(0.694, 0.667, -0.27), Vector3(0.617, -0.359, 0.7))
```
<!-- /output -->

```python
ot.kind
```

<!-- output -->
``` { .text .output }
'L'
```
<!-- /output -->

The instances of `Stress3`, `Ellipsoid` and `OrientationTensor3` also provides `eigenlins` and `eigenfols` properties to represent principal axes and planes

```python
ot.eigenlins()
```

<!-- output -->
``` { .text .output }
(L:120/41, L:224/16, L:330/44)
```
<!-- /output -->

```python
ot.eigenfols()
```

<!-- output -->
``` { .text .output }
(S:300/49, S:44/74, S:150/46)
```
<!-- /output -->

```python
ot.strength, ot.shape
```

<!-- output -->
``` { .text .output }
(2.885840043831284, 41.527030736045155)
```
<!-- /output -->

```python
ot.k, ot.d
```

<!-- output -->
``` { .text .output }
(89.58780000745982, 3.0920154041599814)
```
<!-- /output -->

```python
ot.K, ot.D
```

<!-- output -->
``` { .text .output }
(41.527030736045155, 1.9864055579138422)
```
<!-- /output -->

```python
ot.P, ot.G, ot.R
```

<!-- output -->
``` { .text .output }
(0.8428908037991131, 0.007025359743507195, 0.15008383645737988)
```
<!-- /output -->

```python
ot.MAD
```

<!-- output -->
``` { .text .output }
18.77306963810613
```
<!-- /output -->

### Mean tensor and confidence ellipses

For a group of symmetric tensors, e.g. AMS specimens or strain ellipsoids, the
`mean_tensor` method of `EllipsoidSet` (and `Stress3Set`) returns the mean tensor
with confidence ellipses of its principal axes
([method](../theory/fabric.md#mean-of-tensors-jelinek-1978)). Let's generate 12 noisy
specimens of an obliquely oriented fabric:

```python
import numpy as np

rng = np.random.default_rng(42)
R = np.asarray(rotation.from_axisangle(lin(30, 20), 50))  # orient the fabric obliquely
mats = []
for _ in range(12):
    noise = rng.normal(scale=0.08, size=(3, 3))
    mats.append(R @ (np.diag([1.3, 1.0, 0.7]) + (noise + noise.T) / 2) @ R.T)

es = ellipsoidset([ellipsoid(m) for m in mats])
es
```

<!-- output -->
``` { .text .output }
E(12) Default
```
<!-- /output -->

The result is a dictionary with the mean tensor (`mean`), its eigenvalues, and one confidence ellipse for each principal axis of the mean tensor (index 0 is the axis with the largest eigenvalue). Each ellipse is described by its center `mu`, the directions of its two `axes` and the corresponding semi-angles `gamma` in degrees:

```python
res = es.mean_tensor()
print(res["mean"])
print(res["eigenvalues"])
for i, ell in enumerate(res["ellipses"]):
    print(f"k{i + 1}: {lin(ell['mu'])}, semi-angles {ell['gamma'][0]:.1f}° and {ell['gamma'][1]:.1f}°")
```

<!-- output -->
``` { .text .output }
Ellipsoid
[[ 1.157  0.184 -0.16 ]
 [ 0.184  0.974  0.075]
 [-0.16   0.075  0.857]]
(S1:1.14, S2:0.996, S3:0.838)
[1.29467592 0.9912511  0.70177762]
k1: L:207/14, semi-angles 7.2° and 3.6°
k2: L:105/40, semi-angles 8.6° and 6.3°
k3: L:312/46, semi-angles 8.0° and 3.5°
```
<!-- /output -->

The confidence `level` (default 0.95) can be changed. `normalize=True` divides each
tensor by its mean first, as usual for AMS data, and `anisoft=True` gives the
somewhat smaller ellipses of other implementations such as `jelinekstat`:

```python
print(es.mean_tensor(level=0.99)["ellipses"][0]["gamma"])
print(es.mean_tensor(anisoft=True)["ellipses"][0]["gamma"])
```

<!-- output -->
``` { .text .output }
(9.791866794324521, 4.853158805901021)
(6.647768198723703, 3.281691490869934)
```
<!-- /output -->

The same method is available for `Stress3Set`, and the confidence ellipses can be plotted directly with the `confidence` method of `StereoNet` (see the stereonet tutorial):

```python
s = StereoNet()
for l in res["mean"].eigenlins():
    s.point(l, color='k')
s.confidence(es)
s.show()
```

<!-- output -->

![Figure 1](../images/tutorials/tensors-1.png)
<!-- /output -->

**Next:** [Stereonet](stereonet.md).
