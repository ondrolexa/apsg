# Basics

**You will learn** to create vectors, lineations, foliations, pairs, faults and cones, change the notation and group features into sets.

!!! info "Background"
    What the data types mean: [Theory → Orientation data](../theory/orientation-data.md).
    How the classes fit together: [Design → Features and sets](../design/features.md).

APSG has classes for vectorial data (`Vector2`, `Vector3`) and for axial data
(`Lineation`, `Foliation`), plus paired data, faults, cones and sets of all of them.

## Basic usage

**APSG** module could be imported either into its own namespace or into the active one for easier interactive work.

```python
from apsg import *
```

### Basic operations with vectors in 2D and 3D
Instance of vector object `Vector3` could be created by passing three arguments corresponding to 3 components to function `vec`:

```python
u = vec(1, -2, 3)
v = vec(-2, 1, 1)
```

Alternative ways to create a vector are to pass a single iterable object as list, tuple or array, or to provide geological orientation according to **APSG** notation (default is *direction of dip* and *dip angle* for planar and *trend* and *plunge* for linear features)

```python
coords = (-2, 2, 3)
a = vec(coords)
b = vec(120, 60)
print(a, b)
```

<!-- output -->
``` { .text .output }
Vector3(-2, 2, 3) Vector3(-0.25, 0.433, 0.866)
```
<!-- /output -->

The instance of a 2D vector `Vector2` could be created passing 2 arguments corresponding to 2 components or a single iterable of components to the function `vec2`:

```python
k = vec2(1, 1)
coords = (-1, 2)
l = vec2(coords)
print(k, l)
```

<!-- output -->
``` { .text .output }
Vector2(1, 1) Vector2(-1, 2)
```
<!-- /output -->

Alternatively, single argument is interpreted as direction in degrees (0-top, 90-right, 180-down, 270-left)

```python
m = 5 * vec2(120)
m
```

<!-- output -->
``` { .text .output }
Vector2(-2.5, 4.33)
```
<!-- /output -->

For common vector operations we can use standard mathematical operators or special methods using dot notation

```python
u + v
```

<!-- output -->
``` { .text .output }
Vector3(-1, -1, 4)
```
<!-- /output -->

```python
u - v
```

<!-- output -->
``` { .text .output }
Vector3(3, -3, 2)
```
<!-- /output -->

```python
3*u - 2*v
```

<!-- output -->
``` { .text .output }
Vector3(7, -8, 7)
```
<!-- /output -->

Its magnitude or length is most commonly defined as its Euclidean norm and could be calculated using `abs`

```python
abs(v)
```

<!-- output -->
``` { .text .output }
2.449489742783178
```
<!-- /output -->

```python
abs(u + v)
```

<!-- output -->
``` { .text .output }
4.242640687119285
```
<!-- /output -->

For *dot product* we can use the `dot` method or the `@` operator

```python
u.dot(v)
```

<!-- output -->
``` { .text .output }
-1
```
<!-- /output -->

```python
u @ v
```

<!-- output -->
``` { .text .output }
-1.0
```
<!-- /output -->

For *cross product* we can use the `cross` method

```python
u.cross(v)
```

<!-- output -->
``` { .text .output }
Vector3(-5, -7, -3)
```
<!-- /output -->

To project vector ``u`` onto vector ``v`` we can use method ``proj``

```python
u.proj(v)
```

<!-- output -->
``` { .text .output }
Vector3(0.333, -0.167, -0.167)
```
<!-- /output -->

To find angle (in degrees) between to vectors we use method ``angle``

```python
u.angle(v)
```

<!-- output -->
``` { .text .output }
96.26395271992722
```
<!-- /output -->

The ``rotate`` method rotates a vector around another vector. For example, to rotate vector ``u`` around vector ``v`` for 45°

```python
u.rotate(v, 45)
```

<!-- output -->
``` { .text .output }
Vector3(2.248, 0.558, 2.939)
```
<!-- /output -->

## Classes Lineation and Foliation
To work with orientation data in structural geology, **APSG** provides two classes: ``Foliation`` to represent planar features and ``Lineation`` to represent linear features. Both classes support all `Vector3` methods and operators, but it should be noted, that `dot` and `angle` respect their axial nature, i.e. angle between two lineations can't be bigger than 90 degrees.

To create instance of `Lineation` or `Foliation`, we can use functions `lin` and `fol`. Arguments have similar syntax to `vec`.

```python
lin(120, 60), fol(216, 62)
```

<!-- output -->
``` { .text .output }
(L:120/60, S:216/62)
```
<!-- /output -->

We can also cast `Vector3` instance to `Foliation` or `Lineation`

```python
lin(u), fol(u)
```

<!-- output -->
``` { .text .output }
(L:297/53, S:117/37)
```
<!-- /output -->

### Vector methods for Lineation and Foliation

To find angle between two linear or planar features we can use method `angle`

```python
l1 = lin(110, 40)
l2 = lin(160, 30)
l1.angle(l2)
```

<!-- output -->
``` { .text .output }
41.59741268003547
```
<!-- /output -->

```python
p1 = fol(330, 50)
p2 = fol(250, 40)
p1.angle(p2)
```

<!-- output -->
``` { .text .output }
54.696399321975335
```
<!-- /output -->

We can use *cross product* to construct a planar feature defined by two linear features

```python
l1.cross(l2)
```

<!-- output -->
``` { .text .output }
S:113/40
```
<!-- /output -->

or to construct linear feature defined by intersection of two planar features

```python
p1.cross(p2)
```

<!-- output -->
``` { .text .output }
L:278/36
```
<!-- /output -->

*Cross product* of planar and linear features could be used to construct a plane defined by a linear feature and the normal of a planar feature

```python
l2.cross(p2)
```

<!-- output -->
``` { .text .output }
S:96/53
```
<!-- /output -->

or to find the perpendicular linear feature on a given plane

```python
p2.cross(l2)
```

<!-- output -->
``` { .text .output }
L:276/37
```
<!-- /output -->

To rotate structural features we can use method ``rotate``

```python
p2.rotate(l2, 45)
```

<!-- output -->
``` { .text .output }
S:269/78
```
<!-- /output -->

## Notations
By default, **APSG** displays planar and linear features using *dip direction and dip* notation (`dd`). Two more conventions are available: right-hand-rule strike and dip (`rhr`), and a textual quadrant notation (`quadrant`), e.g. `N30E,40NW`. The active notation is controlled by `apsg_conf.notation` and can be changed permanently by assigning to it, or temporarily using the `apsg_conf_context` context manager.

```python
f = fol(210, 40)
f
```

<!-- output -->
``` { .text .output }
S:210/40
```
<!-- /output -->

Switching notation only changes how a feature is displayed - the underlying orientation is unchanged:

```python
with apsg_conf_context(notation="rhr"):
    print(f)

with apsg_conf_context(notation="quadrant"):
    print(f)
```

<!-- output -->
``` { .text .output }
S:120/40
S:N60W,40SW
```
<!-- /output -->

Quadrant notation is a text format, so `Foliation` and `Lineation` (and anything built from them, like `Pair`, `Fault` and `Cone`) can also be constructed directly from quadrant strings:

```python
fol("N30E,40NW"), lin("N45E,30")
```

<!-- output -->
``` { .text .output }
(S:300/40, L:45/30)
```
<!-- /output -->

## Classes Pair and Fault
To work with paired orientation data like foliations and lineations or fault data in structural geology, **APSG** provides the ``Pair`` base class and the derived ``Fault`` class. Both classes are instantiated providing dip direction and dip of planar and linear measurements, which are automatically orthogonalized. If misfit is too high, warning is raised. The `Fault` class expects one more argument providing sense of movement information, either 1 or -1 for normal/reverse movement.

To create instance of `Pair`, we have to pass two arguments for planar and two arguments for linear features following geological notation to function `pair`:

```python
p = pair(120, 40, 162, 28)
p
```

<!-- output -->
``` { .text .output }
P:118/39-163/30
```
<!-- /output -->

```python
p.misfit
```

<!-- output -->
``` { .text .output }
3.5623168411508175
```
<!-- /output -->

Planar and linear features are accessible using `fol` and `lin` properties

```python
p.fol, p.lin
```

<!-- output -->
``` { .text .output }
(S:118/39, L:163/30)
```
<!-- /output -->

To rotate a ``Pair`` instance we can use the ``rotate`` method

```python
p.rotate(lin(45, 10), 60)
```

<!-- output -->
``` { .text .output }
P:314/83-237/61
```
<!-- /output -->

Instantiation of ``Fault`` class is similar, we just have to provide an argument to define the sense of movement

```python
f = fault(120, 60, 110, 58, 1)  # 1 for normal fault
f
```

<!-- output -->
``` { .text .output }
F:120/59-110/59 N
```
<!-- /output -->

Note the change in sense of movement after ``Fault`` rotation

```python
f.rotate(lin(45, 10), 60)
```

<!-- output -->
``` { .text .output }
F:312/62-340/59 N
```
<!-- /output -->

For simple fault analyses the ``Fault`` class also provides ``p``, ``t``, ``m``, and ``d`` properties to get PT-axes, kinematic plane and dihedra separation plane

```python
f.p, f.t, f.m, f.d
```

<!-- output -->
``` { .text .output }
(L:315/75, L:116/14, S:27/85, S:290/31)
```
<!-- /output -->

## Class Cone
General feature type to store small or great circles as a cone. It could be defined by `axis`, `secant` and `revolving angle` or by ``axis`` and ``apical angle``. The revolving angle is by default 360° defining full cone. For segments of small circles, the `revolving angle` could be different.

```python
c = cone(lin(140, 50), lin(140, 75))
c
```

<!-- output -->
``` { .text .output }
C:140/50 [25]
```
<!-- /output -->

To create small circle segment, you can provide `revolving angle`

```python
c = cone(lin(90, 70), lin(45,30), 115)
```

The tips of small circle segments could be obtained from the cone properties ``secant`` and ``rotated_secant``

```python
lin(c.secant), lin(c.rotated_secant)
```

<!-- output -->
``` { .text .output }
(L:45/30, L:137/30)
```
<!-- /output -->

To define cone using `apical angle`, use `axis` and number arguments. Note, that `revolving angle` is 360 by default

```python
c = cone(lin(140, 50), 25)
c
```

<!-- output -->
``` { .text .output }
C:140/50 [25]
```
<!-- /output -->

```python
c.revangle
```

<!-- output -->
``` { .text .output }
360.0
```
<!-- /output -->

## Feature sets
*APSG* provides several classes to process, analyze, and visualize sets of data. There are e.g. `vecset`, `linset` and `folset` classes to store groups of ``vec``, ``lin``, and ``fol`` objects. All these feature sets are created from homogeneous list of data with optional `name` attribute.

```python
v = vecset([vec(120,60), vec(116,50), vec(132,45), vec(90,60), vec(84,52)], name='Vectors')
v
```

<!-- output -->
``` { .text .output }
V3(5) Vectors
```
<!-- /output -->

```python
l = linset([lin(120,60), lin(116,50), lin(132,45), lin(90,60), lin(84,52)], name='Lineations')
l
```

<!-- output -->
``` { .text .output }
L(5) Lineations
```
<!-- /output -->

```python
f = folset([fol(120,60), fol(116,50), fol(132,45), fol(90,60), fol(84,52)], name='Foliations')
f
```

<!-- output -->
``` { .text .output }
S(5) Foliations
```
<!-- /output -->

To simplify interactive group creation, you can use function ``G``

```python
g = G([lin(120,60), lin(116,50), lin(132,45), lin(90,60), lin(84,52)], name='L1')
g
```

<!-- output -->
``` { .text .output }
L(5) L1
```
<!-- /output -->

Method ``len`` returns number of features in group

```python
len(v)
```

<!-- output -->
``` { .text .output }
5
```
<!-- /output -->

You can also generate a set of `n` uniformly random orientations with the `random` class method, e.g. for testing or synthetic data:

```python
vecset.random(6)
```

<!-- output -->
``` { .text .output }
V3(6) Default
```
<!-- /output -->

Most of the `vec`, `lin` and `fol` methods could be used for feature sets as well. For example, to measure angles between all features in group and another feature, we can use method `angle`:

```python
l.angle(lin(110,50))
```

<!-- output -->
``` { .text .output }
array([11.49989817,  3.85569115, 15.61367789, 15.11039885, 16.3947936 ])
```
<!-- /output -->

To rotate all features in group around another feature, we can use method ``rotate``

```python
lr = l.rotate(lin(150, 30), 45)
```

To recover the best-fit rotation that maps one feature set onto another, use `align`. For example, we can recover the rotation used above to produce `lr` from `l`:

```python
l.align(lr).axisangle()
```

<!-- output -->
``` { .text .output }
(Vector3(-0.75, 0.433, 0.5), np.float64(44.999999999999886))
```
<!-- /output -->

To show data in list you can use ``data`` property

```python
l.data
```

<!-- output -->
``` { .text .output }
(L:120/60, L:116/50, L:132/45, L:90/60, L:84/52)
```
<!-- /output -->

```python
lr.data
```

<!-- output -->
``` { .text .output }
(L:107/35, L:113/26, L:126/30, L:93/26, L:94/18)
```
<!-- /output -->

Method ``R`` returns the resultant of all features in set. `Lineation` and `Foliation` are axial in nature, so for them ``R`` returns the principal axis of the orientation tensor, with the length of the resultant of the axes oriented to its side. Check the orientation tensor analysis below.

```python
v.R()
```

<!-- output -->
``` { .text .output }
Vector3(-0.941, 2.649, 3.993)
```
<!-- /output -->

```python
lin(v.R())
```

<!-- output -->
``` { .text .output }
L:110/55
```
<!-- /output -->

There are several methods to infer spherical statistics of vectors as spherical variance, Fisher's statistics, confidence cones on data etc. For axial data (lineations, foliations) these resultant-based statistics are deprecated; use `watson_statistics`, `bingham_statistics`, the orientation tensor or the distributions (`l.fit('watson')`), or convert the axes to vectors with `l.halfspace().to_vec()`.

```python
v.var()
```

<!-- output -->
``` { .text .output }
0.02337168447438498
```
<!-- /output -->

```python
v.fisher_statistics()
```

<!-- output -->
``` { .text .output }
{'mu': Vector3(-0.193, 0.542, 0.818), 'k': 34.22945405911087, 'kappa': 42.78681757388854, 'alpha': 13.26402990511733}
```
<!-- /output -->

```python
v.csd()
```

<!-- output -->
``` { .text .output }
np.float64(13.844747281750971)
```
<!-- /output -->

`uniformity_test` checks whether a set of orientations departs from a uniform (random) distribution. For axial data like lineations, **APSG** automatically uses the Bingham test instead of the plain Rayleigh test used for vectors, since axial symmetry can fool the latter. Both return a `TestResult` with `statistic`, `p_value` and `reject()`:

```python
v.uniformity_test(), l.uniformity_test()
```

<!-- output -->
``` { .text .output }
(TestResult(Rayleigh: statistic=14.31, p_value=0.0007168), TestResult(Bingham: statistic=21.69, p_value=0.0005986))
```
<!-- /output -->

```python
v.delta()
```

<!-- output -->
``` { .text .output }
12.411724720740516
```
<!-- /output -->

```python
v.rdegree()
```

<!-- output -->
``` { .text .output }
95.32566310512297
```
<!-- /output -->

To calculate orientation tensor of all features in group, we can use `ortensor` method.

```python
v.ortensor()
```

<!-- output -->
``` { .text .output }
OrientationTensor3
[[ 0.074 -0.096 -0.143]
 [-0.096  0.284  0.421]
 [-0.143  0.421  0.642]]
(S1:0.977, S2:0.201, S3:0.0758)
```
<!-- /output -->

**Next:** [Tensors](tensors.md) or [Stereonet](stereonet.md).
