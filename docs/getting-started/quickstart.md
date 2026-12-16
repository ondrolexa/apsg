# Quickstart

**You will learn** to make features from measurements, work with them as sets, and
draw a stereonet. It takes about five minutes.

```python
from apsg import *
```

## A measurement is an object

A foliation is given by its dip direction and dip, a lineation by its trend and
plunge, all in degrees.

```python
bedding = fol(120, 40)
hinge = lin(200, 15)
bedding, hinge
```

<!-- output -->
``` { .text .output }
(S:120/40, L:200/15)
```
<!-- /output -->

Geometric questions are answered by methods and operators. The angle between the
two, and the line of intersection of two planes:

```python
bedding.angle(hinge)
```

<!-- output -->
``` { .text .output }
84.81042851215452
```
<!-- /output -->

```python
fol(120, 40) ** fol(250, 60)
```

<!-- output -->
``` { .text .output }
L:176/25
```
<!-- /output -->

`**` is the cross product: two planes give their intersection line, two lines give
the plane that contains them.

## Many measurements make a set

Put measurements in a list and wrap it in a set. Most methods of a single feature
work on the whole set, and the set adds statistics.

```python
planes = folset([fol(120, 40), fol(135, 45), fol(115, 35), fol(128, 50)])
planes.ortensor().eigenfols()
```

<!-- output -->
``` { .text .output }
(S:125/42, S:354/59, S:247/64)
```
<!-- /output -->

The first of the three is the mean plane (the eigenvector with the largest eigenvalue). For real data
you would read a file; here we use a bundled dataset of a folded area, with poles
to bedding and measured fold hinges.

```python
from apsg import data

fold = data.load("fold_data")
beds, hinges = fold["bedding"], fold["lineations"]
beds, hinges
```

<!-- output -->
``` { .text .output }
(S(60) bedding, L(40) lineations)
```
<!-- /output -->

## The fold axis

Poles to beds folded around one axis lie on a great circle. The axis of that
circle, the eigenvector with the smallest eigenvalue, is the fold axis.

```python
axis = lin(beds.ortensor().V3)
axis
```

<!-- output -->
``` { .text .output }
L:21/10
```
<!-- /output -->

## Plot it

```python
s = StereoNet(title="A cylindrical fold")
s.point(beds, label="poles to bedding")
s.point(hinges, marker="^", label="measured hinges")
s.great_circle(fol(axis), color="0.4", label="girdle")
s.point(axis, marker="*", ms=14, color="k", label="fold axis")
s.show()
```

<!-- output -->

![A cylindrical fold](../images/tutorials/quickstart-1.png)
<!-- /output -->

The calculated axis falls among the measured hinges.

**Next:** [Core concepts](concepts.md) explains notation, sets and operators.
