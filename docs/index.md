---
hide:
  - navigation
  - toc
---

<div class="ag-home" markdown>

<div class="ag-hero" markdown>

<div class="ag-hero-text" markdown>

# APSG { .ag-title }

![APSG](images/apsg_banner_light.svg#only-light){ .ag-banner }
![APSG](images/apsg_banner_dark.svg#only-dark){ .ag-banner }

From field notebook to stereonet.
{ .ag-headline }

APSG reads the measurements you take in the field and in the lab, treats them as
geological objects rather than columns of numbers, and provides the statistics,
tensor algebra and plots used to interpret them.
{ .ag-intro }

[Get started](getting-started/index.md){ .md-button .md-button--primary }
[Tutorials](tutorials/index.md){ .md-button }
{ .ag-actions }

`pip install apsg`
{ .ag-install }

</div>

<div class="ag-hero-code" data-md-color-scheme="slate" markdown>

<!-- no-output -->
```python
from apsg import *
from apsg import data

fold = data.load("fold_data")
beds, hinges = fold["bedding"], fold["lineations"]

# pole to the girdle of the bedding poles
axis = lin(beds.ortensor().V3)

s = StereoNet()
s.contour(beds, cmap="Blues")
s.point(beds, color="k", label="bedding")
s.point(hinges, marker="^", label="hinges")
s.great_circle(fol(axis), color="C3")
s.point(axis, marker="*", color="C3", label="fold axis")
s.show()
```

</div>

</div>

## A few things it draws { .ag-rule }

<div class="ag-plate" markdown>

<figure markdown>
<!-- exec
s = StereoNet(figsize=(4, 4))
s.contour(beds, cmap="Blues", levels=8, colorbar=False)
s.point(beds, ms=3, color="k")
s.point(hinges, marker="^", ms=5, color="C1")
s.great_circle(fol(axis), color="C3", lw=2)
s.point(axis, marker="*", ms=16, color="C3")
s.show()
-->

<!-- output -->

![Figure 1](images/tutorials/home-1.png)
<!-- /output -->
<figcaption markdown="span">**Fold analysis.** Contoured bedding poles, hinges and
the fold axis. [Stereonet](tutorials/stereonet.md)</figcaption>
</figure>

<figure markdown>
<!-- exec
faults = data.load("faults")
s = StereoNet(figsize=(4, 4))
s.dihedra(faults)
s.hoeppner(faults, color="k")
s.show()
-->

<!-- output -->

![Figure 2](images/tutorials/home-2.png)
<!-- /output -->
<figcaption markdown="span">**Fault slip.** Right dihedra with a Hoeppner plot of
94 faults. [Stereonet](tutorials/stereonet.md)</figcaption>
</figure>

<figure markdown>
<!-- exec
lines = (
    linset.random_fisher(70, mean=lin(40, 25), kappa=30)
    + linset.random_fisher(60, mean=lin(150, 50), kappa=30)
    + linset.random_fisher(50, mean=lin(270, 15), kappa=25)
)
mixture = lines.fit_mixture(3)
labels = mixture.labels(lines)
s = StereoNet(figsize=(4, 4))
s.density(mixture, cmap="Greys", colorbar=False)
for i, color in enumerate(["C0", "C1", "C3"]):
    s.point(lines[labels == i], color=color, ms=4)
s.show()
-->

<!-- output -->

![Figure 3](images/tutorials/home-3.png)
<!-- /output -->
<figcaption markdown="span">**Clustering.** A Bingham mixture fitted to three sets
of lineations. [Distributions](tutorials/distributions.md)</figcaption>
</figure>

<figure markdown>
<!-- exec
ellipsoids = data.load("ams_sites")
s = StereoNet(figsize=(4, 4))
for i, (color, marker) in enumerate([("C3", "s"), ("C2", "^"), ("C0", "o")]):
    axes = linset([lin(e.eigenvectors()[i]) for e in ellipsoids])
    s.point(axes, color=color, marker=marker, ms=5)
s.confidence(ellipsoids, color="k", ls="-", lw=1.5)
s.show()
-->

<!-- output -->

![Figure 4](images/tutorials/home-4.png)
<!-- /output -->
<figcaption markdown="span">**Tensor statistics.** Principal axes of 20 ellipsoids
with Jelínek confidence ellipses. [Tensors](tutorials/tensors.md)</figcaption>
</figure>

</div>

## What is inside { .ag-rule }

Features and feature sets
:   Vectors, lineations, foliations, pairs, faults, cones and arcs, with
    dip-direction, right-hand-rule or quadrant notation.

Tensors
:   Deformation and velocity gradients, stress, strain ellipsoids, orientation tensors.

Statistics
:   Distributions on the circle, sphere and rotations, hypothesis tests,
    confidence regions, mixtures and clustering.

Plots
:   Stereonets (equal area and equal angle), rose diagrams, Vollmer, Ramsay,
    Flinn and Hsu fabric plots.

Paleomagnetism and AMS
:   Demagnetization data, component analysis, fold and reversal tests,
    anisotropy of magnetic susceptibility.

Data
:   pandas columns of features, PySDB files, websdb projects, instrument file
    readers and example datasets.

## Where next { .ag-rule }

New here? [Getting started](getting-started/index.md) takes you from installation
to a first stereonet. The [tutorials](tutorials/index.md) work through one topic at
a time. [Design](design/index.md) explains how the package is organised,
[Theory](theory/index.md) what it calculates and on which assumptions, and the
[API reference](api/index.md) lists every class and method.

</div>
