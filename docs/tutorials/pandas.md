# Pandas

**You will learn** to turn DataFrame columns into APSG feature sets, compute statistics per group and plot them.

!!! info "Background"
    [Design → Data, pandas and databases](../design/data.md).

```python
from apsg import *
from apsg import data
```

## Pandas interface

To activate APSG interface for pandas you need to import it.

```python
from apsg.pandas import pd
from apsg.pandas import gbf
```

We can use pandas to read and manage data. See pandas documentation for more information.

```python
df = data.load('structures')
df.head()
```

<!-- output -->
``` { .text .output }
  site structure  azi  inc
0  PB3        L3  113   47
1  PB3        L3  118   42
2  PB3        S1   42   79
3  PB3        S1   42   73
4  PB4        S0  195   10
```
<!-- /output -->

We can split our dataset by type of the structure...

```python
g = df.groupby('structure')
```

and select only one type...

```python
f = g.get_group('S3')
l = g.get_group('L3')
l.head()
```

<!-- output -->
``` { .text .output }
  site structure  azi  inc
0  PB3        L3  113   47
1  PB3        L3  118   42
5  PB8        L3  167   17
6  PB9        L3  137    9
7  PB9        L3  147   14
```
<!-- /output -->

### Calling the accessor

Each APSG feature type has its own callable accessor directly on the DataFrame - `vec`, `vec2`, `dir`, `fol`, `lin`, and `fault`. Calling it, e.g. `df.lin()`, builds the corresponding `FeatureSet` live from whichever columns are currently configured (default `azi`/`inc` for `lin`/`fol`, `x`/`y`/`z` for `vec`, etc.) - no intermediate column is ever created. If your columns aren't named `azi`/`inc`, reconfigure with `df.lin.set_columns(azi=..., inc=...)` before calling.

```python
L3 = l.lin()
L3
```

<!-- output -->
``` { .text .output }
L(97) lin
```
<!-- /output -->

You can also provide name of apsg feature set.

```python
S3 = f.fol(name="S3")
S3
```

<!-- output -->
``` { .text .output }
S(14) S3
```
<!-- /output -->

Calling the accessor, e.g. `l.lin()`, returns the live APSG feature set directly - `LineationSet` here - so we can use any of the APSG methods on it.

The returned `FeatureSet` directly exposes all APSG methods and calculations:

```python
print('L3 R:', l.lin().R())
print('L3 Watson kappa:', l.lin().watson_statistics()['k'])
print('L3 strength:', l.lin().ortensor().strength)
print('S3 R:', f.fol().R())
print('S3 Watson kappa:', f.fol().watson_statistics()['k'])
print('S3 strength:', f.fol().ortensor().strength)
```

<!-- output -->
``` { .text .output }
L3 R: L:122/8
L3 Watson kappa: 8.399127837519915
L3 strength: 2.927005036712171
S3 R: S:163/13
S3 Watson kappa: 10.120437935977021
S3 strength: 3.708239246945413
```
<!-- /output -->

To calculate orientation tensor...

```python
l.lin().ortensor()
```

<!-- output -->
``` { .text .output }
OrientationTensor3
[[ 0.29  -0.344 -0.067]
 [-0.344  0.644  0.088]
 [-0.067  0.088  0.065]]
(S1:0.932, S2:0.29, S3:0.216)
```
<!-- /output -->

### Accessor methods

The accessor's `plot` method creates a quickplot directly from the DataFrame.

```python
l.lin.plot(label="L3")
```

<!-- output -->

![Figure 1](../images/tutorials/pandas-1.png)
<!-- /output -->

### Multiple simultaneous feature sets (wide format)

Each accessor keeps a single, stateful column configuration per DataFrame - there's no separate config per structure type. To get multiple feature sets out of one wide-format DataFrame, reconfigure the accessor's columns with `set_columns` and call it again for each structure type in turn. Here is an example of wide format data.

```python
dfw = data.load('structures_wide')
dfw.head()
```

<!-- output -->
``` { .text .output }
  site  S1_azi  S1_inc  L1_azi  L1_inc  S2_azi  S2_inc  L2_azi  L2_inc
0  PS1    <NA>    <NA>    <NA>    <NA>    <NA>    <NA>     135      11
1  PS1      69      25    <NA>    <NA>     228      70    <NA>    <NA>
2  PS1    <NA>    <NA>    <NA>    <NA>     220      59    <NA>    <NA>
3  PS1    <NA>    <NA>    <NA>    <NA>    <NA>    <NA>    <NA>    <NA>
4  PS1    <NA>    <NA>    <NA>    <NA>    <NA>    <NA>     131      11
```
<!-- /output -->

```python
dfw.fol.set_columns(azi="S1_azi", inc="S1_inc")
S1 = dfw.fol(name="S1")
dfw.lin.set_columns(azi="L1_azi", inc="L1_inc")
L1 = dfw.lin(name="L1")
dfw.fol.set_columns(azi="S2_azi", inc="S2_inc")
S2 = dfw.fol(name="S2")
dfw.lin.set_columns(azi="L2_azi", inc="L2_inc")
L2 = dfw.lin(name="L2")
S1, L1, S2, L2
```

<!-- output -->
``` { .text .output }
(S(109) S1, L(6) L1, S(10) S2, L(7) L2)
```
<!-- /output -->

Each accessor call already returns only the valid (non-NaN) rows.

### GroupBy

Each accessor's `groupby(by)` provides `apply`, `transform`, and `aggregate` methods that build the `FeatureSet` for each group directly from the existing columns (no intermediate column needed) and automatically recast the results back to proper extension dtypes.

The `gbf` module provides ready-to-use helper functions following this pattern. Note, that you have to split your data to linear and planar as statistics differs.

```python
dfl = df[df["structure"].str.startswith("L")].copy()
dff = df[df["structure"].str.startswith("S")].copy()
```

Now, for example, we can compute the mean orientation per group (for vector data mean resultant is calculated, for axial data major axis of orientation tensor is used):

```python
dfl.lin.groupby('structure').apply(gbf.mean)
```

<!-- output -->
``` { .text .output }
structure
L1    L:299/1
L2    L:121/8
L3    L:122/8
```
<!-- /output -->

```python
dff.fol.groupby('structure').apply(gbf.mean)
```

<!-- output -->
``` { .text .output }
structure
S0    S:240/12
S1     S:93/13
S2    S:200/73
S3    S:163/13
```
<!-- /output -->

#### Functions with extra parameters pass through automatically:

```python
dfl.lin.groupby('structure').apply(gbf.eigenlin, which=1)
```

<!-- output -->
``` { .text .output }
structure
L1    L:208/59
L2    L:225/60
L3    L:214/18
```
<!-- /output -->

### Multiple aggregate functions

You can pass multiple functions to `aggregate` (or `agg`):

```python
dfl.lin.groupby('structure').agg([len, gbf.mean])
```

<!-- output -->
``` { .text .output }
           len     mean
structure
L1           7  L:299/1
L2           7  L:121/8
L3          97  L:122/8
```
<!-- /output -->

Use a list of tuples to name results when calling the same function with different parameters:

```python
dfl.lin.groupby('structure').aggregate([
    ('major', lambda s: gbf.eigenlin(s, which=0)),
    ('intermediate', lambda s: gbf.eigenlin(s, which=1)),
    ('minor', lambda s: gbf.eigenlin(s, which=2)),
])
```

<!-- output -->
``` { .text .output }
             major intermediate    minor
structure
L1         L:299/1     L:208/59  L:29/31
L2         L:121/8     L:225/60  L:26/29
L3         L:122/8     L:214/18  L:10/70
```
<!-- /output -->

### Custom groupby functions

You can easily write your own functions following the same pattern. The function receives the group's `FeatureSet` directly:

```python
def vollmer_p(fs):
    """Return point index (Vollmer, 1990)."""
    return fs.ortensor().P

def vollmer_g(fs):
    """Return girdle index (Vollmer, 1990)."""
    return fs.ortensor().G

def vollmer_r(fs):
    """Return random index (Vollmer, 1990)."""
    return fs.ortensor().R

dff.fol.groupby('structure').aggregate([vollmer_p, vollmer_g, vollmer_r])
```

<!-- output -->
``` { .text .output }
           vollmer_p  vollmer_g  vollmer_r
structure
S0             0.937      0.007      0.056
S1             0.177      0.660      0.163
S2             0.604      0.107      0.289
S3             0.810      0.124      0.066
```
<!-- /output -->

### Group transforms

Use `transform` to compute per-element results within each group. For example, angular distance to the group mean:

```python
dfl['angle_to_mean'] = dfl.lin.groupby('structure').transform(gbf.angle_to_mean)
dfl[['site', 'structure', 'azi', 'inc', 'angle_to_mean']].head(10)
```

<!-- output -->
``` { .text .output }
    site structure  azi  inc  angle_to_mean
0    PB3        L3  113   47         39.884
1    PB3        L3  118   42         34.354
5    PB8        L3  167   17         45.260
6    PB9        L3  137    9         15.366
7    PB9        L3  147   14         25.765
11  PB10        L3  163    9         41.038
12  PB11        L3  294    2         12.327
13  PB12        L3  138   17         18.531
14  PB12        L3  140   10         18.394
19  PB13        L3  134    1         14.172
```
<!-- /output -->

### Object-oriented StereoNet

To construct stereonets with more data, you can use common APSG plotting strategy.

```python
s = StereoNet()
s.contour(S3)
s.pole(S3, label="S3", ms=4)
pp = S3.ortensor().eigenfols()
s.great_circle(*pp, label='ortensor')
s.line(L3, label="L3", color="g")
s.show()
```

<!-- output -->

![Figure 2](../images/tutorials/pandas-2.png)
<!-- /output -->

### Fault features

The fault features could be created from columns containing orientation of fault plane, fault striation and sense of shear (+/-1).

```python
df = pd.read_csv(data.path('faults'))
df.head()
```

<!-- output -->
``` { .text .output }
      fazi    finc     lazi    linc  sense
0   94.997  79.966  119.073  79.032     -1
1   65.923  84.972  154.087  20.008     -1
2   42.354  46.152  109.786  21.778     -1
3   14.093  61.963  295.917  21.045      1
4  126.138  77.947   40.848  21.033     -1
```
<!-- /output -->

```python
faults = df.fault()
list(faults)[:5]
```

<!-- output -->
``` { .text .output }
[F:95/80-119/79 R, F:66/85-154/20 S, F:42/46-110/22 R, F:14/62-296/21 N, F:126/78-41/21 D]
```
<!-- /output -->

```python
df[:5].fault.plot()
```

<!-- output -->

![Figure 3](../images/tutorials/pandas-3.png)
<!-- /output -->

### Materializing a real column (optional)

The accessors never create a column - that's the point. But if you already have a `FeatureSet` (e.g. from `linset.random_fisher(...)`) and specifically want a real, materialized DataFrame column back, you can still build one directly from the matching `*Array` extension array class.

```python
import numpy as np
from apsg.pandas import LinArray

random_lins = linset.random_fisher(mean=lin(120, 40), kappa=30, n=10)
df2 = pd.DataFrame({'site': ['X'] * 10, 'value': np.random.rand(10)})
df2['lins'] = LinArray(random_lins.data)
df2
```

<!-- output -->
``` { .text .output }
  site  value      lins
0    X  0.065  L:127/54
1    X  0.949  L:124/39
2    X  0.966  L:123/32
3    X  0.808  L:134/40
4    X  0.305  L:145/51
5    X  0.098  L:139/27
6    X  0.684   L:97/24
7    X  0.440  L:122/35
8    X  0.122  L:132/45
9    X  0.495  L:129/45
```
<!-- /output -->

**Next:** [Database](database.md).
