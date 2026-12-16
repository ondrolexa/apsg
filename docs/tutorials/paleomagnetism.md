# Paleomagnetism

**You will learn** to read demagnetization data, fit components by hand or automatically, average sites and run fold and reversal tests.

!!! info "Background"
    The methods and their assumptions: [Theory → Paleomagnetism](../theory/paleomagnetism.md).

`apsg.paleomag` covers the standard workflow of a paleomagnetic study, from the
demagnetization data of drill cores to poles. It is not imported by `from apsg import *`,
so we import it separately.

The workflow of this tutorial follows the steps of a real study:

1. **Specimens**: read the demagnetization steps, look at them in specimen, geographic and tilt-corrected coordinates.
2. **Components**: fit lines (and great circles) to selected steps by principal component analysis (Kirschvink, 1980).
3. **Site means**: Fisher statistics of the components of the specimens of a site, combined means of lines and great circles.
4. **Age of the magnetization**: fold test (before or after tilting?) and reversal test (do both polarities share an axis?).
5. **Poles and paleolatitude**, and the mean inclination when only inclinations are known.

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from apsg import *
from apsg import data
from apsg.paleomag import *
```

## The data

The examples use an **artificial** data set: 71 drill-core specimens of 10 sites (for example lava flows or beds), generated with a fixed random seed. Names, location and numbers are invented, but the data are generated the way a real experiment behaves, so they look like measured data:

- every site has its own bedding and a characteristic remanence (ChRM) of magnetite-like unblocking temperatures, acquired **before** the tilting; it is of normal polarity at seven sites and reversed at three;
- a soft overprint along the present field is removed by heating to about 300 °C;
- a few specimens have overlapping components and follow great circles, a few are noisy or were not heated to the end of the schedule;
- the cores have random orientation and the magnetization is measured with an instrument noise floor.

The site table holds the (hypothetical) location and the bedding of each site.

```python
sites = data.load('pmdata_sites')
sites
```

<!-- output -->
``` { .text .output }
      latitude  longitude  bed_dip_direction  bed_dip  n
site
PM01    45.000     10.000                 95       20  8
PM02    45.004     10.000                110       35  7
PM03    45.008     10.000                210       28  8
PM04    45.012     10.000                300       42  7
PM05    45.000     10.006                350       55  6
PM06    45.004     10.006                 60       48  8
PM07    45.008     10.006                180       18  7
PM08    45.012     10.006                255       38  6
PM09    45.000     10.012                130       60  7
PM10    45.004     10.012                 20       30  7
```
<!-- /output -->

## Specimens

A `Specimen` holds the demagnetization steps of one core with its orientation (core azimuth and hade) and the bedding. `Specimen.from_file` reads PMD, Remasoft RS3, SQUID, AGICO JR6, Caltech CIT and 2G files (`from_pmd`, `from_rs3`, `from_squid`, ...; files with several specimens through `Sample.from_file`), the format is recognized by the extension or the content. RS3 files carry no unit, so `from_rs3` guesses thermal or AF demagnetization from the levels; pass `demag=` to override it, as for bare-number JR6 files. The magnetization is stored in specimen coordinates (A/m) and rotated on demand into **geographic** coordinates (in situ) and **tilt-corrected** coordinates (bedding restored to horizontal).

```python
spec = Specimen.from_pmd(data.pmd_file('PM01.1a'))
spec
```

<!-- output -->
``` { .text .output }
Specimen PM01/PM01.1a: 14 steps thermal
```
<!-- /output -->

The steps are available as arrays or as a table with the directions in all three coordinate systems: specimen (`sp`), geographic (`ge`) and tilt corrected (`tc`).

```python
spec.to_dataframe().head(8).round(1)
```

<!-- output -->
``` { .text .output }
  label  level    M    Dsp   Isp    Dge   Ige    Dtc   Itc  a95 comment
0   NRM    0.0  0.6   63.1  86.7  345.4  38.2    2.2  42.1  0.9
1  T100  100.0  0.5  348.5  88.0  341.2  37.8  357.9  43.2  1.0
2  T150  150.0  0.4  295.2  84.7  335.7  37.3  352.1  44.6  1.0
3  T200  200.0  0.4  287.9  81.2  331.2  36.5  347.1  45.4  1.0
4  T250  250.0  0.4  285.4  79.6  329.2  36.3  344.8  45.8  1.0
5  T300  300.0  0.3  287.1  79.2  329.0  35.8  344.3  45.5  1.0
6  T350  350.0  0.3  285.0  79.6  329.2  36.3  344.9  45.9  1.0
7  T400  400.0  0.3  280.8  80.0  329.3  37.1  345.4  46.6  1.0
```
<!-- /output -->

A specimen is usually inspected by two plots, intensity decay and the Zijderveld
diagram (horizontal in blue, vertical in green). Here a soft overprint is removed by
about 250–300 °C, and the characteristic component is the straight line to the origin
at higher temperatures.

```python
fig = plt.figure(figsize=(15, 5), layout='constrained')
a, b, c = fig.subfigures(1, 3)
DemagPlot(spec).render2fig(a)
ZijderveldPlot(spec, coords='geo').render2fig(b)
ZijderveldPlot(spec, coords='tilt').render2fig(c)
```

<!-- output -->

![Figure 1](../images/tutorials/paleomagnetism-1.png)
<!-- /output -->

## Components

Components are fitted to a selection of steps by principal component analysis (Kirschvink, 1980). Steps are selected by slice, position, or by treatment level with `between(lo, hi)`. `interpret` fits and stores the component under a name (here `"MAG"`) and returns it in geographic coordinates, `pca` only returns the fit.

A `Component` holds the direction `vector`, the maximum angular deviation `mad` and
the deviation angle `dang` ([what they mean](../theory/paleomagnetism.md#demagnetization-and-components)).

```python
steps = spec.between(400, 580)
mag = spec.interpret('MAG', steps.labels)
mag
```

<!-- output -->
``` { .text .output }
Component(line 329.1/36.8 MAD=0.9 n=7 T400-T580 geo)
```
<!-- /output -->

```python
print(f'dec {mag.vector.geo[0]:.1f} inc {mag.vector.geo[1]:.1f}  MAD {mag.mad:.1f}  DANG {mag.dang:.1f}  ({len(steps)} steps)')
```

<!-- output -->
``` { .text .output }
dec 329.1 inc 36.8  MAD 0.9  DANG 0.2  (7 steps)
```
<!-- /output -->

Components are stored in specimen coordinates and rotated on demand, so the same component is available in geographic or tilt-corrected coordinates. The stereonet plot shows the steps in the chosen coordinates with the fitted component.

```python
spec.component('MAG', coords='tilt')
```

<!-- output -->
``` { .text .output }
Component(line 345.0/46.3 MAD=0.9 n=7 T400-T580 tilt)
```
<!-- /output -->

```python
SpecimenStereoPlot(spec, coords='geo').show()
```

<!-- output -->

![PM01 PM01.1a Geographic coordinates](../images/tutorials/paleomagnetism-2.png)
<!-- /output -->

`anchor=True`, `origin=True` and `anchor="last"` choose how the line is tied to the
origin ([fit types](../theory/paleomagnetism.md#demagnetization-and-components)).
`kind="plane"` fits a great circle, described by its pole.

```python
spec.pca(steps.labels, anchor=True)
```

<!-- output -->
``` { .text .output }
Component(line 329.3/36.7 MAD=0.6 n=7 T400-T580 geo)
```
<!-- /output -->

## Automatic components

Choosing the steps of every specimen by eye does not scale. `Specimen.window_fits()` computes the free and the origin-anchored line fit of **every** window of consecutive steps in one pass (table with `mad`, `dang` and the angle `alpha` between the two fits), and `find_component()` picks the best window that passes the acceptance criteria (`ComponentCriteria`; the search uses looser limits than the PmagPy defaults, MAD up to 10°, because the DANG limit holds only for components that decay to the origin). By default the window with the smallest MAD wins, which in a specimen with an overprint is often the soft overprint. For the characteristic component use `end="last"`: the window must reach the last steps.

```python
spec.find_component(), spec.find_component(end='last')
```

<!-- output -->
``` { .text .output }
(Component(line 6.1/37.4 MAD=0.3 n=4 NRM-T200 geo), Component(line 327.3/35.6 MAD=0.6 n=4 T520-T580 geo))
```
<!-- /output -->

`ComponentSearchPlot` shows what the search sees: every window from the step on the vertical axis to the step on the horizontal axis, coloured by its MAD (grey over the limit), with the chosen segments outlined. `find_components()` splits the whole demagnetization path into up to three linear segments by dynamic programming, leaving steps that fit nothing unassigned. `ZijderveldPlot(components=True)` draws the stored components.

```python
spec.interpret_auto()
fig = plt.figure(figsize=(12, 5), layout='constrained')
a, b = fig.subfigures(1, 2)
ComponentSearchPlot(spec).render2fig(a)
ZijderveldPlot(spec, coords='geo', components=True).render2fig(b)
fig
```

<!-- output -->

![Figure 3](../images/tutorials/paleomagnetism-3.png)
<!-- /output -->

`interpret_auto` stores the segments as `C1`, `C2`, ... (the overprint first, then the characteristic component). `Sample.interpret_auto` does this for every specimen and `Sample.grade` tests a component against the criteria, listing the reason of each failure. The result is a heuristic, so always check the picks on the Zijderveld diagrams; compared with 800 manual picks of weak sediments the characteristic component agreed within 5° in about half of the specimens.

```python
auto = data.load('pmdata', site='PM01')
auto.interpret_auto()
auto.grade('C2').round(1)
```

<!-- output -->
``` { .text .output }
  specimen  kind   n  mad  dang  alpha  passed failed
0  PM01.1a  line  10  1.0   0.1    0.1    True
1  PM01.2a  line   8  0.8   0.3    0.2    True
2  PM01.4a  line   9  1.6   0.8    0.6    True
3  PM01.5a  line   8  1.3   0.1    0.1    True
4  PM01.7a  line   5  0.4   0.5    0.3    True
5  PM01.8a  line   9  1.0   0.1    0.1    True
```
<!-- /output -->

When the specimens of a site share a treatment scheme, `Sample.stack()` averages the vectors level by level into one pseudo-specimen (useful for picking a common range), and `Sample.interpret(name, lo, hi)` fits the same range of levels in every specimen at once.

```python
stacked = auto.stack()
stacked.find_component(end='last')
```

<!-- output -->
``` { .text .output }
Component(line 323.9/27.1 MAD=0.5 n=4 T520-T580 geo)
```
<!-- /output -->

## Site means

A `Sample` collects specimens, for example the specimens of one site. The function below reads all specimens of a site, sets the location from the site table and fits the MAG component over the steps between 400 and 580 °C, the range where the overprint has vanished and the characteristic component is not yet lost in the noise. (In a real study the range is chosen for every specimen after looking at its Zijderveld plot.)

```python
def read_site(site, lo=400, hi=580):
    smp = data.load('pmdata', site=site)
    for s in smp:
        s.latitude, s.longitude = sites.latitude[site], sites.longitude[site]
        s.interpret('MAG', s.between(lo, hi).labels)
    return smp

samples = {site: read_site(site) for site in sites.index}
samples['PM01']
```

<!-- output -->
``` { .text .output }
Sample PM01: 8 specimens
```
<!-- /output -->

`mean` gives the Fisher statistics of the components in any coordinate system (`"specimen"`, `"geo"` or `"tilt"`): mean direction `mu`, precision `k` and the radius `alpha` of the 95% confidence cone.

```python
samples['PM01'].mean('MAG', coords='geo')
```

<!-- output -->
``` { .text .output }
{'mu': Vector3(0.706, -0.528, 0.471), 'k': 112.00337321586152, 'kappa': 128.0038551038461, 'alpha': 5.2565879125290795, 'n_lines': 8, 'n_planes': 0}
```
<!-- /output -->

```python
samples['PM01'].mean('MAG', coords='tilt')
```

<!-- output -->
``` { .text .output }
{'mu': Vector3(0.689, -0.333, 0.644), 'k': 112.00337321585992, 'kappa': 128.0038551038416, 'alpha': 5.25658791252915, 'n_lines': 8, 'n_planes': 0}
```
<!-- /output -->

The precision does not change with the tilt correction of a single site, as it is a rotation of all its specimens. The table shows the means of all sites in both coordinate systems. In geographic coordinates the directions are scattered because the beds are tilted differently, after the tilt correction they fall (apart from the polarity) together.

```python
rows = []
for site, smp in samples.items():
    row = {'site': site, 'n': len(smp), 'bed': f'{sites.bed_dip_direction[site]}/{sites.bed_dip[site]}'}
    for coords in ('geo', 'tilt'):
        m = smp.mean('MAG', coords)
        dec, inc = m['mu'].geo
        row.update({f'dec_{coords}': dec, f'inc_{coords}': inc})
    row.update({'k': m['k'], 'alpha95': m['alpha']})
    rows.append(row)
pd.DataFrame(rows).set_index('site').round(1)
```

<!-- output -->
``` { .text .output }
      n     bed  dec_geo  inc_geo  dec_tilt  inc_tilt      k  alpha95
site
PM01  8   95/20    323.2     28.1     334.2      40.1  112.0      5.3
PM02  7  110/35    317.6     29.7     339.3      57.9   34.3     10.4
PM03  8  210/28    176.1    -11.3     168.9     -33.7  138.1      4.7
PM04  7  300/42     45.4     53.2     354.2      44.5   62.6      7.7
PM05  6  350/55    193.0     78.8     343.8      45.2  307.7      3.8
PM06  8   60/48     99.0    -33.6     147.6     -58.4  101.4      5.5
PM07  7  180/18    341.5     26.9     336.9      43.7  100.8      6.0
PM08  6  255/38     10.8     47.3     325.2      49.5  121.5      6.1
PM09  7  130/60    149.3     -0.2     165.2     -55.0  541.5      2.6
PM10  7   20/30    288.4     60.8     331.0      49.7  143.9      5.0
```
<!-- /output -->

The directions of all specimens in geographic and in tilt-corrected coordinates, with the specimens of a site sharing the same bedding. Filled symbols point down, open ones up (reversed polarity).

```python
everything = Sample([s for smp in samples.values() for s in smp], name='All sites')
TiltComparisonPlot(everything, 'MAG').show()
```

<!-- output -->

![All sites MAG](../images/tutorials/paleomagnetism-4.png)
<!-- /output -->

```python
s = StereoNet(title='Tilt corrected')
s.vector(everything.directions('MAG', 'tilt'), color='C1', alpha=0.6)
s.show()
```

<!-- output -->

![Tilt corrected](../images/tutorials/paleomagnetism-5.png)
<!-- /output -->

## Polarity

After the tilt correction the directions form two antipodal groups, normal (down, northerly) and reversed (up, southerly). A Fisher mean of all specimens would be meaningless because the two polarities cancel, so the sample is first divided by the polarity (here by the sign of the inclination in tilt-corrected coordinates). The Fisher statistics then show how the tilt correction improves the clustering of each polarity group, which is the idea of the fold test.

```python
def polarity(spec):
    return 'N' if spec.component('MAG', 'tilt').vector.geo[1] > 0 else 'R'

normal = Sample([s for s in everything if polarity(s) == 'N'], name='Normal')
reversed_ = Sample([s for s in everything if polarity(s) == 'R'], name='Reversed')
print(len(normal), 'normal and', len(reversed_), 'reversed specimens')
for smp in (normal, reversed_):
    for coords in ('geo', 'tilt'):
        m = smp.mean('MAG', coords)
        dec, inc = m['mu'].geo
        print(f"{smp.name:9s} {coords:5s} dec {dec:5.1f} inc {inc:5.1f}  k {m['k']:6.1f}  alpha95 {m['alpha']:.1f}")
```

<!-- output -->
``` { .text .output }
48 normal and 23 reversed specimens
Normal    geo   dec 336.3 inc  52.4  k    6.3  alpha95 8.9
Normal    tilt  dec 338.0 inc  47.4  k   49.3  alpha95 3.0
Reversed  geo   dec 144.4 inc -18.2  k    5.8  alpha95 13.8
Reversed  tilt  dec 161.9 inc -49.2  k   32.5  alpha95 5.4
```
<!-- /output -->

## Great circles and combined means

When a component cannot be isolated, the demagnetization path of a specimen follows a great circle toward the sought direction, which gives a constraint instead of a point. A `kind="plane"` fit returns the great circle, described by its pole. In the site PM04 the paths of three specimens curve (the overprint and the characteristic component unblock in overlapping ranges). We replace their line fits by great circles fitted to the steps from 150 to 560 °C. The MAD of the circle tells how well it is defined, and the line fits lie close to the circles.

```python
pm04 = read_site('PM04')
for name in ['PM04.2a', 'PM04.5a', 'PM04.7a']:
    s = pm04[name]
    line = s.component('MAG', 'geo')
    circle = s.interpret('MAG', s.between(150, 560).labels, kind='plane')
    dist = abs(90 - circle.vector.angle(line.vector))
    print(f'{name}: MAD of the circle {circle.mad:.1f}, line {dist:.1f} degrees from the circle')
```

<!-- output -->
``` { .text .output }
PM04.2a: MAD of the circle 6.2, line 0.0 degrees from the circle
PM04.5a: MAD of the circle 7.5, line 0.1 degrees from the circle
PM04.7a: MAD of the circle 20.4, line 0.0 degrees from the circle
```
<!-- /output -->

`Sample.mean` combines the directions and the great circles by the method of McFadden and McElhinny (1988): each circle contributes its point closest to the mean, iterated to convergence, and the precision and the confidence cone account for the weaker constraint of the circles. We compare it with the Fisher mean of the line fits of all specimens.

```python
combined = pm04.mean('MAG', 'geo')
lines_only = read_site('PM04').mean('MAG', 'geo')
for label, m in (('lines only', lines_only), ('lines and circles', combined)):
    dec, inc = m['mu'].geo
    print(f"{label:18s} dec {dec:.1f} inc {inc:.1f} alpha95 {m['alpha']:.1f} ({m['n_lines']} lines, {m['n_planes']} circles)")
```

<!-- output -->
``` { .text .output }
lines only         dec 45.4 inc 53.2 alpha95 7.7 (7 lines, 0 circles)
lines and circles  dec 50.5 inc 49.8 alpha95 5.9 (4 lines, 3 circles)
```
<!-- /output -->

The underlying functions work on arrays of directions and poles. `kirschvink_mean` is the least-squares method of Kirschvink (1980), which has no confidence region, and `bailey_halls_mean` is the maximum likelihood solution of Bailey and Halls (1984), which gives a confidence ellipse. Great circles alone give a biased mean when they come from two populations (Schmidt, 1985), so direct observations of the sought direction should be included.

```python
comps = [s.component('MAG', 'geo') for s in pm04]
lines = [c.vector for c in comps if c.kind == 'line']
poles = [c.vector for c in comps if c.kind == 'plane']
kirschvink_mean(lines, poles)['mu'].geo
```

<!-- output -->
``` { .text .output }
(50.484455074084494, 49.750786830509014)
```
<!-- /output -->

```python
bh = bailey_halls_mean(lines, poles)
print(bh['mu'].geo, f"k {bh['k']:.0f}, ellipse semi-axes {bh['semi_axes'][0]:.1f} x {bh['semi_axes'][1]:.1f}")
LinesPlanesPlot(pm04, 'MAG', coords='geo', method='both').show()
```

<!-- output -->
``` { .text .output }
(50.493637776916486, 49.732330712249656) k 117, ellipse semi-axes 7.0 x 6.3
```

![PM04 MAG Geographic coordinates](../images/tutorials/paleomagnetism-6.png)
<!-- /output -->

## Fold tests

The sites of the tutorial dip 18–60° in different directions, which gives the fold
tests their power ([how they work](../theory/paleomagnetism.md#field-tests)).

The bootstrap fold test (Tauxe and Watson 1994) finds the percentage of untilting at
which the directions are most clustered:

```python
ft = everything.fold_test('MAG', n=1000, rng=0)
print(f"best untilting {ft['best']:.0f} %, 95 % interval {ft['ci'][0]:.0f} to {ft['ci'][1]:.0f} %")
FoldTestPlot(ft, figsize=(6, 4.5)).show()
```

<!-- output -->
``` { .text .output }
best untilting 101 %, 95 % interval 96 to 108 %
```

![Fold test](../images/tutorials/paleomagnetism-7.png)
<!-- /output -->

The directions are best clustered at about complete untilting and the interval includes 100 %, so the magnetization is older than the tilting - which is how the data were constructed.

The test of McFadden (1990) works with the site means and needs a single polarity, so
the means of reversed sites are turned to their antipodes:

```python
sign = {site: 1 if smp.mean('MAG', 'tilt')['mu'].geo[1] > 0 else -1 for site, smp in samples.items()}
directions = [sign[site] * np.asarray(smp.mean('MAG', 'geo')['mu']) for site, smp in samples.items()]
beddings = [np.asarray(smp[0].bedding) for smp in samples.values()]
mf = mcfadden_fold_test(directions, beddings)
print(f"xi in situ {mf['geo']:.2f}, unfolded {mf['tilt']:.2f}, critical value {mf['critical']:.2f}, N = {mf['n']}")
print(f"smallest |xi| at {mf['best']:.0f} % untilting")
FoldTestPlot(mf, figsize=(6, 3.5)).show()
```

<!-- output -->
``` { .text .output }
xi in situ 9.77, unfolded 0.96, critical value 3.69, N = 10
smallest |xi| at 100 % untilting
```

![Fold test](../images/tutorials/paleomagnetism-8.png)
<!-- /output -->

The in situ statistic exceeds the critical value, so the directions are significantly correlated with the tilts, while the unfolded position is far from significant and the smallest |xi| is at complete untilting: the magnetization was acquired before the tilting, in agreement with the bootstrap test. The same test can be run on the specimens of a `Sample` with `Sample.mcfadden_fold_test`, treating every specimen as a site.

## Reversal test

`Sample.reversal_test` asks whether normal and flipped reversed directions share a mean,
by Watson's test or, with `method="bootstrap"`, by bootstrap intervals. The sought
result is that the difference is **not** significant.

```python
print(everything.reversal_test('MAG', coords='tilt'))
bt = everything.reversal_test('MAG', coords='tilt', method='bootstrap', rng=0)
print(bt, ' components with disjoint intervals:', int(bt.statistic))
print('normal  :', normal.mean('MAG', 'tilt')['mu'].geo)
print('reversed:', vec(-np.asarray(reversed_.mean('MAG', 'tilt')['mu'])).geo, ' (antipode)')
ReversalTestPlot(everything, 'MAG', rng=0).show()
```

<!-- output -->
``` { .text .output }
TestResult(watson common mean: statistic=1.005, p_value=0.3686)
TestResult(Bootstrap reversal test: statistic=0)  components with disjoint intervals: 0
normal  : (337.9698174977247, 47.370936415207865)
reversed: (341.94410092152395, 49.188219849007055)  (antipode)
```

![Reversal test MAG (common mean)](../images/tutorials/paleomagnetism-9.png)
<!-- /output -->

The test assumes Fisher distributed polarity modes, which `FisherQQPlot` checks:

```python
FisherQQPlot(normal.directions('MAG', 'tilt')).show()
```

<!-- output -->

![Fisher Q-Q plot (n = 48)](../images/tutorials/paleomagnetism-10.png)
<!-- /output -->

## Virtual geomagnetic pole

`vgp` gives the virtual geomagnetic pole with its oval of confidence `dp`, `dm` and the
paleolatitude. `Sample.vgp` does the same for the mean of a sample; use one polarity,
here the normal one, or one site at a time.

```python
normal.vgp('MAG', coords='tilt', latitude=sites.latitude.mean(), longitude=sites.longitude.mean())
```

<!-- output -->
``` { .text .output }
{'lat': 65.99114843708475, 'lon': 244.1094073504671, 'paleolatitude': 28.51048384992181, 'dp': 2.4903203535428586, 'dm': 3.838649076699601}
```
<!-- /output -->

The poles of the individual sites show the scatter of the site means (secular variation). The reversed sites give poles in the opposite hemisphere, the antipodes of which agree with those of the normal sites.

```python
rows = []
for site, smp in samples.items():
    m = smp.mean('MAG', 'tilt')
    dec, inc = m['mu'].geo
    p = vgp(dec, inc, sites.latitude[site], sites.longitude[site], m['alpha'])
    rows.append({'site': site, 'polarity': 'N' if inc > 0 else 'R', 'pole_lat': p['lat'], 'pole_lon': p['lon'],
                 'dp': p['dp'], 'dm': p['dm'], 'paleolatitude': p['paleolatitude']})
pd.DataFrame(rows).set_index('site').round(1)
```

<!-- output -->
``` { .text .output }
     polarity  pole_lat  pole_lon    dp    dm  paleolatitude
site
PM01        N      59.4     242.0   3.8   6.3           22.8
PM02        N      73.3     264.7  11.3  15.4           38.6
PM03        R     -61.9      32.8   3.1   5.4          -18.5
PM04        N      70.6     206.0   6.1   9.7           26.2
PM05        N      67.6     230.8   3.1   4.8           26.7
PM06        R     -65.4      97.5   6.1   8.2          -39.1
PM07        N      63.1     241.4   4.7   7.5           25.6
PM08        N      59.1     263.7   5.4   8.1           30.4
PM09        R     -75.3      65.1   2.6   3.7          -35.6
PM10        N      63.1     257.4   4.5   6.7           30.5
```
<!-- /output -->

## Inclination-only data

Sometimes only inclinations are known, for example for unoriented drill cores. `inclination_only_mean` gives the mean inclination of Fisher distributed directions with unknown declination, the precision and the error angle (McFadden and Reid, 1982). We pretend that the declinations of the tilt-corrected MAG directions (taken to the lower hemisphere) are lost and compare the estimate with the full directions.

```python
v = np.array([np.asarray(c.vector) * np.sign(c.vector.z)
              for c in (s.component('MAG', 'tilt') for s in everything if 'MAG' in s.components)])
inc = np.degrees(np.arcsin(v[:, 2] / np.linalg.norm(v, axis=1)))
full = vecset([vec(*x) for x in v]).fisher_statistics()
only = inclination_only_mean(inc)
print(f"full directions: inc {full['mu'].geo[1]:.1f} alpha95 {full['alpha']:.1f}")
print(f"inclination only: inc {only['inc']:.1f} alpha {only['alpha']:.1f} k {only['k']:.0f}")
InclinationOnlyPlot(everything, 'MAG', flip=True, diagnostic=True).show()
```

<!-- output -->
``` { .text .output }
full directions: inc 48.0 alpha95 2.6
inclination only: inc 48.0 alpha 2.5 k 42
```

![Inclination only: I = 48.0°, k = 42, n = 71](../images/tutorials/paleomagnetism-11.png)
<!-- /output -->

## Saving specimens

`Specimen` and `Sample` have `to_json` for a lossless copy, and a specimen can be written to the PMD and RS3 formats by `to_pmd` and `to_rs3`. `to_rs3` also writes the stored components as Remasoft rows (`C` for lines, `G` for planes), so an interpretation, manual or automatic, survives a round trip with `Specimen.from_rs3(components=True)`; the flags of Remasoft's fit options are kept in the Note column (`O` for `origin=True`, `A` for `anchor="last"`, `OA` for `anchor=True`). The API of the module is listed in the [reference](../api/paleomag.md).

**Next:** [AMS](ams.md).
