# Core concepts

Five ideas explain most of APSG.

## Vectors and axes

Everything geometric is built on unit vectors in a north–east–down frame. Some
data have a direction, some do not:

| Kind | Example | Class | `v` and `-v` |
|---|---|---|---|
| vectorial (directed) | paleomagnetic remanence, slip direction | `Vector3` (`vec`) | different |
| axial (undirected) | lineation, pole to a plane | `Lineation`, `Foliation` | the same |

This changes what a calculation means. The angle between two lineations is never
more than 90°, and their mean comes from the orientation tensor, not from adding
the vectors. See [Theory → Orientation data](../theory/orientation-data.md).

## Notation

Measurements go in and come out in one notation, set by `apsg_conf.notation`:

| `notation` | Meaning | Example |
|---|---|---|
| `"dd"` (default) | dip direction / dip, trend / plunge | `fol(120, 40)` |
| `"rhr"` | strike (right-hand rule) / dip | `fol(30, 40)` |
| `"quadrant"` | quadrant text | `fol("N30E,40SE")` |

Change it for a block of code with a context manager, so the setting can't leak:

```python
with apsg_conf_context(notation="rhr"):
    f = fol(30, 40)      # strike 30, dip 40 to the east
```

Only input and display change. The stored vector is the same.

## One item and a set

Every class has a set form that holds many items.

| Single | Set | Alias of the set |
|---|---|---|
| `Vector3` | `Vector3Set` | `vecset` |
| `Lineation` | `LineationSet` | `linset` |
| `Foliation` | `FoliationSet` | `folset` |
| `Pair`, `Fault` | `PairSet`, `FaultSet` | `pairset`, `faultset` |
| `Stress3`, `Ellipsoid` | `Stress3Set`, `EllipsoidSet` | `stressset`, `ellipsoidset` |

`G([...])` picks the set type for you. Sets have a `name`, which plots use in the
legend, and their own statistics.

## Operators

| Operator | Meaning |
|---|---|
| `u @ v` | dot product |
| `u ** v` | cross product (intersection of planes, plane of two lines) |
| `T @ v` | a tensor applied to a feature or vector |
| `abs(v)` | length |
| `-v` | reversed direction |

Composition and transformation always use `@`, never `*`; `*` only scales.

## Saving and loading

Features and sets have `to_json()`, and `feature_from_json()` rebuilds the right
class from the result. Vectors, lineations, foliations and faults also work as [pandas columns](../tutorials/pandas.md)
and in a [database](../tutorials/database.md).

```python
from apsg.feature import feature_from_json

feature_from_json(fol(120, 40).to_json())    # F:120/40
```

**Next:** the [tutorials](../tutorials/index.md), or [Design](../design/index.md)
for how the pieces fit together.
