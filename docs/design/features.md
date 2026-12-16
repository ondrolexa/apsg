# Features and sets

## The class tree

```mermaid
flowchart LR
    V["Vector (abstract)"] --> V2["Vector2"] & V3["Vector3"]
    V2 --> A2["Axial2"]
    V3 --> A3["Axial3"]
    A2 --> D["Direction"]
    A3 --> L["Lineation"] & Fo["Foliation"]
    Pa["Pair"] --> Fa["Fault"]
```

- `Vector3` has a sense: `v` and `-v` differ.
- `Lineation` and `Foliation` are **axial**: comparisons use the absolute dot
  product, so the angle between them is at most 90°. A `Foliation` is stored as
  the unit normal of the plane, a `Lineation` as a direction.
- `Pair` links a foliation and a lineation lying in it; `Fault` adds the sense of
  movement.
- `Cone` is a small circle, `Arc` a path between two vectors.

The short names (`lin`, `fol`, `vec`, `pair`, `fault`) are aliases exported by
`apsg`; see the [alias tables](../api/index.md#aliases).

## Coordinates and notation

Components are x = north, y = east, z = down. Geological angles are converted to
and from components in `apsg.helpers`, according to `apsg_conf.notation`
(`"dd"`, `"rhr"` or `"quadrant"`). The setting only changes how a feature is read
and printed, never what is stored.

## Sets

Every single class has a `*Set` class: an iterable with a `name`, built from a
homogeneous list. Sets provide the vectorised versions of the methods of one item
(`angle`, `rotate`) and their own statistics (resultant, orientation tensor,
tests, fitting). `G()` returns the set class matching the data.

Per-item results are plain arrays; results that are again features come back as
the matching set.

## Validation

Coordinates, plunges, dips and matrix coefficients are checked where they enter:
a non-finite value, a plunge outside ±90°, a dip outside 0–180° or a zero axis
raises an error at once.

## Serialisation

`to_json()` produces a dictionary with a `datatype` field, and
`apsg.feature.feature_from_json()` uses it to rebuild the right class.

## Where do I find…?

| I need… | Look at |
|---|---|
| the angle, cross or dot product | the [vector API](../api/math.md) |
| a fault's P and T axes, kinematic plane | `Fault.p`, `.t`, `.m` |
| the resultant or mean of a set | `R()`, `ortensor()` |
