# Design overview

This section explains **how APSG is organised and why**. Read it once and the
[API reference](../api/index.md) becomes easy to navigate. For what the
calculations assume, see [Theory](../theory/index.md); for how to do a task, see
the [Tutorials](../tutorials/index.md).

## The idea

A structural measurement is not a pair of numbers. A lineation has no sense of
direction, a fault has a plane, a slip line and a sense, and a stress tensor has
a sign convention. APSG puts that knowledge in the objects, so that
`a.angle(b)` or `a ** b` is right for the kind of data at hand, and builds
statistics and plots on top of them.

## Layers

Each layer depends only on the ones below it.

```mermaid
flowchart BT
    H["apsg.helpers<br/>degree trigonometry, notation"] --> M["apsg.math<br/>Vector, Axial, Matrix"]
    M --> F["apsg.feature<br/>features, sets, tensors, statistics"]
    F --> P["apsg.pandas"]
    F --> D["apsg.database"]
    F --> G["apsg.plotting"]
    G --> PM["apsg.paleomag"]
    PM --> A["apsg.ams"]
```

`apsg.config` holds the global settings, and `apsg.data` the example datasets.

| Layer | Purpose | Page |
|---|---|---|
| `helpers`, `math` | numbers in, numbers out | [Features and sets](features.md) |
| `feature` | geological objects and their collections | [Features and sets](features.md), [Tensors](tensors.md) |
| `feature` (statistics) | distributions and tests | [Distributions and statistics](distributions.md) |
| `plotting`, `config` | stereonets, rose and fabric plots | [Plotting and configuration](plotting.md) |
| `pandas`, `database`, `data` | tables, storage and examples | [Data, pandas and databases](data.md) |
| `paleomag`, `ams` | two specialised fields built on the rest | [Paleomagnetism and AMS](paleomag-ams.md) |

## Principles

- **Objects know their geometry.** Axial and vectorial data are different classes.
- **Every item has a set.** Sets carry the statistics and are what plots draw.
- **Validated at the entrance.** Bad input fails where it is made, not in a plot later.
- **One configuration.** Appearance and conventions live in `apsg_conf`, temporarily
  overridable with `apsg_conf_context`.
- **Explicit conventions.** Notation, stress sign convention and hemisphere are settings you can see.
- **Published methods are cited.** Docstrings give the reference and equation number.

## Where do I find…?

| I need… | Look at |
|---|---|
| to read or print a measurement | [Features and sets](features.md) |
| to compose a deformation | [Tensors](tensors.md) |
| to fit a distribution | [Distributions and statistics](distributions.md) |
| to change the look of a plot | [Plotting and configuration](plotting.md) |
| to store features | [Data, pandas and databases](data.md) |
