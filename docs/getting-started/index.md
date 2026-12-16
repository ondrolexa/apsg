# Getting started

APSG is a Python package for structural geologists. It works with the things you
measure in the field and in the lab (foliations, lineations, faults, tensors) as
objects that know their own geometry, and it gives you the statistics and plots
that go with them: stereonets, rose diagrams and fabric diagrams.

## Who it is for

- **Structural and tectonic geologists** with field measurements to plot and average.
- **Paleomagnetists** and **rock magnetists** (demagnetization data, AMS).
- **Teachers and students** who want to see the math behind a stereonet.

You need to know a little Python: variables, lists and function calls. No
geometry or linear algebra is required to start.

## Install

APSG needs Python 3.12 or newer.

```sh
pip install apsg
```

Other ways (conda, optional extras) are on the [installation](../installation.md)
page.

## Where to go next

| You want to | Read |
|---|---|
| make your first stereonet | [Quickstart](quickstart.md) |
| understand how APSG thinks about data | [Core concepts](concepts.md) |
| try it without your own data | [Example data](data.md) |
| follow a topic step by step | [Tutorials](../tutorials/index.md) |
| know how the package is organised | [Design](../design/index.md) |
| know the math and the assumptions | [Theory](../theory/index.md) |
| look up a class or method | [API reference](../api/index.md) |

For interactive work, `iapsg` starts a shell with everything already imported
(the same as `from apsg import *`).
