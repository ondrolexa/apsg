# Paleomagnetism and AMS

Two specialised subpackages sit on top of the feature and plotting layers. They
are deliberately **not** imported by `from apsg import *`, so their names don't
crowd the main namespace:

```python
from apsg.paleomag import *
from apsg.ams import *
```

## Paleomagnetism (`apsg.paleomag`)

A `Specimen` is a list of demagnetization steps plus metadata (core orientation,
bedding); a `Sample` is a list of specimens. Readers bring every file format to
one orientation convention. Components are fitted per specimen
(`pca`, or automatically), then averaged and tested per sample (means, fold and
reversal tests, lines and great circles). Plot classes take a `Specimen` or a
`Sample`.

## Anisotropy of magnetic susceptibility (`apsg.ams`)

An `AMSSpecimen` is one tensor with its orientation and bulk susceptibility; an
`AMSSite` is a list of them, with group statistics and bootstrap. Instrument files
of AGICO are read directly. Grain models (Jeffery rotation, March/Willis density)
predict fabrics to compare with measurements.

## Where do I find…?

| I need… | Look at |
|---|---|
| the methods and conventions | [Theory → Paleomagnetism](../theory/paleomagnetism.md), [Theory → AMS](../theory/ams.md) |
| examples | [Paleomagnetism](../tutorials/paleomagnetism.md), [AMS](../tutorials/ams.md) |
| the classes | [`apsg.paleomag`](../api/paleomag.md), [`apsg.ams`](../api/ams.md) |
