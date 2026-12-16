# Data, pandas and databases

## pandas

`apsg.pandas` registers extension types, so a column of a `DataFrame` can hold
vectors, directions, foliations, lineations and faults directly. The accessors
(`df.lin`, `df.fol`, `df.fault`, ...) build feature sets from columns of numbers
and compute statistics per group. See the
[pandas tutorial](../tutorials/pandas.md).

## Databases

Two independent sessions convert to and from features:

| Class | Storage |
|---|---|
| `SDBSession` | a local PySDB `.sdb` SQLite file |
| `WebSDBSession` | a project on a remote websdb server (REST, standard library only) |

See the [database tutorial](../tutorials/database.md).

## Example datasets

`apsg.data` serves small datasets as ready-made objects, with their sources; see
[Getting started → Example data](../getting-started/data.md).

## Where do I find…?

| I need… | Look at |
|---|---|
| the pandas types | [`apsg.pandas`](../api/pandas.md) |
| database methods | [`apsg.database`](../api/database.md) |
