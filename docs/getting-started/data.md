# Example data

APSG ships small datasets for learning and testing. They are used in the
tutorials, so you can run every example without your own measurements.

```python
from apsg import data

data.catalog()                 # a table of all datasets
data.info("fold_data")         # description and source of one
fold = data.load("fold_data")  # apsg objects, a dict or a DataFrame
data.path("structures")        # the underlying file
```

`data.fold_data()` is a shortcut for `data.load("fold_data")`.

## What is in it

| Group | Datasets | Contents |
|---|---|---|
| Field measurements | `faults`, `structures`, `structures_wide`, `fold_data` | fault-slip data, lineations and foliations of several sites, a folded area |
| Statistics textbooks | `fisher_1953`, `fle_b2`, `mj_two_samples`, `fisher_1993_b3` … `b12`, `gorleston_wind`, `mallard`, `leukaemia_cases`, `johnson_wehrly`, `tauxe_table_4_2`, `lisle_1989` | published examples with their citations; useful to check results |
| Synthetic spherical and circular | `fisher_k50`, `fisher_weak`, `kent`, `watson_bipolar`, `watson_girdle`, `uniform_sphere`, `two_clusters`, `vonmises_mixture` | seeded random samples with known parameters |
| Tensors | `ams_sites`, `stress_tensors`, `synthetic_faults` | AMS and stress tensors, conjugate faults |
| Paleomagnetism | `pmdata`, `pmdata_sites`, `rs3_components` | demagnetization data (`pmdata` is artificial) and six interpreted specimens |
| AMS | `melechov`, `trebic`, `ams_two_sites`, `ams_table`, `ams_table_no_tensor` (and `_aex`) | measured and synthetic susceptibility data |

The full list, with sources, is in `data.catalog()`. See also the
[data API](../api/data.md).
