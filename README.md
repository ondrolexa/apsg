<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ondrolexa/apsg/master/docs/images/apsg_banner_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ondrolexa/apsg/master/docs/images/apsg_banner_light.svg">
  <img alt="APSG logo" src="https://raw.githubusercontent.com/ondrolexa/apsg/master/docs/images/apsg_banner_light.svg">
</picture>

[![PyPI - Version](https://img.shields.io/pypi/v/apsg)](https://pypi.org/project/apsg)
[![Conda](https://img.shields.io/conda/v/conda-forge/apsg)](https://anaconda.org/conda-forge/apsg)
[![Documentation Status](https://readthedocs.org/projects/apsg/badge/?version=stable)](https://apsg.readthedocs.io/en/stable/?badge=stable)
[![codecov](https://codecov.io/gh/ondrolexa/apsg/graph/badge.svg?token=YKXWmJJHw3)](https://codecov.io/gh/ondrolexa/apsg)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.593586-blue)](https://doi.org/10.5281/zenodo.593586)

APSG is the Python toolbox for structural geologists. Turn lineations, foliations, faults and
stress tensors into beautiful stereonets, rose diagrams and fabric plots in a few lines of code.
Back every interpretation with solid statistics. From a field CSV, a pandas table or your
structural database to publication-ready figures and answers, in minutes.

## Features

- **Orientation data**: lineations, foliations, pairs, faults, cones and arcs, as single
  objects and as sets, with vector algebra and geological notation (dip direction or strike).
- **Plots**: stereonets (Schmidt and Wulff), contours, rose diagrams, Vollmer, Ramsay, Flinn
  and Hsu fabric plots, confidence regions, dihedra and beachballs.
- **Statistics**: Fisher, Kent, Watson, Bingham and other orientation distributions, fitting,
  sampling, hypothesis tests, Bingham mixtures and sampling-bias weights.
- **Tensors and stress**: deformation and velocity gradients, ellipsoids, orientation tensors,
  stress tensors, slip and dilation tendency, fault-slip stress inversion.
- **Paleomagnetism and AMS**: demagnetization data, component analysis, fold and reversal
  tests, anisotropy of magnetic susceptibility (`apsg.paleomag`, `apsg.ams`).
- **Data**: pandas extension types, PySDB and websdb databases, bundled example datasets.

## Installation

<!-- --8<-- [start:requirements] -->
APSG requires Python 3.12 or later. It depends on [NumPy](https://numpy.org/),
[SciPy](https://scipy.org/), [Matplotlib](https://matplotlib.org/),
[SQLAlchemy](https://www.sqlalchemy.org/), [pandas](https://pandas.pydata.org/),
[pygeomag](https://github.com/boxpet/pygeomag). The installers below take care of these.
<!-- --8<-- [end:requirements] -->


```sh
pip install apsg
```

or with conda or uv:

```sh
conda install -c conda-forge apsg
uv add apsg
```

Extras (`apsg[lab]` adds JupyterLab and openpyxl for Excel files) and other options are in the
[installation guide](https://apsg.readthedocs.io/en/stable/installation/).

## Quick start

```python
from apsg import *

f = folset.random_fisher(mean=fol(130, 60))
s = StereoNet()
s.great_circle(f)
s.point(f)
s.contour(f)
s.show()
```

`StereoNet` supports both equal-area (Schmidt, default) and equal-angle (Wulff) projections,
lower and upper hemisphere, and rotating the whole net independently of the plotted data.
Start an interactive shell with `iapsg`, which runs `from apsg import *` for you.

## Documentation

Explore all features of APSG in the [documentation](https://apsg.readthedocs.io), with the
[getting started guide](https://apsg.readthedocs.io/en/stable/getting-started/),
[tutorials](https://apsg.readthedocs.io/en/stable/tutorials/), the
[theory behind the methods](https://apsg.readthedocs.io/en/stable/theory/) and the
[API reference](https://apsg.readthedocs.io/en/stable/api/). See
[CHANGELOG.md](https://github.com/ondrolexa/apsg/blob/master/CHANGELOG.md) for recent updates.

## Citing

If you use APSG in your research, please cite it. The DOI of all versions is
[10.5281/zenodo.593586](https://doi.org/10.5281/zenodo.593586).

## Contributing

Most discussion happens on [GitHub](https://github.com/ondrolexa/apsg). Feel free to open [an issue](https://github.com/ondrolexa/apsg/issues/new) or comment on any open issue or pull request. See [CONTRIBUTING.md](https://github.com/ondrolexa/apsg/blob/master/CONTRIBUTING.md) for more details.

## Donate

APSG is an open-source project, available for free. It took a lot of time and resources to build this software. If you find it useful and want to support its future development, please consider donating.

[![Donate via PayPal](https://www.paypalobjects.com/en_US/i/btn/btn_donateCC_LG.gif)](https://www.paypal.com/cgi-bin/webscr?cmd=_donations&business=QTYZWVUNDUAH8&item_name=APSG+development+donation&currency_code=EUR&source=url)

## License

APSG is free software: you can redistribute it and/or modify it under the terms of the MIT License. A copy of this license is provided in the [LICENSE](https://github.com/ondrolexa/apsg/blob/master/LICENSE) file.
