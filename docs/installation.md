# Installation

## Requirements

--8<-- "README.md:requirements"

## Install APSG

Install APSG into a separate environment. Pick one of the options below. uv is the default
and the fastest; pip and conda/mamba are alternatives.

### With uv (recommended)

Install [uv](https://docs.astral.sh/uv/), then create a virtual environment and install APSG
into it:

```sh
uv venv
uv pip install apsg
```

Activate the environment on Linux and macOS:

```sh
source .venv/bin/activate
```

On Windows (Command Prompt or PowerShell):

```powershell
.venv\Scripts\activate
```

To include JupyterLab and [openpyxl](https://openpyxl.readthedocs.io/) (needed to read Excel files), use the `lab` extra:

```sh
uv pip install "apsg[lab]"
```

In an existing project with a `pyproject.toml`, add APSG as a dependency instead:

```sh
uv add apsg
```

To use APSG from the command line, install it as a tool. This puts an isolated copy of APSG
on your `PATH`, without activating an environment:

```sh
uv tool install apsg
```

Then start the interactive APSG shell, which runs `from apsg import *` for you:

```sh
iapsg
```

To try the shell without installing, run `uvx --from apsg iapsg`. Add the `lab` extra with
`uv tool install "apsg[lab]"` to include JupyterLab.

### With pip

Create and activate a virtual environment. On Linux and macOS:

```sh
python -m venv .venv
source .venv/bin/activate
```

On Windows (Command Prompt or PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\activate
```

> **Note:** On Windows, PowerShell may refuse to run the activation script. To allow it for
> the current user, run:
>
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

Install the latest stable release from PyPI:

```sh
pip install apsg
```

To include JupyterLab and [openpyxl](https://openpyxl.readthedocs.io/) (needed to read Excel files), use the `lab` extra:

```sh
pip install "apsg[lab]"
```

To upgrade an existing installation without touching its dependencies:

```sh
pip install --upgrade --no-deps apsg
```

To install the master branch from GitHub:

```sh
pip install git+https://github.com/ondrolexa/apsg.git
```

### With conda or mamba

If you already use conda or mamba, add the `conda-forge` channel and create an environment
with APSG:

```sh
conda config --add channels conda-forge
conda create -n apsg python apsg jupyterlab
```

or with mamba:

```sh
mamba create -n apsg python apsg jupyterlab
```

To install APSG into an existing environment, run `conda install apsg` (or
`mamba install apsg`).

### Current release

| Name | Downloads | Version | Platforms |
| --- | --- | --- | --- |
| [![Conda Recipe](https://img.shields.io/badge/recipe-apsg-green.svg)](https://anaconda.org/conda-forge/apsg) | [![Conda Downloads](https://img.shields.io/conda/dn/conda-forge/apsg.svg)](https://anaconda.org/conda-forge/apsg) | [![Conda Version](https://img.shields.io/conda/vn/conda-forge/apsg.svg)](https://anaconda.org/conda-forge/apsg) | [![Conda Platforms](https://img.shields.io/conda/pn/conda-forge/apsg.svg)](https://anaconda.org/conda-forge/apsg) |

### Development install

To work on APSG itself, clone the repository and install it in editable mode with all extras
and development tools:

```sh
git clone https://github.com/ondrolexa/apsg.git
cd apsg
uv sync --all-extras --dev
```

Run the test suite with `uv run pytest`. See [Contributing](contributing.md) for the rest.
