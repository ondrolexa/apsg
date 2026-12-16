# Plotting and configuration

## Plot classes

| Class | Draws |
|---|---|
| `StereoNet` (`quicknet()`) | equal-area (Schmidt) or equal-angle (Wulff) net |
| `RosePlot` | rose diagram, density and confidence interval of 2D data |
| `VollmerPlot`, `RamsayPlot`, `FlinnPlot`, `HsuPlot` | fabric and strain diagrams |
| `FisherQQPlot` | goodness of fit of the Fisher distribution |

Each plot collects artists (`point`, `great_circle`, `contour`, ...) and renders
them at `show()`, `savefig()` or `render2fig()` on a figure or subfigure of your
own.

## Configuration

Appearance is not spread over keyword arguments: every artist has a dataclass in
`apsg_conf` (`apsg_conf.stereonet_point`, `apsg_conf.roseplot_bar`, ...).
Keyword arguments of a call override a copy of it, and both are checked, so a bad
value fails at the call, not at render.

```python
apsg_conf.stereonet_point.ms = 4                 # for the session

with apsg_conf_context(notation="rhr"):          # for one block
    print(fol(30, 40))
```

## Hemisphere and rotation

For axial data, switching to the upper hemisphere is a 180° rotation about the
vertical. A true vector is not equivalent to its antipode, so `vector()` shows the
opposite end with an open marker instead. `rotation` tilts the whole net and is
independent of the hemisphere.

## Contouring

Densities are computed on a grid (`StereoGrid`): from data (modified Kamb contouring by
default, or spherical harmonics with `method="sph"`), from a function or from a fitted
distribution (`density()`).

## Where do I find…?

| I need… | Look at |
|---|---|
| all settings | [`apsg.config`](../api/config.md) |
| all artists | [`apsg.plotting`](../api/plotting.md) |
| examples | [Stereonet](../tutorials/stereonet.md), [Fabric plots](../tutorials/fabric-plots.md) |
