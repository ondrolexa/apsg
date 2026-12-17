# Theory

What APSG calculates, the assumptions behind it and the literature it comes from.
The pages are short on purpose: the key equations, the choices the package makes,
and references. For *how to run* a calculation see the
[Tutorials](../tutorials/index.md); for *how the code is organised* see
[Design](../design/index.md).

| Page | Covers |
|---|---|
| [Orientation data](orientation-data.md) | data types, coordinates, projections, density contouring, frames |
| [Spherical statistics](statistics.md) | means, spread, confidence regions, orientation tensor, circular data, rose diagrams |
| [Distributions](distributions.md) | the probability models, fitting, mixtures and weights |
| [Hypothesis tests](hypothesis-tests.md) | uniformity, fit, common mean and concentration |
| [Fabric and eigenvalues](fabric.md) | shape parameters, fabric plots, mean tensors |
| [Deformation](deformation.md) | deformation gradient, polar decomposition, flow, vorticity |
| [Stress and fault slip](stress.md) | stress tensor, Mohr circle, slip and dilation tendency, stress inversion |
| [Paleomagnetism](paleomagnetism.md) | demagnetization, components, means and field tests |
| [AMS](ams.md) | anisotropy of magnetic susceptibility |
| [References](references.md) | the combined bibliography |

!!! note "A calculation is only as good as its assumptions"
    A number computed from a small, biased or polyphase sample is still printed
    with three decimals. Each page says what a method assumes; check those
    assumptions before you interpret the result.
