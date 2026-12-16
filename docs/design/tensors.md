# Tensors

All tensors derive from `Matrix2` or `Matrix3`, and are composed and applied with
`@` (`R @ F`, `F @ lin(0, 0)`).

```mermaid
flowchart LR
    M["Matrix3"] --> F["DeformationGradient3"] --> R["Rotation3"]
    M --> L["VelocityGradient3"]
    M --> T["Tensor3"]
    T --> S["Stress3"]
    T --> E["Ellipsoid"] --> O["OrientationTensor3"]
```

(The 2D classes mirror these.)

| Class | What it is | Typical use |
|---|---|---|
| `DeformationGradient` | finite deformation *F* | strain, rotation, flow apophyses |
| `Rotation` | proper orthogonal *F* | rotating data, correcting declination |
| `VelocityGradient` | instantaneous flow *L* | rate, spin, vorticity |
| `Stress` | Cauchy stress | tractions, principal stresses, slip tendency |
| `Ellipsoid` | strain ellipsoid or any symmetric positive tensor | shape parameters, fabric plots |
| `OrientationTensor` | second moment of a set of axes | mean axis, shape of a distribution |

`F` and `L` are linked: `F.velgrad(time)` is its matrix logarithm,
`L.defgrad(time)` its exponential.

## Stress sign convention

A `Stress3` stores the matrix in the mechanical convention (tension positive) and
reads and prints it in `apsg_conf.stress_convention`, which is
`"geological"` (compression positive) by default. Switching the setting never
changes the physical state.

## Sets of tensors

`EllipsoidSet`, `OrientationTensor3Set` and `Stress3Set` add the mean tensor with
confidence ellipses of its principal axes (see [Theory → Fabric](../theory/fabric.md)).

## Where do I find…?

| I need… | Look at |
|---|---|
| strain ratios and shape | `Ellipsoid.Rxy`, `.k`, `.K`, `.lode`, `.T` |
| rotation and stretch of a deformation | `F.R`, `F.U`, `F.V` |
| shear on a fault plane | `Stress3.shear_stress()`, `.slip_tendency()` |
| the equations | [Theory → Deformation](../theory/deformation.md) and [Stress](../theory/stress.md) |
