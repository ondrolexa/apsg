# Deformation

APSG describes **homogeneous** deformation: the same everywhere in the volume
considered.

## Deformation gradient

A material point at $\mathbf X$ moves to $\mathbf x=\mathbf F\mathbf X$. The
matrix $\mathbf F$ (`DeformationGradient3`) contains stretch and rotation
together. It is not a strain measure, because it is not symmetric in general.
Deformations are **composed by multiplication**, and the order matters:

```python
F = F2 @ F1      # F1 happens first
F @ lin(0, 0)    # where a line goes
```

A *passive* marker line rotates to $\mathbf F\mathbf l$; the pole of a passive
plane transforms with $\mathbf F^{-\mathsf T}$.

## Polar decomposition

Every invertible $\mathbf F$ splits uniquely into a rotation and a symmetric
positive-definite stretch,

$$\mathbf F=\mathbf R\mathbf U=\mathbf V\mathbf R,$$

available as `F.R`, `F.U` (right stretch) and `F.V` (left stretch). The strain
ellipsoid in the deformed state is $\mathbf B=\mathbf F\mathbf F^{\mathsf T}$
(`ellipsoid.from_defgrad(F)`); its eigenvectors are the principal axes and the
square roots of its eigenvalues the principal stretches.

!!! warning "R is not the rotation of anything you can see"
    The rotation $\mathbf R$ is neither the orientation of the strain axes nor the
    rotation of a particular material line. For simple shear $\gamma=1$ it is
    26.6°, while the long axis of the strain ellipse sits 31.7° from the shear
    plane.

## Velocity gradient and flow

The instantaneous flow is $\mathbf L=\partial\mathbf v/\partial\mathbf x=\dot{\mathbf F}\mathbf F^{-1}$
(`VelocityGradient3`), split into a rate of deformation and a spin,

$$\mathbf D=\tfrac12(\mathbf L+\mathbf L^{\mathsf T}),\qquad
\mathbf W=\tfrac12(\mathbf L-\mathbf L^{\mathsf T}).$$

`L.rate()` and `L.spin()`. For steady flow, $\mathbf F(t)=\exp(\mathbf L t)$:
`L.defgrad(time)` and `F.velgrad(time)`. Velocity gradients may be added; finite
deformations may not.

## Vorticity

The kinematic vorticity number (Truesdell 1953; Means et al. 1980) is

$$W_k=\lVert\mathbf W\rVert/\lVert\mathbf D\rVert,$$

with Frobenius norms. It is 0 for pure shear (coaxial), 1 for simple shear and
between for general shear. The vorticity vector is $\nabla\times\mathbf v$
(`vorticity_vector`).

## Flow apophyses

The eigenvectors of $\mathbf F$ (or $\mathbf L$) are lines that do not rotate
during a steady deformation. They are returned from the fabric attractor to the
repeller (`flow_apophyses`). A deformation with complex eigenvalues has no real
apophyses and raises an error.

## Strain ratios

`defgrad.from_ratios(Rxy=2, Ryz=3)` gives an isochoric coaxial deformation with
those axial ratios; shape parameters are in [Fabric](fabric.md).

## References

- Means, W.D. (1976). *Stress and Strain*. Springer.
- Means, W.D., Hobbs, B.E., Lister, G.S., Williams, P.F. (1980). Vorticity and
  non-coaxiality in progressive deformations. *Journal of Structural Geology* 2,
  371–378.
- Passchier, C.W. (1997). The fabric attractor. *Journal of Structural Geology*
  19, 113–127.
- Truesdell, C. (1953). Two measures of vorticity. *Journal of Rational
  Mechanics and Analysis* 2, 173–217.
- Davis, J.R., Titus, S.J. (2011). Homogeneous steady deformation: a review of
  computational techniques. *Journal of Structural Geology* 33, 1046–1062.
