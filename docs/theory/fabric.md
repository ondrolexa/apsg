# Fabric and eigenvalues

A set of axes, or a strain or susceptibility tensor, is summarised by its three
eigenvalues. APSG orders them $E_1\ge E_2\ge E_3$; for an orientation tensor they
sum to 1. Principal stretches are $S_i=\sqrt{E_i}$.

## Shape of a distribution of lines

| Pattern | Eigenvalues | Fabric |
|---|---|---|
| point cluster | $E_1>E_2\approx E_3$ | L |
| great-circle girdle | $E_1\approx E_2>E_3$ | S |
| uniform | all about 1/3 | none |

For **poles to planes** cluster and girdle swap their meaning.

**Vollmer (1990)** splits a distribution into point, girdle and random parts,
which sum to 1 and plot on a triangle (`VollmerPlot`):

$$P=E_1-E_2,\qquad G=2(E_2-E_3),\qquad R=3E_3.$$

**Woodcock (1977)** uses the logarithms of eigenvalue ratios. The shape
$K=\ln(E_1/E_2)/\ln(E_2/E_3)$ separates clusters ($K>1$) from girdles
($K<1$) and the strength $C=\ln(E_1/E_3)$ says how strong the preference is
(`ortensor.shape`, `.strength`).

**Lisle (1985)** intensity $I=\tfrac{15}{2}\sum(E_i-\tfrac13)^2$
(`.Intensity`); under uniformity $nI$ is approximately $\chi^2_5$, which is the
Bingham uniformity test.

## Shape of an ellipsoid

With stretches $S_1\ge S_2\ge S_3$ and natural strains $e_i=\ln S_i$:

| Parameter | Definition | Meaning | Property |
|---|---|---|---|
| $R_{XY}$, $R_{YZ}$ | $S_1/S_2$, $S_2/S_3$ | axial ratios | `Rxy`, `Ryz` |
| Flinn $k$ | $(R_{XY}-1)/(R_{YZ}-1)$ | $<1$ oblate, $>1$ prolate | `k` |
| Ramsay $K$ | $(e_1-e_2)/(e_2-e_3)$ | same, on the log plot | `K` |
| Lode $\nu$ | $(2e_2-e_1-e_3)/(e_1-e_3)$ | $-1$ prolate, $+1$ oblate | `lode`, `T` |
| octahedral strain | $\gamma_o=\tfrac23\sqrt{e_{12}^2+e_{23}^2+e_{13}^2}$, $\varepsilon_o=\tfrac{\sqrt3}{2}\gamma_o$ | strain intensity (Nadai) | `goct`, `eoct` |

Here $e_{ij}=e_i-e_j$. $T$ (Jelínek 1981) equals the Lode parameter.

The plots are:

- **Flinn** (`FlinnPlot`): $R_{XY}$ against $R_{YZ}$; the diagonal is plane strain.
- **Ramsay** (`RamsayPlot`): the same with natural strains, which spreads high
  strain evenly.
- **Hsu** (`HsuPlot`): polar plot of the Lode parameter and strain intensity.
- **Vollmer** (`VollmerPlot`): the point–girdle–random triangle.

!!! warning "Susceptibility is not strain"
    For a susceptibility tensor the principal values are used directly (not their
    square roots), so Jelínek's $P_j$ is computed differently from
    `Ellipsoid.P_j`; see [AMS](ams.md).

## Mean of tensors (Jelínek 1978)

The mean tensor of a sample has confidence ellipses on its principal axes from the
first-order perturbation method of Jelínek (1978), after Hext (1963). Each tensor
is rotated to the principal frame of the mean; the tilt of principal axis $i$
towards $j$ is approximately $K_{ij}/(k_i-k_j)$, and Hotelling's $T^2$ on those
tilts gives the ellipse. Options:

- `normalize=True` divides each tensor by $|\mathrm{tr}|/3$ (impossible for a
  zero-trace, deviatoric, tensor).
- `anisoft=True` adds the factor $(n-1)/n$ used by the jelinekstat and TomoFab
  packages. It reproduces their values but shrinks the ellipses and lowers their
  coverage below the nominal level.

The same test of the deviatoric components gives `anisotropy_test`.

## References

- Jelínek, V. (1978). *Studia Geophysica et Geodaetica* 22, 50–62.
- Jelínek, V. (1981). *Tectonophysics* 79, T63–T67.
- Lisle, R.J. (1985). *Journal of Structural Geology* 7, 115–117.
- Nadai, A. (1963). *Theory of Flow and Fracture of Solids*, vol. 2. McGraw-Hill.
- Vollmer, F.W. (1990). An application of eigenvalue methods to structural domain
  analysis. *Geological Society of America Bulletin* 102, 786–791.
- Woodcock, N.H. (1977). *Geological Society of America Bulletin* 88, 1231–1236.
