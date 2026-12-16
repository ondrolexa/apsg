# Paleomagnetism

A rock records the direction of the Earth's field when it acquires a remanent
magnetization. Later events add further components. Paleomagnetic analysis
separates the components, averages them and tests *when* each was acquired.

## Coordinates

Magnetization is measured in **specimen** coordinates and rotated on demand into
**geographic** (in situ, from the core azimuth and hade) and **tilt-corrected**
coordinates (bedding restored to horizontal). Bedding is stored as the normal
pointing to the stratigraphic top, so overturned beds are handled. Each file
format is converted to this one convention, and the readers warn if the
orientation does not reproduce the directions printed in the file.

## Demagnetization and components

Heating or alternating fields remove the magnetization step by step. A component
that decays to the origin of the Zijderveld diagram is a straight segment pointing
to it. Components are fitted by principal component analysis (Kirschvink 1980):

| Fit | Meaning |
|---|---|
| free line | first eigenvector of the scatter of the steps about their centre |
| anchored (`anchor=True`) | forced through the origin |
| `origin=True` | origin added as one more data point |
| `anchor="last"` | line pivoting on the last selected step |
| `kind="plane"` | great circle, described by its pole |

The **maximum angular deviation** (MAD) measures the scatter about the line; below
5–10° the direction is well defined. The **deviation angle** (DANG) is the angle
between the line and the direction from the origin to the centre of the steps; a
small DANG shows that the component decays to the origin.

Automatic selection (`find_component`, `find_components`) searches all windows of
consecutive steps. It is a heuristic: compared with manual picks of weak
sediments the characteristic component agreed within 5° in about half of the
specimens, so check the picks on Zijderveld diagrams.

## Means of lines and great circles

A site mean is a Fisher mean of the line components
([Spherical statistics](statistics.md)). When a component cannot be isolated, the
demagnetization path follows a great circle toward it. McFadden and McElhinny
(1988) combine both: each circle contributes its point closest to the mean,
iterated to convergence, with $k=(2M+N-2)/\left(2(M+N-R)\right)$ for $M$ lines and
$N$ circles. `bailey_halls_mean` gives the maximum likelihood solution with a
confidence ellipse (Bailey and Halls 1984). Great circles from two populations
alone give a biased mean (Schmidt 1985), so include direct observations.

## Field tests

**Fold test.** A magnetization older than the tilting agrees between sites after
the tilt correction; a younger one agrees before it.

- Tauxe and Watson (1994), `Sample.fold_test`: the percentage of untilting that
  maximises the largest eigenvalue $\tau_1$, bootstrapped. An interval that
  includes 100 % supports a pre-folding magnetization, one about 0 % a
  post-folding one. Polarity does not matter.
- McFadden (1990): correlates the deviations of site mean directions with the
  effect of tilting. The statistic $\xi$ is compared with a critical value from
  Lord's (1948) distribution. It needs a single polarity, so reversed directions
  are turned to their antipodes.

**Reversal test.** Directions averaged over enough time are antipodal in the two
polarities. The test asks whether the normal and the flipped reversed directions
share a mean, by Watson's (1956) test or by bootstrap intervals of the mean's
components (Tauxe 2003). The sought result is that the difference is **not**
significant. It assumes Fisher distributed modes; `FisherQQPlot` checks that.

## Poles and inclination-only data

The virtual geomagnetic pole is the north pole of the geocentric dipole that would
produce the observed direction. The paleolatitude $\lambda$ follows from the
inclination, $\tan I=2\tan\lambda$. Poles are computed for one polarity, or per
site.

When declinations are unknown, `inclination_only_mean` gives the mean inclination
of Fisher distributed directions (McFadden and Reid 1982; `method="arason_levi"`
is the exact likelihood).

## References

- Bailey, R.C., Halls, H.C. (1984). *Journal of Geophysics* 54, 174–182.
- Kirschvink, J.L. (1980). *Geophysical Journal of the Royal Astronomical Society*
  62, 699–718.
- McFadden, P.L. (1990). *Geophysical Journal International* 103, 163–169.
- McFadden, P.L., McElhinny, M.W. (1988). *Earth and Planetary Science Letters* 87,
  161–172.
- McFadden, P.L., Reid, A.B. (1982). *Geophysical Journal of the Royal
  Astronomical Society* 69, 307–319.
- Tauxe, L. (2003). *Paleomagnetic Principles and Practice*. Kluwer.
- Tauxe, L., Watson, G.S. (1994). *Earth and Planetary Science Letters* 122,
  331–341.
