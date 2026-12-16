# Hypothesis tests

Every test asks one question about a sample and returns the same kind of answer.

The tests return a `TestResult` with `statistic`, `p_value`, `df`,
`critical`, `reject(level)` and `extra`. They are functions of `apsg.feature`
working on arrays, and methods of the feature sets and distributions:

| question | method | test |
|----|----|----|
| uniform directions? | `Vector2Set`/`Vector3Set.uniformity_test()` | Rayleigh, MJ (10.4.4)-(10.4.6) |
| uniform on the circle, any alternative? | `uniformity_test(method=...)` | `"kuiper"` (F93 Table A5), `"watson"` (U², MJ sec. 6.3.5), `"hodges_ajne"` (MJ sec. 6.3.4), `"rao"` (MJ (6.3.45)) |
| uniform axes? | `LineationSet`/`FoliationSet.uniformity_test()` | Bingham, MJ (10.7.1)-(10.7.3) = Lisle (1985) `n I` |
| uniform pairs? | `PairSet.uniformity_test()` | Arnold & Jupp (2013) (5) |
| Fisher model adequate? | `VonMisesFisher.goodness_of_fit(data)` | colatitude `M_E`, longitude `M_U`, FLE (5.15)-(5.16) |
| circular or elliptical contours? | `Kent.score_test(data)` | Kent (1982) (5.5) |
| Watson or Bingham? | `Watson.symmetry_test(data)` | MJ (10.7.8)-(10.7.18) |
| nested models? | `likelihood_ratio_test(d0, d1, data)` | Wilks' theorem |
| common mean direction? | `common_mean_test(*others)` | sphere: Watson (1956) F, McFadden & Lowes (1981), Watson & Debiche (1992); circle: Watson-Williams, uniform scores, two-sample U² (MJ ch. 7-8) |
| common principal axis? | `LineationSet.common_mean_test(*others)` | FLE (7.72)-(7.76), corrected |
| common concentration? | `equal_kappa_test(*others)` | F, MJ (10.5.3); Bartlett, MJ (10.6.21) |
| isotropic mean tensor? | `EllipsoidSet.mean_tensor()["anisotropy_test"]` | Jelínek (1978) (44)-(46) |

```pycon
>>> lins.uniformity_test().reject()
>>> fols.common_mean_test(other_fols).p_value
>>> vecs.equal_kappa_test(other_vecs)
```

Some printed formulas the tests follow deviate from a source, where the
source is in error: FLE's `M_E`, `M_U` constants are the original ones
(MJ misquotes them), the Watson & Debiche statistic has its factor 2, and the
axial common-mean test drops the spurious factor 2 Watson (1983) introduced
into FLE's `g`.


## Choosing and reading a test

- State the null hypothesis before looking at the data. A small `p_value` rejects
  it; a large one does **not** prove it.
- Match the test to the data type. The Rayleigh test is for directed data and
  misses a bipolar cluster of axes; use the Bingham test for axes.
- Tests that assume a Fisher or Watson model should be preceded by a goodness of
  fit check.
- With very small samples the asymptotic p-values are approximate. Tests of the
  circle offer exact or simulated alternatives (`hodges_ajne`, `rao`).

## References

The sources are cited above with equation numbers; the full list is in
[References](references.md). MJ: Mardia & Jupp (2000); FLE: Fisher, Lewis &
Embleton (1987); F93: Fisher (1993).
