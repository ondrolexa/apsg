"""``StereoGrid``: density/statistics on a uniform spherical grid.

Deliberately carries no projection/hemisphere concept and returns raw NED
vectors (not apsg ``Lineation`` objects) from ``min_at``/``max_at`` --
apsg's own ``apsg.plotting.StereoGrid`` (``_stereogrid.py``, one level up)
wraps this class and re-wraps those into ``Lineation`` for apsg users.
Projecting and drawing this class's ``values`` is ``StereonetAxes.contour``'s
job (see ``_axes.py``).
"""

import numpy as np

from ._utils import _as_vectors

try:
    import scipy.special

    _HAS_SCIPY = True
except ImportError:  # pragma: no cover
    _HAS_SCIPY = False

__all__ = ["StereoGrid"]

# number of grid x features kernel values computed at once by the Kamb method
_KAMB_CHUNK = 2**22


def _golden_section_spiral(n):
    """``n`` NED unit vectors, Golden Section Spiral -- apsg's
    ``Vector3Set.gss`` (``apsg/feature/_container/_vectorsets.py``), formula copied
    verbatim (isotropic distribution, so the NED axis labeling is moot)."""
    inc = np.pi * (3 - np.sqrt(5))
    off = 2.0 / n
    k = np.arange(n)
    y = k * off - 1.0 + off / 2.0
    r = np.sqrt(np.clip(1.0 - y * y, 0.0, None))
    phi = k * inc
    return np.column_stack([np.cos(phi) * r, y, np.sin(phi) * r])


def _fibonacci_spiral(n):
    """``n`` NED unit vectors, Spherical Fibonacci Spiral -- apsg's
    ``Vector3Set.sfs``, formula copied verbatim."""
    phi = (1.0 + np.sqrt(5)) / 2.0
    i2 = 2 * np.arange(n) - n + 1
    theta = 2 * np.pi * i2 / phi
    sp = i2 / n
    cp = np.sqrt((n + i2) * (n - i2)) / n
    return np.column_stack([cp * np.sin(theta), cp * np.cos(theta), sp])


def _real_sph_harm(n, m, polar, azimuthal):
    """Real spherical harmonic Y_n^m, from the complex form."""
    if hasattr(scipy.special, "sph_harm_y"):
        y_complex = scipy.special.sph_harm_y(n, abs(m), polar, azimuthal)
    else:  # pragma: no cover -- legacy scipy fallback
        y_complex = scipy.special.sph_harm(abs(m), n, azimuthal, polar)
    if m < 0:
        return np.sqrt(2) * y_complex.imag
    if m == 0:
        return y_complex.real
    return np.sqrt(2) * y_complex.real


def _evaluate_odf(coefficients, polar, azimuthal):
    odf_values = np.zeros_like(polar, dtype=float)
    for (n, m), c in coefficients.items():
        odf_values += c * _real_sph_harm(n, m, polar, azimuthal)
    return odf_values


class StereoGrid:
    """Values on a uniform grid of points over the whole sphere -- used to
    calculate continuous functions on the sphere, e.g. a density
    distribution of orientation data, for contour plotting.

    Args:
        grid_n (int): number of grid points. Default 2000 (matches apsg).
        grid_type (str): "gss" (Golden Section Spiral) or "sfs" (Spherical
            Fibonacci Spiral). Default "gss" (matches apsg).
    """

    def __init__(self, grid_n=2000, grid_type="gss"):
        self.grid_n = grid_n
        if grid_type == "gss":
            self.grid = _golden_section_spiral(grid_n)
        elif grid_type == "sfs":
            self.grid = _fibonacci_spiral(grid_n)
        else:
            raise ValueError("grid_type must be 'gss' or 'sfs'")
        self.grid_type = grid_type
        self.values = np.zeros(grid_n, dtype=float)
        self.calculated = False
        self.features = None

    def __repr__(self):
        info = ""
        if self.calculated:
            info = (
                f"\nMaximum: {self.max():.4f} at {self.max_at()}"
                f"\nMinimum: {self.min():.4f} at {self.min_at()}"
            )
        return f"StereoGrid ({self.grid_type}, {self.grid_n} points)" + info

    def min(self):
        """Return the minimum value of the grid."""
        return float(self.values.min())

    def max(self):
        """Return the maximum value of the grid."""
        return float(self.values.max())

    def min_at(self):
        """Return the NED unit vector where the grid is minimal."""
        return self.grid[self.values.argmin()].copy()

    def max_at(self):
        """Return the NED unit vector where the grid is maximal."""
        return self.grid[self.values.argmax()].copy()

    def _spherical_harmonic_z(self, features, k, n_max):
        """Density at the grid points from a spherical harmonic expansion.

        Returned as standard deviations above uniformity, like `_kamb_z`.
        """
        if not _HAS_SCIPY:
            raise ImportError(
                "calculate_density(method='sph') requires scipy; "
                "install it, or use method='kamb' instead"
            )
        n = len(features)
        if n_max is None:
            # match the angular resolution to the Kamb kernel of the same
            # sigma, whose width is about 1 / sqrt(k) radians, i.e. degrees
            # up to about sqrt(k); the factor 1.15 and the 2..40 bounds are
            # this implementation's choice (no literature source recorded)
            n_max = int(2 * round(1.15 * np.sqrt(k)))
            n_max = max(2, min(n_max, 40))
        if n_max % 2 != 0:
            raise ValueError("n_max must be an even integer for axial data.")

        polar_f = np.arccos(np.clip(features[:, 2], -1.0, 1.0))
        azimuthal_f = np.arctan2(features[:, 1], features[:, 0])
        coefficients = {}
        for degree in range(0, n_max + 1, 2):
            # Lanczos sigma factor tapers higher-degree coefficients to
            # suppress Gibbs-phenomenon ringing near concentrated peaks.
            taper = np.sinc(degree / (n_max + 1))
            for m in range(-degree, degree + 1):
                harmonic = _real_sph_harm(degree, m, polar_f, azimuthal_f)
                coefficients[(degree, m)] = taper * np.sum(harmonic) / n

        # normalize to multiples of uniform: mean = 1 exactly, by construction
        y_0_0 = 1.0 / np.sqrt(4 * np.pi)
        mean_value = coefficients[(0, 0)] * y_0_0
        coefficients = {key: c / mean_value for key, c in coefficients.items()}

        polar_g = np.arccos(np.clip(self.grid[:, 2], -1.0, 1.0))
        azimuthal_g = np.arctan2(self.grid[:, 1], self.grid[:, 0])
        density = _evaluate_odf(coefficients, polar_g, azimuthal_g)
        # Converted to "sigma above uniform": under the uniform (null)
        # hypothesis Var[odf(g)] = sum_{l=2,4,...,n_max} weight(l)^2 * (2l+1) / n,
        # the same everywhere on the sphere -- deliberately *not* clipped to
        # >=0 first, this is a genuine two-sided Z.
        null_variance = (
            sum(
                np.sinc(degree / (n_max + 1)) ** 2 * (2 * degree + 1)
                for degree in range(2, n_max + 1, 2)
            )
            / n
        )
        return (density - 1.0) / np.sqrt(null_variance)

    def _kamb_z(self, features, k, sigma):
        """Exponential Kamb counting at the grid points, in standard deviations."""
        n = len(features)
        # scale is Vollmer's (1995) normalizer that makes
        # cnt.sum(axis=1)/scale have SD 1 under the uniform/null
        # distribution -- but its *mean* under that null is `sigma`
        # itself, not 0. Subtracting `sigma` directly gives a proper Z
        # statistic (mean 0, SD 1 under uniform data). Not clipped, for
        # the same reason `sph` isn't.
        scale = np.sqrt(n * (k / 2.0 - 1) / k**2)
        # summed over chunks of features, as the whole grid x features
        # matrix of a large data set doesn't fit in memory
        chunk = max(1, _KAMB_CHUNK // len(self.grid))
        counts = np.zeros(len(self.grid))
        for start in range(0, n, chunk):
            block = features[start : start + chunk]
            counts += np.exp(k * (np.abs(self.grid @ block.T) - 1)).sum(axis=1)
        return counts / scale - sigma

    def calculate_density(self, features, method="sph", **kwargs):
        """Calculate density distribution of vectors from `features`.

        Both methods report the *same* statistic: standard deviations
        above the value expected under a uniform (random) distribution --
        i.e. "level=3" means "3 sigma", regardless of which method
        computed it.

        Args:
            features: array-like of shape (N, 3) -- NED unit vectors (axial
                data, e.g. poles or lines).

        Keyword Args:
            method (str): "sph" for the spherical-harmonics ODF method
                (requires scipy), or "kamb" for the modified-Kamb method
                with exponential smoothing (pure numpy). Default "sph".
            sigma (float): controls how much to smooth, for either method.
                Default 3 (Kamb 1959, Vollmer 1995). For "kamb", sets the
                kernel concentration `k = 2(1 + n/sigma^2)` directly. For
                "sph", determines the auto default for `n_max` (below).
            n_max (int): maximum harmonic degree, i.e. the angular
                resolution (for "sph"). Must be even. Default: derived
                from `sigma` and the sample size. Coefficients are always
                Lanczos-tapered by degree to suppress Gibbs-phenomenon
                ringing.
            trimzero (bool): if True, exact-zero values are bumped to a
                tiny positive number so a zero contour isn't drawn.
                Default True.

        References:
            Kamb, W.B. (1959). Ice petrofabric observations from Blue
                Glacier, Washington, in relation to theory and experiment.
                Journal of Geophysical Research 64, 1891-1909.
            Vollmer, F.W. (1995). C program for automatic contouring of
                spherical orientation data using a modified Kamb method.
                Computers & Geosciences 21, 31-49.
            Lanczos, C. (1956). Applied Analysis. Prentice-Hall (sigma
                factors for damping Gibbs oscillations).
        """
        features = _as_vectors(features)
        n = len(features)
        if n == 0:
            raise ValueError("The density of no data is undefined")
        self.features = features

        sigma = kwargs.get("sigma", None)
        if sigma is None:
            sigma = 3
        k = 2 * (1.0 + n / sigma**2)

        if method == "sph":
            self.values = self._spherical_harmonic_z(features, k, kwargs.get("n_max"))
        elif method == "kamb":
            self.values = self._kamb_z(features, k, sigma)
        else:
            raise ValueError(f"Unknown method {method!r}, expected 'sph' or 'kamb'")

        if kwargs.get("trimzero", True):
            self.values[self.values == 0] = np.finfo(float).tiny
        self.calculated = True

    def apply_func(self, func, *args, **kwargs):
        """Calculate values of a user-defined function on the sphere.

        Args:
            func (callable): called as ``func(grid_point, *args, **kwargs)``
                for each grid point (a NED unit-vector ``(3,)`` array),
                must return a scalar.
        """
        for i in range(self.grid_n):
            self.values[i] = func(self.grid[i], *args, **kwargs)
        self.calculated = True

    def angmech(self, fault_normals, slip_vectors, method="classic", **kwargs):
        """Angelier-Mechler dihedra method for fault-slip data.

        Args:
            fault_normals: array-like of shape (N, 3) -- NED unit vectors,
                normal to each fault plane.
            slip_vectors: array-like of shape (N, 3) -- NED unit vectors,
                slip direction on each fault plane.

        Keyword Args:
            method (str): "classic" assigns +/-1 to individual positions;
                "probability" additionally weights by a maximum-likelihood
                estimate. Default "classic".
        """
        normals = _as_vectors(fault_normals)
        slips = _as_vectors(slip_vectors)
        if len(normals) != len(slips):
            raise ValueError("fault_normals and slip_vectors must be the same length")

        values = np.zeros(self.grid_n, dtype=float)
        for normal, slip in zip(normals, slips):
            dot_n = self.grid @ normal
            dot_l = self.grid @ slip
            dist = 2.0 * (np.sign(dot_n) == np.sign(dot_l)) - 1.0
            if method == "probability":
                lprob = 1 - np.abs(2 * (np.abs(dot_l) - 0.5))
                fprob = 1 - np.abs(2 * (np.abs(dot_n) - 0.5))
                dist = dist * lprob * fprob
            elif method != "classic":
                raise ValueError(
                    f"Unknown method {method!r}, expected 'classic' or 'probability'"
                )
            values += dist
        self.values = values
        self.calculated = True
