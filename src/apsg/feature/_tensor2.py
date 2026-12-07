import math

import numpy as np
from scipy import linalg as spla

from apsg.config import apsg_conf, stress_sign
from apsg.helpers._math import atan2d, cosd, sind
from apsg.math._matrix import Matrix2, rounded
from apsg.math._vector import Vector2


class DeformationGradient2(Matrix2):
    """
    The class to represent 2D deformation gradient tensor.

    Args:
        a (2x2 array_like): Input data, that can be converted to
            2x2 2D array. This includes lists, tuples and ndarrays.

    Returns:
        DeformationGradient2: 2D deformation gradient tensor.

    Examples:
        >>> F = defgrad2(np.diag([2, 0.5]))
    """

    @classmethod
    def from_comp(cls, **kwargs):
        """Return ``DeformationGradient2`` defined by individual components.
        Default is zero tensor.

        Keyword Args:
            xx (float): tensor component F_xx
            xy (float): tensor component F_xy
            yx (float): tensor component F_yx
            yy (float): tensor component F_yy

        Examples:
            >>> F = defgrad2.from_comp(xy=2)
            >>> F
            DeformationGradient2
            [[1. 2.]
             [0. 1.]]

        """
        xx = kwargs.get("xx", 1)
        xy = kwargs.get("xy", 0)
        yx = kwargs.get("yx", 0)
        yy = kwargs.get("yy", 1)
        return cls([[xx, xy], [yx, yy]])

    @classmethod
    def from_ratio(cls, R=1):
        """Return isochoric ``DeformationGradient2`` tensor with axial stretches defined by strain ratio.
        Default is identity tensor.

        Keyword Args:
            R (float): strain ratio

        Examples:
            >>> F = defgrad2.from_ratio(R=4)
            >> F
            DeformationGradient2
            [[2.  0. ]
             [0.  0.5]]

        """

        if R < 1:
            raise ValueError("R must be greater than or equal to 1.")

        return cls.from_comp(xx=R ** (1 / 2), yy=R ** (-1 / 2))

    def is_rotation(self):
        """Return True if DeformationGradient3 is rotation."""
        return np.allclose(np.dot(np.transpose(self), self), np.eye(2)) & np.allclose(
            1, np.linalg.det(self)
        )

    @property
    def R(self):
        """Return rotation part of ``DeformationGradient2`` from polar decomposition."""
        R, _ = spla.polar(self)
        return Rotation2(R)

    @property
    def U(self):
        """Return stretching part of ``DeformationGradient2`` from right polar decomposition."""
        _, U = spla.polar(self, "right")
        return DeformationGradient2(U)

    @property
    def V(self):
        """Return stretching part of ``DeformationGradient2`` from left polar decomposition."""
        _, V = spla.polar(self, "left")
        return DeformationGradient2(V)

    def velgrad(self, time=1):
        """Return ``VelocityGradient2`` for given time."""
        return VelocityGradient2(spla.logm(np.asarray(self)) / time)

    @classmethod
    def from_ellipse(cls, E, form="left", R=None) -> "DeformationGradient2":
        """
        Return ``DeformationGradient2`` recovered from a finite strain ellipse up to
        a rotational ambiguity, as F = Q @ D @ R (form 'left'/'B', the Finger tensor
        FFᵀ, e.g. from ``Ellipse.from_defgrad``) or F = R @ D @ Qᵗ (form 'right'/'C',
        the Green's tensor FᵗF), where Q and D come from the eigendecomposition of E
        (Flinn, 1979; Davis and Titus, 2011).

        Args:
            E (Ellipse): finite strain ellipse.
            form: 'left' or 'B' for the Finger tensor FFᵀ (default), 'right' or 'C'
                  for the Green's tensor FᵗF.

        Keyword Args:
            R (Rotation2): rotation resolving the ambiguity, to be determined from
                independent data. Default None gives the simplest, purely coaxial
                solution F = Q @ D @ Qᵗ (a symmetric stretch, no rotation).

        Returns:
            DeformationGradient2: recovered ``DeformationGradient2``.
        """
        if form not in ("left", "B", "right", "C"):
            raise TypeError("Wrong form argument")
        Q = np.column_stack(E.eigenvectors())
        D = np.diag(np.sqrt(E.eigenvalues()))
        if R is None:
            # symmetric, so the left and right forms coincide
            return cls(Q @ D @ Q.T)
        if form in ("left", "B"):
            return cls(Q @ D @ np.asarray(R))
        else:
            return cls(np.asarray(R) @ D @ Q.T)


class Rotation2(DeformationGradient2):
    """
    The class to represent 2D rotation matrix.

    Args:
        a (2x2 array_like): Input data, that can be converted to
            2x2 2D array. This includes lists, tuples and ndarrays.

    Returns:
        Rotation2: 2D rotation matrix.

    Examples:
        >>> R = rotation2.from_angle(lin(120, 60), 50)
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not np.allclose(np.dot(np.transpose(self), self), np.eye(2)):
            raise ValueError("Rotation2 must be orthogonal (R.T @ R == I)")
        det = np.linalg.det(self)
        if det < 0:  # +-1 for an orthogonal matrix
            raise ValueError(
                f"Rotation2 must be a proper rotation (det == 1), got det {det:.3g}: "
                "a reflection is not a rotation"
            )

    def _derive(self, coefs):
        # products such as R @ F or R + R are rotations only when orthogonal
        if (
            np.allclose(np.dot(np.transpose(coefs), coefs), np.eye(2))
            and np.linalg.det(coefs) > 0
        ):
            return type(self)._from_canonical(coefs)
        return DeformationGradient2._from_canonical(coefs)

    def angle(self):
        """Return rotation angle."""
        return atan2d(self[1, 0], self[0, 0])

    @classmethod
    def from_angle(cls, theta):
        """Return ``Rotation2`` representing rotation by angle theta.

        Args:
            theta: Angle of rotation in degrees

        Examples:
            >>> F = rotation2.from_angle(45)
            >>> F
            Rotation2
            [[ 0.707 -0.707]
             [ 0.707  0.707]]

        """

        c, s = cosd(theta), sind(theta)
        return cls([[c, -s], [s, c]])

    @classmethod
    def from_two_vectors(cls, v1, v2):
        """Return ``rotation2`` representing rotation around axis perpendicular
        to both vectors and rotate v1 to v2.

        Args:
            v1: ``Vector2`` like object
            v2: ``Vector2`` like object

        Examples:
            >>> F = rotation2.from_two_vectors(vec2(1, 1), vec2(0, 1))
            >>> F
            Rotation2
            [[ 0.707 -0.707]
             [ 0.707  0.707]]

        """
        try:
            v1 = Vector2(v1)
        except (TypeError, ValueError) as err:
            raise TypeError(
                "Unsupported first argument for from_two_vectors. Expecting Vector2"
            ) from err
        try:
            v2 = Vector2(v2)
        except (TypeError, ValueError) as err:
            raise TypeError(
                "Unsupported second argument for from_two_vectors. Expecting Vector2"
            ) from err
        return cls.from_angle(v1.angle(v2))


class VelocityGradient2(Matrix2):
    """
    The class to represent 2D velocity gradient tensor.

    Args:
        a (2x2 array_like): Input data, that can be converted to
            2x2 2D array. This includes lists, tuples and ndarrays.

    Returns:
        VelocityGradient2: 2D velocity gradient tensor.

    Examples:
        >>> L = velgrad2(np.diag([0.1, -0.1]))

    """

    @classmethod
    def from_comp(cls, **kwargs):
        """Return ``VelocityGradient2`` defined by individual components.
        Default is zero tensor.

        Keyword Args:
            xx (float): tensor component L_xx
            xy (float): tensor component L_xy
            yx (float): tensor component L_yx
            yy (float): tensor component L_yy

        Examples:
            >>> L = velgrad2.from_comp(xy=2)
            >>> L
            VelocityGradient2
            [[0. 2.]
             [0. 0.]]

        """
        xx = kwargs.get("xx", 0)
        xy = kwargs.get("xy", 0)
        yx = kwargs.get("yx", 0)
        yy = kwargs.get("yy", 0)
        return cls([[xx, xy], [yx, yy]])

    def defgrad(self, time=1, steps=1):
        """
        Return ``DeformationGradient2`` tensor accumulated after given time.

        Keyword Args:
            time (float): time of deformation. Default 1
            steps (int): when bigger than 1, will return a list
                         of ``DeformationGradient2`` tensors for each timestep.

        Returns:
            DeformationGradient2: ``DeformationGradient2`` tensor accumulated after given time.
        """
        if steps > 1:  # FIX once container for matrix will be implemented
            return [
                DeformationGradient2(spla.expm(np.asarray(self) * t))
                for t in np.linspace(0, time, steps)
            ]
        else:
            return DeformationGradient2(spla.expm(np.asarray(self) * time))

    def rate(self):
        """Return rate of deformation tensor."""

        return type(self)((self + self.T) / 2)

    def spin(self):
        """Return spin tensor."""

        return type(self)((self - self.T) / 2)

    @property
    def vorticity_scalar(self) -> float:
        """Return the vorticity scalar, the magnitude of the out-of-plane vorticity (Means et al., 1980)."""
        W = self.spin()
        return abs(2 * W.yx)


class Tensor2(Matrix2):
    @property
    def _eig(self):
        if "eig" not in self._cache:
            evals, evecs = np.linalg.eigh(np.asarray(self._coefs))
            idx = evals.argsort()[::-1]
            evals = evals[idx]
            evals[np.isclose(evals, np.zeros_like(evals))] = 0
            evecs = evecs[:, idx]
            self._cache["eig"] = evals, evecs
        return self._cache["eig"]


class Stress2(Tensor2):
    """
    The class to represent 2D stress tensor.

    Sign convention is set by ``apsg_conf.stress_convention``. The default
    ``"geological"`` convention is compression positive (normal stress is
    positive for compression, the opposite of the continuum-mechanics
    convention). ``"mechanical"`` is tension positive. The constructor, the
    ``from_*`` methods and all reported values (principal stresses, invariants,
    normal stress, eigenvalues, ``repr``) follow the active convention. The
    internal matrix, returned by ``np.asarray()``, indexing and ``to_json()``,
    is always the mechanical (tension-positive) one.

    Principal stresses are ordered from most compressive: ``E1`` (also
    ``sigma1``) is the most compressive and ``E2`` (``sigma2``) the least
    compressive (most tensile). Their orientations are available as
    ``V1``/``sigma1dir`` and ``V2``/``sigma2dir``.

    The traction vector of ``cauchy()`` and ``stress_comp()`` is the physical
    (tension-positive) Cauchy traction, ``σ·n``, in both conventions.

    Args:
        a (2x2 array_like): Input data, that can be converted to
            2x2 2D array. This includes lists, tuples and ndarrays.

    Returns:
        Stress2: 2D stress tensor.

    Examples:
        >>> S = Stress2([[8, 0], [0, 1]])

    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # public input is in the active convention, stored internally as mechanical
        sign = stress_sign()
        self._coefs = tuple(tuple(sign * float(v) for v in row) for row in self._coefs)

    @classmethod
    def _from_canonical(cls, coefs, **kwargs):
        obj = cls.__new__(cls)
        Matrix2.__init__(obj, coefs, **kwargs)
        return obj

    def __repr__(self):
        n = apsg_conf.ndigits
        return f"{self.label()}\n{rounded(stress_sign() * np.asarray(self), n)!s}"

    def to_json(self):
        """Return as JSON dict, marked as mechanical sign convention."""
        obj = super().to_json()
        obj["stress_convention"] = "mechanical"
        return obj

    def _component(self, i, j):
        return stress_sign() * self._coefs[i][j]

    @property
    def _eig(self):
        # cache the canonical decomposition (ascending, so E1 is the most
        # compressive); the convention sign is applied on every access
        if "eig" not in self._cache:
            evals, evecs = np.linalg.eigh(np.asarray(self._coefs, dtype=float))
            evals[np.isclose(evals, np.zeros_like(evals))] = 0
            self._cache["eig"] = evals, evecs
        evals, evecs = self._cache["eig"]
        return stress_sign() * evals, evecs

    @classmethod
    def from_comp(cls, **kwargs):
        """
        Return ``Stress2`` tensor. Default is zero tensor.

        Note that stress tensor must be symmetrical.

        Keyword Args:
            xx, xy|yx, yy (float): tensor components

        Examples:
            >>> S = stress2.from_comp(xx=5, yy=2, xy=1)
            >>> S
            Stress2
            [[5. 1.]
             [1. 2.]]
        """
        xx = kwargs.get("xx", 0)
        xy = kwargs.get("xy", kwargs.get("yx", 0))
        yy = kwargs.get("yy", 0)
        return cls([[xx, xy], [xy, yy]])

    @property
    def mean_stress(self):
        """
        Mean stress.
        """

        return self.I1 / 2

    @property
    def hydrostatic(self):
        """
        Mean hydrostatic stress tensor component.
        """

        return type(self)(np.diag(self.mean_stress * np.ones(2)))

    @property
    def deviatoric(self):
        """
        A stress deviator tensor component.
        """

        return self - self.hydrostatic

    @property
    def sigma1(self):
        """
        A maximum principal stress (max compressive).
        """

        return self.E1

    @property
    def sigma2(self):
        """
        A minimum principal stress.
        """

        return self.E2

    @property
    def sigma1dir(self):
        """
        Return unit length vector in direction of maximum
        principal stress (max compressive).
        """

        return self.V1

    @property
    def sigma2dir(self):
        """
        Return unit length vector in direction of minimum
        principal stress.
        """

        return self.V2

    @property
    def sigma1vec(self):
        """
        Return maximum principal stress vector (max compressive).
        """

        return self.E1 * self.V1

    @property
    def sigma2vec(self):
        """
        Return minimum principal stress vector.
        """

        return self.E2 * self.V2

    @property
    def I1(self):
        """
        First invariant.
        """

        return stress_sign() * float(np.trace(self))

    @property
    def I2(self):
        """
        Second invariant.
        """

        return float((self.I1**2 - np.trace(self**2)) / 2)

    @property
    def I3(self):
        """
        Third invariant.
        """

        return self.det

    @property
    def diagonalized(self):
        """
        Returns diagonalized Stress tensor and orthogonal matrix R, which transforms actual
        coordinate system to the principal one.
        """
        ev = self.eigenvectors()
        return (
            type(self)(np.diag(self.eigenvalues())),
            DeformationGradient2(np.array([v._coords for v in ev])),
        )

    def cauchy(self, n):
        """
        Return physical (tension-positive) Cauchy traction vector ``σ·n`` on
        plane given by normal vector, independent of ``stress_convention``.

        Args:
            n: normal given as ``Vector2`` object

        Examples:
            >>> S = stress2.from_comp(xx=5, yy=2, xy=1)
            >>> S.cauchy(vec2(1, 1))
            Vector2(-4.243, -2.121)

        Returns:
            Vector2: physical traction vector on plane given by normal vector.
        """

        return Vector2(np.dot(self, n.normalized()))

    def stress_comp(self, n):
        """
        Return normal and shear traction ``Vector2`` components on plane given
        by normal vector, in the physical (tension-positive) sign convention
        of ``cauchy()``.

        Returns:
            tuple: normal and shear traction ``Vector2`` components.
        """

        t = self.cauchy(n)
        sn = t.proj(n)

        return sn, t - sn

    def normal_stress(self, n):
        """
        Return normal stress magnitude on plane given by normal vector.
        Follows ``apsg_conf.stress_convention``: positive for compression
        with the default ``"geological"`` convention.

        Returns:
            float: normal stress magnitude on plane given by normal vector.
        """

        return stress_sign() * float(np.dot(n.normalized(), self.cauchy(n)))

    def shear_stress(self, n):
        """
        Return shear stress magnitude on plane given by normal vector.

        Returns:
            float: shear stress magnitude on plane given by normal vector.
        """

        _sn, tau = self.stress_comp(n)
        return abs(tau)

    def signed_shear_stress(self, n):
        """
        Return signed shear stress magnitude on plane given by normal vector.

        The sign is that of the physical (tension-positive) traction along the
        tangent obtained by rotating the normal by +90 degrees, so its magnitude
        equals ``shear_stress()``. Independent of ``stress_convention``.

        Returns:
            float: signed shear stress magnitude on plane given by normal vector.
        """
        _sn, tau = self.stress_comp(n)
        nn = np.asarray(n.normalized())
        return float(np.dot(np.asarray(tau), [-nn[1], nn[0]]))


class Ellipse(Tensor2):
    """
    The class to represent 2D ellipse.

    See following methods and properties for additional operations.

    Args:
        matrix (2x2 array_like): Input data, that can be converted to
               2x2 2D matrix. This includes lists, tuples and ndarrays.

    Returns:
        Ellipse: 2D ellipse object.

    Examples:
        >>> E = ellipse([[8, 0], [0, 2]])
        >>> E
        Ellipse
        [[8. 0.]
         [0. 2.]]
        (ar:2, ori:0)

    """

    def __repr__(self) -> str:
        return (
            f"{Matrix2.__repr__(self)}\n(ar:{self.ar:.3g}, ori:{self.orientation:.3g})"
        )

    @classmethod
    def from_defgrad(cls, F, form="left", **kwargs) -> "Ellipse":
        """
        Return deformation tensor from ``Defgrad2``.

        Args:
            form: 'left' or 'B' for left Cauchy–Green deformation tensor or
                  Finger deformation tensor
                  'right' or 'C' for right Cauchy–Green deformation tensor or
                  Green's deformation tensor.
                  Default is 'left'.

        Returns:
            Ellipse: deformation tensor from ``Defgrad2``.
        """
        if form in ("left", "B"):
            return cls(np.dot(F, np.transpose(F)), **kwargs)
        elif form in ("right", "C"):
            return cls(np.dot(np.transpose(F), F), **kwargs)
        else:
            raise TypeError("Wrong form argument")

    @classmethod
    def from_stretch(cls, x=1, y=1, **kwargs) -> "Ellipse":
        """
        Return diagonal tensor defined by magnitudes of principal stretches.
        """
        return cls([[x * x, 0], [0, y * y]], **kwargs)

    @classmethod
    def from_ratio(cls, R=1, **kwargs) -> "Ellipse":
        """
        Return diagonal tensor defined by axial ratio.
        """
        if R < 1:
            raise ValueError("R must be greater than or equal to 1.")
        return cls.from_stretch(R**0.5, R**-0.5, **kwargs)

    @property
    def S1(self) -> float:
        """
        Return the maximum  principal stretch.
        """
        return math.sqrt(self.E1)

    @property
    def S2(self) -> float:
        """
        Return the minimum principal stretch.
        """
        return math.sqrt(self.E2)

    @property
    def e1(self) -> float:
        """
        Return the maximum natural principal strain.
        """
        return math.log(self.S1)

    @property
    def e2(self) -> float:
        """
        Return the minimum natural principal strain.
        """
        return math.log(self.S2)

    @property
    def ar(self) -> float:
        """
        Return the ellipse axial ratio.
        """
        return self.S1 / self.S2 if self.S2 != 0 else float("inf")

    @property
    def orientation(self):
        """
        Return the orientation of the maximum eigenvector.
        """
        return self.V1.direction % 180

    @property
    def e12(self) -> float:
        """
        Return the difference between natural principal strains.
        """
        return self.e1 - self.e2

    def defgrad(self, form="left", R=None) -> "DeformationGradient2":
        """
        Return ``DeformationGradient2`` recovered from this ellipse, inverse of
        ``Ellipse.from_defgrad``.

        See Also:
            DeformationGradient2.from_ellipse
        """
        return DeformationGradient2.from_ellipse(self, form=form, R=R)


class OrientationTensor2(Ellipse):
    """
    Represents an 2D orientation tensor, which characterize data distribution
    using eigenvalue method. See (Watson 1966, Scheidegger 1965).

    See following methods and properties for additional operations.

    Args:
        matrix (2x2 array_like): Input data, that can be converted to
               2x2 2D matrix. This includes lists, tuples and ndarrays.
               Array could be also ``Group`` (for backward compatibility)

    Returns:
        OrientationTensor2: 2D orientation tensor object.

    Examples:
        >>> v = vec2set.random(n=1000)
        >>> ot = v.ortensor()
        >>> ot
        OrientationTensor2
        [[ 0.502 -0.011]
         [-0.011  0.498]]
        (ar:1.02, ori:140)

    """

    @classmethod
    def from_features(cls, g) -> "OrientationTensor2":
        """
        Return ``Ortensor`` of data in Vector2Set features.

        Args:
            g (Vector2Set): Set of features

        Examples:
            >>> v = vec2set.random_vonmises(mean=120)
            >>> ot = v.ortensor()
            >>> ot
            OrientationTensor2
            [[ 0.377 -0.282]
             [-0.282  0.623]]
            (ar:2.05, ori:123)

        Returns:
            OrientationTensor2: orientation tensor of data in Vector2Set features.
        """

        axes = np.array(g)
        norms = np.linalg.norm(axes, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        unit_axes = axes / norms
        return cls(np.dot(unit_axes.T, unit_axes) / len(unit_axes))
