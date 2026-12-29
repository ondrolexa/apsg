import math
from datetime import datetime

import numpy as np
from scipy import linalg as spla
from scipy.spatial.transform import Rotation

from apsg.config import apsg_conf, stress_sign
from apsg.feature._geodata import Fault, Foliation, Lineation, Pair
from apsg.feature._tensor2 import Ellipse
from apsg.helpers._helper import check_weights
from apsg.helpers._math import atand
from apsg.math._matrix import Matrix3, rounded
from apsg.math._vector import Vector3


def _log(x):
    """Natural log, -inf for zero (a degenerate ellipsoid axis)."""
    return math.log(x) if x > 0 else -math.inf


def _lode(e1, e2, e3):
    """Lode parameter of logarithmic strains, with its limits for zero axes
    (1 for one zero axis, -1 for two)."""
    if not (e1 - e3) > 0:
        return 0
    if math.isinf(e3):
        return -1.0 if math.isinf(e2) else 1.0
    return (2 * e2 - e1 - e3) / (e1 - e3)


class DeformationGradient3(Matrix3):
    """
    The class to represent 3D deformation gradient tensor.

    Args:
        a (3x3 array_like): Input data, that can be converted to
            3x3 2D array. This includes lists, tuples and ndarrays.

    Examples:
        >>> F = defgrad(np.diag([2, 1, 0.5]))
    """

    @classmethod
    def from_comp(cls, **kwargs):
        """Return ``DeformationGradient3`` defined by individual components.
        Default is identity tensor.

        Keyword Args:
            xx (float): tensor component F_xx
            xy (float): tensor component F_xy
            ``xz`` (float): tensor component F_xz
            yx (float): tensor component F_yx
            yy (float): tensor component F_yy
            ``yz`` (float): tensor component F_yz
            ``zx`` (float): tensor component F_zx
            ``zy`` (float): tensor component F_zy
            zz (float): tensor component F_zz

        Examples:
            >>> F = defgrad.from_comp(xy=1, zy=-0.5)
            >>> F
            DeformationGradient3
            [[ 1.   1.   0. ]
             [ 0.   1.   0. ]
             [ 0.  -0.5  1. ]]

        Returns:
            DeformationGradient3: ``DeformationGradient3`` defined by individual components.
        """
        xx = kwargs.get("xx", 1)
        xy = kwargs.get("xy", 0)
        xz = kwargs.get("xz", 0)
        yx = kwargs.get("yx", 0)
        yy = kwargs.get("yy", 1)
        yz = kwargs.get("yz", 0)
        zx = kwargs.get("zx", 0)
        zy = kwargs.get("zy", 0)
        zz = kwargs.get("zz", 1)
        return cls([[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]])

    @classmethod
    def from_ratios(cls, Rxy=None, Rxz=None, Ryz=None) -> "DeformationGradient3":
        """Return isochoric ``DeformationGradient3`` tensor with axial stretches
        defined by strain ratios.

        Exactly two of ``Rxy``, ``Rxz`` and ``Ryz`` must be given; the third
        follows from ``Rxz = Rxy * Ryz``.

        Keyword Args:
            Rxy (float): XY strain ratio
            Rxz (float): XZ strain ratio
            Ryz (float): YZ strain ratio

        Examples:
            >>> F = defgrad.from_ratios(Rxy=2, Ryz=3)
            >>> F
            DeformationGradient3
            [[2.289 0.    0.   ]
             [0.    1.145 0.   ]
             [0.    0.    0.382]]

        Returns:
            DeformationGradient3: isochoric ``DeformationGradient3`` tensor with axial stretches.
        """
        if sum(v is not None for v in (Rxy, Rxz, Ryz)) != 2:
            raise ValueError("Exactly two of Rxy, Rxz, Ryz must be provided.")
        if Rxy is None:
            Rxy = Rxz / Ryz
        if Ryz is None:
            Ryz = Rxz / Rxy

        if Rxy < 1:
            raise ValueError("Rxy must be greater than or equal to 1.")
        if Ryz < 1:
            raise ValueError("Ryz must be greater than or equal to 1.")

        y = (Ryz / Rxy) ** (1 / 3)
        return cls.from_comp(xx=y * Rxy, yy=y, zz=y / Ryz)

    def is_rotation(self):
        """Return True if DeformationGradient3 is rotation."""

        return np.allclose(np.dot(np.transpose(self), self), np.eye(3)) & np.allclose(
            1, np.linalg.det(self)
        )

    @property
    def R(self):
        """Return rotation part of ``DeformationGradient3`` from polar decomposition."""

        R, _ = spla.polar(self)
        return Rotation3(R)

    @property
    def U(self):
        """Return stretching part of ``DeformationGradient3`` from right polar."""

        _, U = spla.polar(self, "right")
        return DeformationGradient3(U)

    @property
    def V(self):
        """Return stretching part of ``DeformationGradient3`` from left polar."""

        _, V = spla.polar(self, "left")
        return DeformationGradient3(V)

    def velgrad(self, time=1):
        """
        Return ``VelocityGradient3`` calculated as matrix logarithm divided by given
        time.

        Keyword Args:
            time (float): total time. Default 1

        Examples:
            >>> F = defgrad.from_comp(xx=2, xy=1, zz=0.5)
            >>> L = F.velgrad(time=10)
            >>> L
            VelocityGradient3
            [[ 0.069  0.069  0.   ]
             [ 0.     0.     0.   ]
             [ 0.     0.    -0.069]]
            >>> L.defgrad(time=10)
            DeformationGradient3
            [[2.  1.  0. ]
             [0.  1.  0. ]
             [0.  0.  0.5]]

        Returns:
            VelocityGradient3: ``VelocityGradient3`` calculated as matrix logarithm divided by given time.
        """
        return VelocityGradient3(spla.logm(np.asarray(self)) / time)

    def flow_apophyses(self):
        """
        Return the flow apophyses as ``Lineation`` objects, ordered from the fabric
        attractor (greatest eigenvalue) to the fabric repeller (least eigenvalue)
        (Passchier, 1997; Davis and Titus, 2011).

        Raises:
            ValueError: if the deformation has complex eigenvalues, in which case no
                real flow apophyses exist.

        Returns:
            tuple of Lineation: flow apophyses, ordered from fabric attractor to
            fabric repeller.
        """
        try:
            eigenvectors = self.eigenvectors()
        except ValueError:
            raise ValueError(
                "no real flow apophysis — deformation has complex eigenvalues, Wk > 1"
            ) from None
        return tuple(Lineation(v) for v in eigenvectors)

    @classmethod
    def from_ellipsoid(cls, E, form="left", R=None) -> "DeformationGradient3":
        """
        Return ``DeformationGradient3`` recovered from a finite strain ellipsoid up
        to a rotational ambiguity, as F = Q @ D @ R (form 'left'/'B', the Finger
        tensor FFᵀ, e.g. from ``Ellipsoid.from_defgrad``) or F = R @ D @ Qᵗ (form
        'right'/'C', the Green's tensor FᵗF), where Q and D come from the
        eigendecomposition of E (Flinn, 1979; Davis and Titus, 2011).

        Args:
            E (Ellipsoid): finite strain ellipsoid.
            form: 'left' or 'B' for the Finger tensor FFᵀ (default), 'right' or 'C'
                  for the Green's tensor FᵗF.

        Keyword Args:
            R (Rotation3): rotation resolving the ambiguity, to be determined from
                independent data (e.g. paleomagnetic vectors or a known shear-plane
                orientation). Default None gives the simplest, purely coaxial
                solution F = Q @ D @ Qᵗ (a symmetric stretch, no rotation).

        Returns:
            DeformationGradient3: recovered ``DeformationGradient3``.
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


class Rotation3(DeformationGradient3):
    """
    The class to represent 3D rotation matrix.

    Args:
        a (3x3 array_like): Input data, that can be converted to
            3x3 2D array. This includes lists, tuples and ndarrays.

    Examples:
        >>> R = rotation.from_axisangle(lin(120, 60), 50)
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not np.allclose(np.dot(np.transpose(self), self), np.eye(3)):
            raise ValueError("Rotation3 must be orthogonal (R.T @ R == I)")
        det = np.linalg.det(self)
        if det < 0:  # +-1 for an orthogonal matrix
            raise ValueError(
                f"Rotation3 must be a proper rotation (det == 1), got det {det:.3g}: "
                "a reflection is not a rotation"
            )

    def _derive(self, coefs):
        # products such as R @ F or R + R are rotations only when orthogonal
        if (
            np.allclose(np.dot(np.transpose(coefs), coefs), np.eye(3))
            and np.linalg.det(coefs) > 0
        ):
            return type(self)._from_canonical(coefs)
        return DeformationGradient3._from_canonical(coefs)

    def axisangle(self):
        """Return rotation as (axis, angle) tuple."""

        rotvec = Rotation.from_matrix(self).as_rotvec(degrees=True)
        sign = 1.0
        # if rotvec[2] < 0:
        #    sign = -1.0
        return sign * Vector3(rotvec).uv(), sign * np.linalg.norm(rotvec)

    def angle(self):
        """Return rotation angle."""

        rotvec = Rotation.from_matrix(self).as_rotvec(degrees=True)
        sign = 1.0
        if rotvec[2] < 0:
            sign = -1.0
        return sign * np.linalg.norm(rotvec)

    def euler(self, seq):
        """Return rotation as Euler angles specified in degrees.

        Note: Each character in seq defines one axis around which angles turns.

        Args:
            seq (str): sequence of axes for rotations. Up to 3 characters belonging to the set
                {'X', 'Y', 'Z'} for intrinsic rotations, or {'x', 'y', 'z'} for extrinsic rotations.

        Returns:
            ndarray: rotation as Euler angles specified in degrees.
        """
        return Rotation.from_matrix(self).as_euler(seq, degrees=True)

    def quat(self, scalar_first=False):
        """Return rotation as quaternion.

        Keyword Args:
            scalar_first (bool): Whether the scalar component goes first or last. Default is False

        Returns:
            ndarray: rotation as quaternion.
        """
        q = Rotation.from_matrix(self).as_quat(canonical=True)
        if scalar_first:
            # SciPy returns (x, y, z, w); reorder here rather than pass
            # ``scalar_first`` on, which needs SciPy 1.14 or later.
            q = np.roll(q, 1)
        return q

    @classmethod
    def from_pair(cls, p):
        """Return ``Rotation3`` representing rotation defined by ``Pair``.

        Rotation bring x-axis to lineation and z-axis to normal to plane.

        Args:
            p (``Pair``): Pair object

        Examples:
            >>> p = pair(40, 20, 75, 16)
            >>> F = defgrad.from_pair(p)

        Returns:
            Rotation3: ``Rotation3`` representing rotation defined by ``Pair``.
        """
        try:
            p = Pair(p)
        except (TypeError, ValueError) as err:
            raise TypeError(
                "Unsupported argument for from_pair. Expecting Pair"
            ) from err
        return cls(
            np.asarray(
                [
                    np.asarray(p.lvec),
                    np.asarray(p.fvec.cross(p.lvec)),
                    np.asarray(p.fvec),
                ]
            ).T
        )

    @classmethod
    def from_axisangle(cls, vector, theta):
        """Return ``Rotation3`` representing rotation around axis.

        Args:
            vector: Rotation axis as ``Vector3`` like object
            theta: Angle of rotation in degrees

        Examples:
            >>> F = rotation.from_axisangle(lin(120, 30), 45)

        Returns:
            Rotation3: ``Rotation3`` representing rotation around axis.
        """
        try:
            vector = Vector3(vector)
        except (TypeError, ValueError) as err:
            raise TypeError(
                "Unsupported argument for from_axisangle. Expecting Vector3"
            ) from err
        rotvec = theta * np.array(vector.uv())
        return cls(Rotation.from_rotvec(rotvec, degrees=True).as_matrix())

    @classmethod
    def from_two_vectors(cls, v1, v2):
        """Return ``Rotation3`` representing rotation around axis perpendicular
        to both vectors and rotate v1 to v2.

        Args:
            v1: ``Vector3`` like object
            v2: ``Vector3`` like object

        Examples:
            >>> F = rotation.from_two_vectors(lin(120, 30), lin(210, 60))

        Returns:
            Rotation3: ``Rotation3`` representing rotation around axis perpendicular to both vectors.
        """
        try:
            v1 = Vector3(v1)
        except (TypeError, ValueError) as err:
            raise TypeError(
                "Unsupported first argument for from_two_vectors. Expecting Vector3"
            ) from err
        try:
            v2 = Vector3(v2)
        except (TypeError, ValueError) as err:
            raise TypeError(
                "Unsupported second argument for from_two_vectors. Expecting Vector3"
            ) from err
        return cls.from_axisangle(v1.cross(v2), v1.angle(v2))

    @staticmethod
    def axisangle_from_vectors_axis(v1, v2, a):
        """
        Return the (axis, theta) pair used to rotate vector v1 to v2 around
        (an adjustment of) axis a.

        If v1.angle(a) is not equal to v2.angle(b), the minimum adjustment of rotation
        axis is done automatically.

        This is exposed separately from ``from_vectors_axis`` so that callers building
        a continuous rotation path (e.g. a family ``from_axisangle(axis, t * theta)``
        for ``t`` in ``[0, 1]``) can use the signed axis/angle directly, without
        re-deriving them from the composed rotation matrix -- which is lossy exactly
        when the rotation angle is 180 degrees, since ``axis`` and ``-axis`` then
        produce an identical matrix.

        Args:
            v1: ``Vector3`` like object
            v2: ``Vector3`` like object
            a: estimated rotation axis ``Vector3`` like object

        Returns:
            tuple: ``(axis, theta)`` such that
            ``v1.transform(Rotation3.from_axisangle(axis, theta)) == v2``.
        """
        try:
            v1 = Vector3(v1)
        except (TypeError, ValueError) as err:
            raise TypeError(
                "Unsupported first argument for axisangle_from_vectors_axis. Expecting Vector3"
            ) from err
        try:
            v2 = Vector3(v2)
        except (TypeError, ValueError) as err:
            raise TypeError(
                "Unsupported second argument for axisangle_from_vectors_axis. Expecting Vector3"
            ) from err
        try:
            a = Vector3(a)
        except (TypeError, ValueError) as err:
            raise TypeError(
                "Unsupported third argument for axisangle_from_vectors_axis. Expecting Vector3"
            ) from err
        n = v1.cross(v2).cross(v1.slerp(v2, 0.5))
        a_fix = a.reject(n).normalized()
        v1p = v1.reject(a_fix)
        v2p = v2.reject(a_fix)
        theta = v1p.angle(v2p)
        if v1p.cross(v2p).dot(a_fix) < 0:
            theta = -theta
        return a_fix, theta

    @classmethod
    def from_vectors_axis(cls, v1, v2, a):
        """
        Return ``Rotation3`` representing rotation of vector v1 to v2 around
        axis a.

        If v1.angle(a) is not equal to v2.angle(b), the minimum adjustment of rotation
        axis is done automatically.

        Args:
            v1: ``Vector3`` like object
            v2: ``Vector3`` like object
            a: estimated rotation axis ``Vector3`` like object

        Examples:
            >>> v1 = lin(130, 49)
            >>> v2 = lin(209, 77)
            >>> a = lin(30, 30)
            >>> R = rotation.from_vectors_axis(v1, v2, a)
            >>> v1.transform(R) == v2
            True
            >>> a_fix, theta = R.axisangle()
            >>> lin(a_fix)
            L:31/30

        Returns:
            Rotation3: ``Rotation3`` representing rotation of vector v1 to v2 around axis a.
        """
        axis, theta = cls.axisangle_from_vectors_axis(v1, v2, a)
        return cls.from_axisangle(axis, theta)

    @classmethod
    def from_two_pairs(cls, p1, p2, symmetry=False):
        """
        Return ``Rotation3`` representing rotation of coordinates from system
        defined by ``Pair`` p1 to system defined by ``Pair`` p2.

        Lineation in pair define x axis and normal to foliation in pair define z axis.

        Args:
            p1 (``Pair``): from
            p2 (``Pair``): to

        Keyword Args:
            symmetry (bool): If True, returns minimum angle rotation of axial pairs

        Examples:
            >>> p1 = pair(58, 36, 81, 34)
            >>> p2 = pair(217,42, 162, 27)
            >>> R = rotation.from_two_pairs(p1, p2)
            >>> p1.transform(R) == p2
            True

        Returns:
            Rotation3: ``Rotation3`` representing rotation of coordinates from system defined by ``Pair``.
        """

        if symmetry:
            R4 = [
                cls(cls.from_pair(Pair(p2.fvec, p2.lvec)) @ cls.from_pair(p1).I),
                cls(cls.from_pair(Pair(-p2.fvec, p2.lvec)) @ cls.from_pair(p1).I),
                cls(cls.from_pair(Pair(p2.fvec, -p2.lvec)) @ cls.from_pair(p1).I),
                cls(cls.from_pair(Pair(-p2.fvec, -p2.lvec)) @ cls.from_pair(p1).I),
            ]
            _axes, angles = zip(*[R.axisangle() for R in R4])
            angles = [abs(a) for a in angles]
            ix = angles.index(min(angles))
            return R4[ix]
        else:
            return cls(cls.from_pair(p2) @ cls.from_pair(p1).I)

    @classmethod
    def from_declination(cls, lat, lon, year=None, alt=0):
        """
        Return ``Rotation3`` representing rotation of coordinates correcting
        magnetic declination at given coordinates and given time.

        Args:
            lat (float): latitude
            lon (float): longitude

        Keyword Args:
            year (float): decimal year
            alt (float): altitude in km

        Examples:
            >>> R = rotation.from_declination(48.6, 13.2, alt=0.6)
            >>> f = fol(20, 48)
            >>> f.transform(R)
            S:25/48

        Returns:
            Rotation3: ``Rotation3`` representing rotation of coordinates correcting magnetic declination.
        """
        from pygeomag import GeoMag

        geo_mag = GeoMag(high_resolution=True)
        if year is None:
            now = datetime.now()
            year = now.year + now.month / 12
        result = geo_mag.calculate(
            glat=lat, glon=lon, alt=0, time=year, allow_date_outside_lifespan=True
        )
        return cls.from_axisangle(Lineation(0, 90), result.d)

    @classmethod
    def from_quat(cls, quat, scalar_first=False):
        """
        Return ``Rotation3`` representing rotation of coordinates created
        from unit norm quaternion.

        Args:
            quat (array_like): quaternion

        Keyword Args:
            scalar_first (bool): Whether the scalar component goes first or last. Default is False

        Examples:
            >>> q = [-0.11543715, 0.19994301, 0.39988603, 0.88701083]
            >>> R = rotation.from_quat(q)
            >>> f = fol(20, 48)
            >>> f.transform(R)
            S:82/23

        Returns:
            Rotation3: ``Rotation3`` representing rotation of coordinates created from unit norm quaternion.
        """
        quat = np.asarray(quat, dtype=float)
        if scalar_first:
            # SciPy reads (x, y, z, w), so move the scalar to the end
            quat = np.roll(quat, -1)
        return cls(Rotation.from_quat(quat).as_matrix())

    @classmethod
    def from_euler(cls, seq, angles):
        """
        Return ``Rotation3`` representing rotation of coordinates created
        from unit norm quaternion.

        Args:
            seq (str): sequence of axes for rotations. Up to 3 characters belonging to the set
                {'X', 'Y', 'Z'} for intrinsic rotations, or {'x', 'y', 'z'} for extrinsic rotations.
            angles (array_like): Euler angles specified in degrees. Each character in seq
                defines one axis around which angles turns.

        Examples:
            >>> R = rotation.from_euler('zxz', [30,-64, 125])
            >>> f = fol(20, 48)
            >>> f.transform(R)
            S:74/70

        Returns:
            Rotation3: ``Rotation3`` representing rotation of coordinates created from Euler angles.
        """
        return cls(Rotation.from_euler(seq, angles, degrees=True).as_matrix())


class VelocityGradient3(Matrix3):
    """
    The class to represent 3D velocity gradient tensor.

    Args:
        a (3x3 array_like): Input data, that can be converted to
            3x3 2D array. This includes lists, tuples and ndarrays.

    Examples:
        >>> L = velgrad(np.diag([0.1, 0, -0.1]))
    """

    @classmethod
    def from_comp(cls, **kwargs):
        """Return ``VelocityGradient3`` defined by individual components. Default is zero
        tensor.

        Keyword Args:
            xx (float): tensor component L_xx
            xy (float): tensor component L_xy
            xz (float): tensor component L_xz
            yx (float): tensor component L_yx
            yy (float): tensor component L_yy
            yz (float): tensor component L_yz
            zx (float): tensor component L_zx
            zy (float): tensor component L_zy
            zz (float): tensor component L_zz

        Examples:
            >>> L = velgrad.from_comp(xy=1, zy=-0.5)
            >>> L
            [[ 0.   1.   0. ]
             [ 0.   0.   0. ]
             [ 0.  -0.5  0. ]]

        Returns:
            VelocityGradient3: ``VelocityGradient3`` defined by individual components. Default is zero tensor.
        """
        xx = kwargs.get("xx", 0)
        xy = kwargs.get("xy", 0)
        xz = kwargs.get("xz", 0)
        yx = kwargs.get("yx", 0)
        yy = kwargs.get("yy", 0)
        yz = kwargs.get("yz", 0)
        zx = kwargs.get("zx", 0)
        zy = kwargs.get("zy", 0)
        zz = kwargs.get("zz", 0)
        return cls([[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]])

    def defgrad(self, time=1, steps=1):
        """
        Return ``DeformationGradient3`` tensor accumulated after given time.

        Keyword Args:
            time (float): time of deformation. Default 1
            steps (int): when bigger than 1, will return a list
                         of ``DeformationGradient3`` tensors for each timestep.
        Returns:
            DeformationGradient3: ``DeformationGradient3`` tensor accumulated after given time.
        """
        if steps > 1:  # FIX once container for matrix will be implemented
            return [
                DeformationGradient3(spla.expm(np.asarray(self) * t))
                for t in np.linspace(0, time, steps)
            ]
        else:
            return DeformationGradient3(spla.expm(np.asarray(self) * time))

    def pseudo(self, K):
        """Return the pseudo-velocity-gradient ``K E + W`` of an axial grain.

        A non-interacting rigid grain with kinematic coefficient ``K`` (Jeffery's
        ``+-(r^2 - 1) / (r^2 + 1)`` for spheroids; see ``grain_K``) turns like
        a material line carried by this reduced flow, in which the rate of
        deformation ``E`` is scaled by ``K`` and the spin ``W`` is kept
        (Willis, 1977, eq. 14). ``K = 1`` is a passive line, ``K = 0`` a grain
        that only rotates with the spin. ``.defgrad(time)`` of the result is
        the pseudo-displacement ``D_W``.

        Args:
            K (float): kinematic coefficient in [-1, 1].

        Returns:
            VelocityGradient3: the pseudo-velocity-gradient.

        References:
            Willis, D.G. (1977). A kinematic model of preferred orientation.
                GSA Bulletin 88, 883-894.
        """
        if not -1 <= K <= 1:
            raise ValueError(f"K must be in [-1, 1], got {K}")
        return type(self)(K * self.rate() + self.spin())

    def rate(self):
        """Return rate of deformation tensor."""

        return type(self)((self + self.T) / 2)

    def spin(self):
        """Return spin tensor."""

        return type(self)((self - self.T) / 2)

    @property
    def vorticity_vector(self) -> Vector3:
        """Return the vorticity vector w̄ = curl(ẏ) (Means et al., 1980)."""
        W = self.spin()
        return Vector3(2 * W.zy, 2 * W.xz, 2 * W.yx)

    @property
    def vorticity_scalar(self) -> float:
        """Return the vorticity scalar, the magnitude of the vorticity vector (Means et al., 1980)."""
        return abs(self.vorticity_vector)

    @property
    def kinematic_vorticity(self) -> float:
        """Return the kinematic vorticity number Wk = ``|W|/|S|`` (Truesdell, 1953; Means et al., 1980)."""
        S = np.linalg.norm(np.asarray(self.rate()))
        W = np.linalg.norm(np.asarray(self.spin()))
        return W / S if S != 0 else float("inf")

    def flow_apophyses(self):
        """
        Return the flow apophyses as ``Lineation`` objects, ordered from the fabric
        attractor (greatest eigenvalue) to the fabric repeller (least eigenvalue)
        (Passchier, 1997; Davis and Titus, 2011).

        Raises:
            ValueError: if the deformation has complex eigenvalues, in which case no
                real flow apophyses exist.

        Returns:
            tuple of Lineation: flow apophyses, ordered from fabric attractor to
            fabric repeller.
        """
        try:
            eigenvectors = self.eigenvectors()
        except ValueError:
            raise ValueError(
                "no real flow apophysis — deformation has complex eigenvalues, Wk > 1"
            ) from None
        return tuple(Lineation(v) for v in eigenvectors)


class Tensor3(Matrix3):
    @property
    def _eig(self):
        if "eig" not in self._cache:
            evals, evecs = np.linalg.eigh(np.asarray(self))
            idx = evals.argsort()[::-1]
            evals = evals[idx]
            evals[np.isclose(evals, np.zeros_like(evals))] = 0
            evecs = evecs[:, idx]
            self._cache["eig"] = evals, evecs
        return self._cache["eig"]

    def eigenlins(self, which=None):
        """Return eigenvectors as ``Lineation`` objects.

        Args:
            which: if None returns sorted tuple of eigenlins.
                If int returns given eigen lineation. Default None.

        Returns:
            tuple of Lineation: eigenvectors as Lineation objects.
        """
        if which is None:
            return tuple(Lineation(v) for v in self.eigenvectors())
        else:
            return Lineation(self.eigenvectors(which))

    def eigenfols(self, which=None):
        """Return tuple of eigenvectors as ``Foliation`` objects.

        Args:
            which: if None returns sorted tuple of eigenfols.
                If int returns given eigen foliation. Default None.

        Returns:
            tuple of Foliation: eigenvectors as Foliation objects.
        """
        if which is None:
            return tuple(Foliation(v) for v in self.eigenvectors())
        else:
            return Foliation(self.eigenvectors(which))

    @property
    def pair(self):
        """Return ``Pair`` representing orientation of principal axes."""

        ev = self.eigenvectors()
        return Pair(ev[2], ev[0])


class Stress3(Tensor3):
    """
    The class to represent 3D stress tensor.

    Sign convention is set by ``apsg_conf.stress_convention``. The default
    ``"geological"`` convention is compression positive (normal stress is
    positive for compression, the opposite of the continuum-mechanics
    convention). ``"mechanical"`` is tension positive. The constructor, the
    ``from_*`` methods and all reported values (principal stresses, invariants,
    normal stress, eigenvalues, ``repr``) follow the active convention. The
    internal matrix, returned by ``np.asarray()``, indexing and ``to_json()``,
    is always the mechanical (tension-positive) one.

    There are 3 principal stresses, available as properties E1, E2 and E3 with
    orientations V1, V2 and V3. They are ordered from most compressive: E1
    (also ``sigma1``) is the most compressive, E3 (``sigma3``) the least
    compressive (most tensile).

    The traction vector of ``cauchy()`` and ``stress_comp()`` is the physical
    (tension-positive) Cauchy traction, ``σ·n``, in both conventions.
    ``fault()`` is built from that traction and is convention-independent.

    Args:
        a (3x3 array_like): Input data, that can be converted to
            3x3 2D array. This includes lists, tuples and ndarrays.

    Examples:
        >>> S = stress([[8, 0, 0],[0, 5, 0],[0, 0, 1]])
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # public input is in the active convention, stored internally as mechanical
        sign = stress_sign()
        self._coefs = tuple(tuple(sign * float(v) for v in row) for row in self._coefs)

    @classmethod
    def _from_canonical(cls, coefs, **kwargs):
        obj = cls.__new__(cls)
        Matrix3.__init__(obj, coefs, **kwargs)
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
        Return ``Stress`` tensor. Default is zero tensor.

        Note that stress tensor is always symmetrical.

        Keyword Args:
            xx, xy|yx, xz|zx, yy, yz|zy, zz (float): tensor components

        Examples:
            >>> S = stress.from_comp(xx=5, yy=2, zz=-10, xy=1)
            >>> S
            Stress3
            [[  5.   1.   0.]
             [  1.   2.   0.]
             [  0.   0. -10.]]

        Returns:
            Stress3: ``Stress`` tensor. Default is zero tensor.
        """
        xx = kwargs.get("xx", 0)
        xy = kwargs.get("xy", kwargs.get("yx", 0))
        xz = kwargs.get("xz", kwargs.get("zx", 0))
        yy = kwargs.get("yy", 0)
        yz = kwargs.get("yz", kwargs.get("zy", 0))
        zz = kwargs.get("zz", 0)
        return cls([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])

    @classmethod
    def from_ratio(cls, r=0.5, mag=1):
        """
        Return ``Stress`` tensor with given stress ratio.

        Keyword Args:
            r (float): stress ratio R = (σ2 - σ3) / (σ1 - σ3) between 0 and 1.
                Default 0.5
            mag (float): magnitude of differential stress. Default 1.

        Examples:
            >>> S = stress.from_ratio(r=0.25, mag=10)
            >>> S
            Stress3
            [[ 5.   0.   0. ]
             [ 0.  -2.5  0. ]
             [ 0.   0.  -5. ]]

        Returns:
            Stress3: ``Stress`` tensor with given stress ratio.
        """

        xx = mag / 2
        # sigma2 placed so that (σ2 - σ3) / (σ1 - σ3) == r in either convention
        yy = stress_sign() * (xx - r * mag)
        zz = -mag / 2
        return cls([[xx, 0, 0], [0, yy, 0], [0, 0, zz]])

    @property
    def mean_stress(self):
        """Mean stress."""

        return self.I1 / 3

    @property
    def hydrostatic(self):
        """Mean hydrostatic stress tensor component."""

        return type(self)(np.diag(self.mean_stress * np.ones(3)))

    @property
    def deviatoric(self):
        """A stress deviator tensor component."""

        return self - self.hydrostatic

    def effective(self, fp):
        """
        Return effective stress tensor reduced by fluid pressure.

        Args:
            fp (flot): fluid pressure

        Returns:
            Stress3: effective stress tensor reduced by fluid pressure.
        """

        # Terzaghi: pore pressure reduces compression, i.e. adds to tension
        return self._derive(np.asarray(self) + fp * np.eye(3))

    @property
    def sigma1(self):
        """A maximum principal stress (max compressive)."""

        return self.E1

    @property
    def sigma2(self):
        """A intermediate principal stress."""

        return self.E2

    @property
    def sigma3(self):
        """A minimum principal stress (max tensile)."""

        return self.E3

    @property
    def sigma1dir(self):
        """Return unit length vector in direction of maximum."""

        return self.V1

    @property
    def sigma2dir(self):
        """Return unit length vector in direction of intermediate."""

        return self.V2

    @property
    def sigma3dir(self):
        """Return unit length vector in direction of minimum."""

        return self.V3

    @property
    def sigma1vec(self):
        """Return maximum principal stress vector (max compressive)."""

        return self.E1 * self.V1

    @property
    def sigma2vec(self):
        """Return intermediate principal stress vector."""

        return self.E2 * self.V2

    @property
    def sigma3vec(self):
        """Return minimum principal stress vector (max tensile)."""

        return self.E3 * self.V3

    @property
    def I1(self):
        """First invariant."""

        return stress_sign() * float(np.trace(self))

    @property
    def I2(self):
        """Second invariant."""

        return float((self.I1**2 - np.trace(self**2)) / 2)

    @property
    def I3(self):
        """Third invariant."""

        return stress_sign() * self.det

    @property
    def diagonalized(self):
        """Returns diagonalized Stress tensor and orthogonal matrix R, which transforms
        coordinate system to the principal one."""
        return (
            type(self)(np.diag(self.eigenvalues())),
            DeformationGradient3(self.eigenvectors()),
        )

    def cauchy(self, n):
        """
        Return physical (tension-positive) Cauchy traction vector ``σ·n`` on
        plane given by normal vector, independent of ``stress_convention``.

        Args:
            n: normal given as ``Vector3`` or ``Foliation`` object

        Examples:
            >>> S = stress.from_comp(xx=5, yy=2, zz=-10, xy=1)
            >>> S.cauchy(fol(160, 30))
            Vector3(-2.178, -0.128, 8.66)

        Returns:
            Vector3: physical traction vector on plane given by normal vector.
        """

        return Vector3(np.dot(self, n.normalized()))

    def fault(self, n):
        """
        Return ``Fault`` object derived from given by normal vector.

        Args:
            n: normal given as ``Vector3`` or ``Foliation`` object

        Examples:
            >>> S = stress.from_comp(xx=5, yy=2, zz=-10, xy=8)
            >>> S.fault(fol(160, 30))
            F:160/30-205/22 R

        Returns:
            Fault: ``Fault`` object derived from given by normal vector.
        """

        _sn, tau = self.stress_comp(n)
        # slip follows the shear traction acting on the hanging wall, which
        # is minus the physical traction on the footwall-pointing normal
        return Fault(n.normalized(), (-tau).normalized())

    def stress_comp(self, n):
        """Return normal and shear traction ``Vector3`` components on plane given
        by normal vector, in the physical (tension-positive) sign convention
        of ``cauchy()``.

        Returns:
            tuple: normal and shear traction ``Vector3`` components.
        """

        t = self.cauchy(n)
        sn = t.proj(n)

        return sn, t - sn

    def normal_stress(self, n):
        """Return normal stress magnitude on plane given by normal vector.
        Follows ``apsg_conf.stress_convention``: positive for compression
        with the default ``"geological"`` convention.

        Returns:
            float: normal stress magnitude on plane given by normal vector.
        """

        return stress_sign() * float(np.dot(n.normalized(), self.cauchy(n)))

    def shear_stress(self, n):
        """Return shear stress magnitude on plane given by normal vector.

        Returns:
            float: shear stress magnitude on plane given by normal vector.
        """

        _sn, tau = self.stress_comp(n)
        return abs(tau)

    def slip_tendency(self, n, fp=0, log=False):
        """
        Return slip tendency calculated as the ratio of shear stress
        to normal stress acting on the plane.

        Note: Providing fluid pressure effective normal stress is calculated.
        Slip tendency is defined for planes in compression only. When the
        effective normal stress is tensile or zero, the plane is not held by
        friction and ``nan`` is returned (see `dilation_tendency`).

        Keyword Args:
            fp (float): fluid pressure. Default 0
            log (bool): when True, returns logarithm of slip tendency

        Returns:
            float: slip tendency calculated as the ratio of shear stress to normal
                stress, ``nan`` when the effective normal stress is not compressive.
        """

        Se = self.effective(fp)
        sn, tau = Se.stress_comp(n)
        # compression positive, independent of stress_convention
        compression = -float(np.dot(n.normalized(), Se.cauchy(n)))
        if compression <= 0 or np.isclose(compression, 0):
            return float("nan")
        ratio = abs(tau) / abs(sn)
        return np.log(ratio) if log else ratio

    def dilation_tendency(self, n, fp=0):
        """
        Return dilation tendency of the plane.

        Note: Providing fluid pressure effective stress is used.

        Keyword Args:
            fp (float): fluid pressure. Default 0

        Returns:
            float: dilation tendency of the plane.
        """
        Se = self.effective(fp)

        sn = Se.normal_stress(n)
        denom = Se.sigma1 - Se.sigma3
        return np.where(np.isclose(denom, 0), np.nan, (Se.sigma1 - sn) / denom)

    @property
    def stress_ratio(self):
        """Return stress ratio R = (σ2 - σ3) / (σ1 - σ3).

        Structural geology definition: R = 0 for σ2 = σ3 (prolate) and
        R = 1 for σ2 = σ1 (oblate). Note that the seismological definition
        (σ1 - σ2) / (σ1 - σ3) equals 1 - R.
        """
        return float((self.sigma2 - self.sigma3) / (self.sigma1 - self.sigma3))


class Ellipsoid(Tensor3):
    """
    The class to represent 3D ellipsoid.

    See following methods and properties for additional operations.

    Args:
        matrix (3x3 array_like): Input data, that can be converted to
               3x3 2D matrix. This includes lists, tuples and ndarrays.

    Examples:
        >>> E = ellipsoid([[8, 0, 0], [0, 2, 0], [0, 0, 1]])
        >>> E
        Ellipsoid
        [[8 0 0]
         [0 2 0]
         [0 0 1]]
        (S1:2.83, S2:1.41, S3:1)

    """

    def __repr__(self) -> str:
        return (
            f"{Matrix3.__repr__(self)}\n"
            f"(S1:{self.S1:.3g}, S2:{self.S2:.3g}, S3:{self.S3:.3g})"
        )

    @classmethod
    def from_defgrad(cls, F, form="left", **kwargs) -> "Ellipsoid":
        """
        Return deformation tensor from ``Defgrad3``.

        Args:
            F: DeformationGradient3 tensor
            form: 'left' or 'B' for left Cauchy–Green (Finger) deformation tensor,
                  'right' or 'C' for right Cauchy–Green (Green's) deformation tensor.
                  Default 'left'.

        Returns:
            Ellipsoid: deformation tensor from ``Defgrad3``.
        """
        if form in ("left", "B"):
            return cls(np.dot(F, np.transpose(F)), **kwargs)
        elif form in ("right", "C"):
            return cls(np.dot(np.transpose(F), F), **kwargs)
        else:
            raise TypeError("Wrong form argument")

    @classmethod
    def from_stretch(cls, x=1, y=1, z=1, **kwargs) -> "Ellipsoid":
        """Return diagonal tensor defined by magnitudes of principal stretches."""
        return cls([[x * x, 0, 0], [0, y * y, 0], [0, 0, z * z]], **kwargs)

    @classmethod
    def from_ratios(cls, Rxy=None, Rxz=None, Ryz=None, **kwargs) -> "Ellipsoid":
        """
        Return diagonal tensor of unit volume (x*y*z=1) defined by axial ratios.

        Exactly two of ``Rxy``, ``Rxz`` and ``Ryz`` must be given; the third
        follows from ``Rxz = Rxy * Ryz``.

        Keyword Args:
            Rxy (float): x/y ratio
            Rxz (float): x/z ratio
            Ryz (float): y/z ratio
        """
        if sum(v is not None for v in (Rxy, Rxz, Ryz)) != 2:
            raise ValueError("Exactly two of Rxy, Rxz, Ryz must be provided.")
        if Rxy is None:
            Rxy = Rxz / Ryz
        if Ryz is None:
            Ryz = Rxz / Rxy

        if Rxy < 1:
            raise ValueError("Rxy must be greater than or equal to 1.")
        if Ryz < 1:
            raise ValueError("Ryz must be greater than or equal to 1.")

        y = (Ryz / Rxy) ** (1 / 3)
        return cls.from_stretch(y * Rxy, y, y / Ryz, **kwargs)

    @property
    def kind(self) -> str:
        """Return descriptive type of ellipsoid."""
        nu = self.lode
        if np.allclose(self.eoct, 0):
            res = "O"
        elif nu < -0.75:
            res = "L"
        elif nu > 0.75:
            res = "S"
        elif nu < -0.15:
            res = "LLS"
        elif nu > 0.15:
            res = "SSL"
        else:
            res = "LS"
        return res

    @property
    def strength(self) -> float:
        """Return the strength ``ln(S1 / S3)`` of the principal stretches.

        It is the Woodcock (1977) strength of an ellipsoid with semi-axes
        ``S1 >= S2 >= S3``; ``OrientationTensor3.strength`` takes the
        eigenvalues instead, as Woodcock does.
        """
        return self.e13

    @property
    def shape(self) -> float:
        """Return the Woodcock (1977) shape ``K = ln(S1/S2) / ln(S2/S3)``.

        ``K > 1`` for clusters (prolate), ``K < 1`` for girdles (oblate). It
        is the same for the principal stretches and for the eigenvalues.
        """
        return self.K

    @property
    def S1(self) -> float:
        """Return the maximum principal stretch."""
        return math.sqrt(max(self.E1, 0.0))

    @property
    def S2(self) -> float:
        """Return the middle principal stretch."""
        return math.sqrt(max(self.E2, 0.0))

    @property
    def S3(self) -> float:
        """Return the minimum principal stretch."""
        return math.sqrt(max(self.E3, 0.0))

    @property
    def e1(self) -> float:
        """Return the maximum natural principal strain."""
        return _log(self.S1)

    @property
    def e2(self) -> float:
        """Return the middle natural principal strain."""
        return _log(self.S2)

    @property
    def e3(self) -> float:
        """Return the minimum natural principal strain."""
        return _log(self.S3)

    @property
    def Rxy(self) -> float:
        """Return the Rxy ratio."""
        return self.S1 / self.S2 if self.S2 != 0 else float("inf")

    @property
    def Ryz(self) -> float:
        """Return the Ryz ratio."""
        return self.S2 / self.S3 if self.S3 != 0 else float("inf")

    @property
    def e12(self) -> float:
        """Return the e1 - e2."""
        return self.e1 - self.e2

    @property
    def e13(self) -> float:
        """Return the e1 - e3."""
        return self.e1 - self.e3

    @property
    def e23(self) -> float:
        """Return the e2 - e3."""
        return self.e2 - self.e3

    @property
    def k(self) -> float:
        """Return the strain symmetry."""
        return (self.Rxy - 1) / (self.Ryz - 1) if self.Ryz > 1 else float("inf")

    @property
    def d(self) -> float:
        """Return the strain intensity."""
        return math.sqrt((self.Rxy - 1) ** 2 + (self.Ryz - 1) ** 2)

    @property
    def K(self) -> float:
        """Return the strain symmetry (Ramsay, 1983)."""
        return self.e12 / self.e23 if self.e23 > 0 else float("inf")

    @property
    def D(self) -> float:
        """Return the strain intensity."""
        return self.e12**2 + self.e23**2

    @property
    def r(self) -> float:
        """Return the strain intensity (Watterson, 1968)."""
        return self.Rxy + self.Ryz - 1

    @property
    def goct(self) -> float:
        """Return the natural octahedral unit shear (Nadai, 1963)."""
        return 2 * math.sqrt(self.e12**2 + self.e23**2 + self.e13**2) / 3

    @property
    def eoct(self) -> float:
        """Return the natural octahedral unit strain (Nadai, 1963)."""
        return math.sqrt(3) * self.goct / 2

    @property
    def lode(self) -> float:
        """Return Lode parameter (Lode, 1926)."""
        return _lode(self.e1, self.e2, self.e3)

    @property
    def P_j(self) -> float:
        """Return the corrected anisotropy degree (Jelínek, 1981) of the
        principal stretches.

        For a susceptibility tensor, whose principal values are not squared
        stretches, use ``jelinek_shape`` (``P_j`` is the square root of its
        ``Pj``).
        """
        if math.isinf(self.e3):
            return math.inf
        eta = (self.e1 + self.e2 + self.e3) / 3
        return math.exp(
            math.sqrt(
                2 * ((self.e1 - eta) ** 2 + (self.e2 - eta) ** 2 + (self.e3 - eta) ** 2)
            )
        )

    @property
    def T(self) -> float:
        """Return the shape parameter (Jelínek, 1981)."""
        return _lode(self.e1, self.e2, self.e3)

    @property
    def P(self) -> float:
        """Point index (Vollmer, 1990)."""

        return self.E1 - self.E2

    @property
    def G(self) -> float:
        """Girdle index (Vollmer, 1990)."""

        return 2 * (self.E2 - self.E3)

    @property
    def R(self) -> float:
        """Random index (Vollmer, 1990)."""

        return 3 * self.E3

    @property
    def B(self) -> float:
        """Cylindricity index (Vollmer, 1990)."""

        return self.P + self.G

    @property
    def Intensity(self) -> float:
        """Intensity index ``I = 15/2 sum((S_i - 1/3)^2)`` (Lisle, 1985).

        For eigenvalues ``S_i`` of an orientation tensor it ranges from 0
        (uniform) to 5 for clusters and to 1.25 for girdles; ``n I`` is the
        statistic of the Bingham test of uniformity (see ``bingham_test``).
        """

        return 7.5 * float(np.sum((np.array(self.eigenvalues()) - 1 / 3) ** 2))

    @property
    def MAD_l(self) -> float:
        """Return maximum angular deviation (MAD) of linearly distributed vectors."""
        return float(atand(np.sqrt((self.E2 + self.E3) / self.E1)))

    @property
    def MAD_p(self) -> float:
        """Return maximum angular deviation (MAD) of planarly distributed vectors."""
        if self.E3 <= 0:  # all axes in the plane
            return 0.0
        return float(atand(np.sqrt(self.E3 / self.E2 + self.E3 / self.E1)))

    @property
    def MAD(self) -> float:
        """Return maximum angular deviation (MAD)."""

        if self.shape > 1:
            return self.MAD_l
        else:
            return self.MAD_p

    def section(self, f) -> Ellipse:
        """
        Return ellipse generated by intersecting an ellipsoid with a plane.

        Args:
            f: Foliation

        Examples:
            >>> E = ellipsoid([[4, 0, 0], [0, 1, 0], [0, 0, 0.25]])
            >>> E.section(fol(90, 90))
            Ellipse
            [[0.25 0.  ]
             [0.   4.  ]]
            (ar:4, ori:90)

        Returns:
            Ellipse: coordinate system is x:dipvector y:strike/rake(0)
        """

        fol = Foliation(f)
        P = np.array([fol.dipvec(), fol.rake(0)]).T
        return Ellipse(P.T @ np.asarray(self) @ P)

    def defgrad(self, form="left", R=None) -> "DeformationGradient3":
        """
        Return ``DeformationGradient3`` recovered from this ellipsoid, inverse of
        ``Ellipsoid.from_defgrad``.

        See Also:
            DeformationGradient3.from_ellipsoid
        """
        return DeformationGradient3.from_ellipsoid(self, form=form, R=R)


class OrientationTensor3(Ellipsoid):
    """
    Represents an 3D orientation tensor, which characterize data distribution
    using eigenvalue method. See (Watson 1966, Scheidegger 1965).

    See following methods and properties for additional operations.

    Args:
        matrix (3x3 array_like): Input data, that can be converted to
               3x3 2D matrix. This includes lists, tuples and ndarrays.
               Array could be also ``Group`` (for backward compatibility)

    Examples:
        >>> ot = ortensor([[8, 0, 0], [0, 2, 0], [0, 0, 1]])
        >>> ot
        OrientationTensor3
        [[8 0 0]
         [0 2 0]
         [0 0 1]]
        (S1:2.83, S2:1.41, S3:1)

    """

    @property
    def strength(self) -> float:
        """Return the Woodcock strength ``C = ln(S1 / S3)``.

        ``S1 >= S3`` are the largest and smallest eigenvalue (Woodcock, 1977,
        eq. 6). Unlike the ``Ellipsoid`` measures, which take the square roots
        of the eigenvalues as the semi-axes, it uses the eigenvalues directly.
        The Woodcock shape ``K = ln(S1/S2) / ln(S2/S3)`` (``shape``) is the
        same either way.

        Woodcock, N.H. (1977). Specification of fabric shapes using an
            eigenvalue method. Geological Society of America Bulletin 88,
            1231-1236.
        """
        return 2 * self.e13

    @classmethod
    def from_features(cls, g, weights=None) -> "OrientationTensor3":
        """
        Return ``Ortensor`` of data in Vector3Set of features.

        Args:
            g (Vector3Set): Set of features
            weights: optional non-negative weight of each feature (normalized
                to sum 1), e.g. Terzaghi weights. Default None, all equal.

        Examples:
            >>> g = linset.random_fisher(mean=lin(120,50))
            >>> ot = ortensor.from_features(g)
            >>> ot
            OrientationTensor3
            [[ 0.126 -0.149 -0.202]
             [-0.149  0.308  0.373]
             [-0.202  0.373  0.566]]
            (S1:0.955, S2:0.219, S3:0.2)
            >>> ot.eigenlins()
            (L:119/51, L:341/31, L:237/21)

        Returns:
            OrientationTensor3: orientation tensor of data in Vector3Set of features.
        """
        axes = np.array(g)
        norms = np.linalg.norm(axes, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        unit_axes = axes / norms
        if weights is None:
            return cls(np.dot(unit_axes.T, unit_axes) / len(unit_axes))
        w = check_weights(weights, len(unit_axes))
        return cls(np.dot(unit_axes.T * w, unit_axes))

    @classmethod
    def from_pairs(cls, p, shift=True) -> "OrientationTensor3":
        """
        Return Lisle (1989) ``Ortensor`` of orthogonal data in ``PairSet``.

        Lisle, R. (1989). The Statistical Analysis of Orthogonal Orientation Data.
            The Journal of Geology, 97(3), 360-364.

        Lisle's tensor ``mean(l l' - n n')`` (``shift=False``) has eigenvalues
        summing to 0, ``(1, 0, -1)`` for identical pairs; its first and last
        eigenvectors are the mean lineation and the mean foliation normal (see
        ``PairSet.lisle_statistics``).

        Note: Tensor is by default shifted towards positive eigenvalues,
            ``(T + I) / 3``, so it could be used as Scheidegger orientation
            tensor for plotting. The shifted tensor equals the orientation
            tensor of the lineations weighted 2/3 and the intermediate axes
            ``n x l`` weighted 1/3, ``(2 T_l + T_m) / 3``, so identical pairs
            give eigenvalues ``(2/3, 1/3, 0)``: its fabric indices (``shape``,
            ``P``, ``G``, ``R``, ``Intensity``, ...) are not comparable with
            those of an orientation tensor of axes. When original Lisle tensor
            is needed, set shift to False.

        Args:
            p: ``PairSet``

        Keyword Args:
            shift (bool): When True the tensor is shifted. Default True

        Examples:
            >>> p = pairset([pair(109, 82, 21, 10),
                             pair(118, 76, 30, 11),
                             pair(97, 86, 7, 3),
                             pair(109, 75, 23, 14)])
            >>> ot = ortensor.from_pairs(p)
            >>> ot
            OrientationTensor3
            [[0.577 0.192 0.029]
             [0.192 0.092 0.075]
             [0.029 0.075 0.332]]
            (S1:0.807, S2:0.579, S3:0.114)

        Returns:
            OrientationTensor3: Lisle (1989) orientation tensor of orthogonal data in ``PairSet``.
        """
        if shift:
            return cls(
                (
                    OrientationTensor3.from_features(p.lvec)
                    - OrientationTensor3.from_features(p.fvec)
                    + np.eye(3)
                )
                / 3
            )
        else:
            return cls(
                OrientationTensor3.from_features(p.lvec)
                - OrientationTensor3.from_features(p.fvec)
            )
