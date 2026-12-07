import warnings

import numpy as np

from apsg.helpers._helper import axis_coords, checked_attrs
from apsg.helpers._math import atan2d, real
from apsg.helpers._notation import (
    _fmt_deg,
    fol2vec_rhr,
    format_linear,
    format_planar,
    geo2vec_planar,
    parse_quadrant_linear,
    parse_quadrant_planar,
    vec2geo_linear,
    vec2geo_linear_signed,
    vec2geo_planar,
    vec2geo_planar_signed,
)
from apsg.math._vector import Axial2, Axial3, Vector3


class Direction(Axial2):
    """
    A class to represent axial (non-oriented) 2D linear feature (direction).

    There are different way to create ``Direction`` object:

    - without arguments create default ``Direction`` D:0
    - with single argument `d`, where:

        - `d` could be Vector2-like object
        - `d` could be string 'x' or 'y' - principal axes of coordinate system
        - `d` could be tuple of (x, y) - vector components
    - with 1 argument direction
    - with 2 numerical arguments defining vector components

    Args:
        direction (float): plunge direction of linear feature in degrees.

    Examples:
        >>> dir2()
        >>> dir2('y')
        >>> dir2(45)
        >>> d = dir2(1, -1)
    """

    def __repr__(self):
        return f"D:{_fmt_deg(self.direction, azimuth=True)}"


class Lineation(Axial3):
    """
    A class to represent axial (non-oriented) linear feature (lineation).

    There are different way to create ``Lineation`` object:

    - without arguments create default ``Lineation`` L:0/0
    - with single argument `l`, where:

        - `l` could be Vector3-like object
        - `l` could be string 'x', 'y' or 'z' - principal axes of coordinate system
        - `l` could be quadrant notation string, e.g. 'N45E,30'
        - `l` could be tuple of (x, y, z) - vector components
    - with 2 arguments plunge direction and plunge
    - with 3 numerical arguments defining vector components

    Args:
        azi (float): plunge direction of linear feature in degrees.
        inc (float): plunge of linear feature in degrees.

    Examples:
        >>> lin()
        >>> lin('y')
        >>> lin(1,2,-1)
        >>> l = lin(110, 26)
        >>> l = lin('N45E,30')
    """

    def __init__(self, *args, **kwargs):
        if len(args) == 1 and isinstance(args[0], str):
            try:
                args = parse_quadrant_linear(args[0])
            except ValueError:
                pass  # not quadrant text; let Vector3.__init__ handle 'x'/'y'/'z' or raise
        super().__init__(*args, **kwargs)

    def __repr__(self):
        return f"L:{format_linear(*self.geo)}"

    def cross(self, other):
        """Return Foliation defined by two linear features."""

        return Foliation(super().cross(other))

    __pow__ = cross

    @property
    def geo(self):
        """Return tuple of plunge direction and plunge."""

        return vec2geo_linear(self)

    def to_json(self):
        """Return as JSON dict."""

        azi, inc = vec2geo_linear_signed(self)
        return {
            "datatype": type(self).__name__,
            "args": (azi, inc),
            "kwargs": self._attrs,
        }


class Foliation(Axial3):
    """
    A class to represent non-oriented planar feature (foliation).

    There are different way to create ``Foliation`` object:

    - without arguments create default ``Foliation`` S:180/0
    - with single argument `f`, where:

        - `f` could be Vector3-like object
        - `f` could be string 'x', 'y' or 'z' - principal planes of coordinate system
        - `f` could be quadrant notation string, e.g. 'N30E,40NW'
        - `f` could be tuple of (x, y, z) - vector components
    - with 2 arguments follows active notation. See apsg_conf.notation
    - with 3 numerical arguments defining vector components of plane normal

    Args:
        azi (float): dip direction (or strike) of planar feature in degrees.
        inc (float): dip of planar feature in degrees.

    Examples:
        >>> fol()
        >>> fol('y')
        >>> fol(1,2,-1)
        >>> f = fol(250, 30)
        >>> f = fol('N30E,40NW')

    """

    def __init__(self, *args, **kwargs):
        if len(args) == 0:
            args = ((0, 0, 1),)
        elif len(args) == 1 and isinstance(args[0], str):
            if axis_coords(args[0]) is None:
                try:
                    strike, dip = parse_quadrant_planar(args[0])
                except ValueError:
                    raise TypeError(
                        f"Not valid arguments for {type(self).__name__}"
                    ) from None
                args = (fol2vec_rhr(strike, dip),)
        elif len(args) == 2:
            # unlike Vector3, two angles follow the planar notation
            try:
                args = (geo2vec_planar(*args),)
            except (TypeError, ValueError) as err:
                raise type(err)(f"{type(self).__name__} {err}") from None
        super().__init__(*args, **kwargs)

    def __repr__(self):
        return f"S:{format_planar(*self.geo)}"

    def cross(self, other):
        """Return Lineation defined by intersection of planar features."""

        return Lineation(super().cross(other))

    __pow__ = cross

    @property
    def geo(self):
        """Return tuple of dip direction and dip."""

        return vec2geo_planar(self)

    def to_json(self):
        """Return as JSON dict."""

        azi, inc = vec2geo_planar_signed(self)
        return {
            "datatype": type(self).__name__,
            "args": (azi, inc),
            "kwargs": self._attrs,
        }

    def dipvec(self):
        """Return dip vector."""

        return Vector3(*vec2geo_planar(self))

    def strike(self):
        """Return strike as Direction."""

        n = self.uv()
        return Direction((atan2d(n.y, n.x) + 90) % 360)

    def pole(self):
        """Return plane normal as vector."""

        return Vector3(self)

    def rake(self, rake):
        """Return rake vector."""

        return Vector3(self.dipvec().rotate(self, rake - 90))

    def transform(self, F, **kwargs):
        """
        Return affine transformation by matrix `F`.

        Args:
            F: transformation matrix

        Keyword Args:
            norm: normalize transformed ``Foliation``. [True or False] Default False

        Examples:
            >>> # Reflexion of `y` axis.
            >>> F = [[1, 0, 0], [0, -1, 0], [0, 0, 1]]
            >>> f = fol(45, 20)
            >>> f.transform(F)
            S:315/20
        Returns:
            Foliation: The transformed foliation.
        """
        r = np.dot(self, np.linalg.inv(F))
        if kwargs.get("norm", False):
            r = r.normalized()
        return type(self)(r)


class Pair:
    """
    The class to store pair of planar and linear feature.

    When ``Pair`` object is created, both planar and linear feature are
    adjusted, so linear feature perfectly fit onto planar one. Warning
    is issued, when misfit angle is bigger than 20 degrees.

    There are different way to create ``Pair`` object:

    - without arguments create default Pair with fol(0,0) and lin(0,0)
    - with single argument `p`, where:

        - `p` could be Pair
        - `p` could be tuple of (fazi, finc, lazi, linc)
        - `p` could be tuple of (fx, fy ,fz, lx, ly, lz)
    - with 2 arguments f and l could be Vector3 like objects,
      e.g. Foliation and Lineation
    - with four numerical arguments defining `fol(fazi, finc)` and `lin(lazi, linc)`

    Args:
        fazi (float): dip azimuth of planar feature in degrees.
        finc (float): dip of planar feature in degrees.
        lazi (float): plunge direction of linear feature in degrees.
        linc (float): plunge of linear feature in degrees.

    Attributes:
        fvec (Vector3): corrected vector normal to plane.
        lvec (Vector3): corrected vector of linear feature.

    Examples:
        >>> pair()
        >>> pair(p)
        >>> pair(f, l)
        >>> pair(fazi, finc, lazi, linc)
        >>> p = pair(140, 30, 110, 26)

    """

    __slots__ = ("_attrs", "fvec", "lvec", "misfit")
    __shape__ = (6,)

    def __init__(self, *args, **kwargs):
        fvec, lvec = self._parse_vectors(args)
        fvec = Vector3(fvec)
        lvec = Vector3(lvec)
        if not (any(fvec) and any(lvec)):
            raise ValueError(f"{type(self).__name__} vectors must not be zero")
        if not any(fvec.cross(lvec)):
            raise ValueError(
                f"{type(self).__name__} lineation is parallel to the normal of the "
                "plane (misfit 90 degrees)"
            )
        # A lineation lying in the plane is perpendicular to its normal; the
        # measured deviation from 90 degrees is the misfit. Pairs beyond 20
        # degrees are warned about (SDBSession turns the warning into skipping
        # the pair).
        misfit = abs(90 - fvec.angle(lvec))
        if misfit > 20:
            warnings.warn(f"Warning: Misfit angle is {misfit:.1f} degrees.")
        # Both vectors are rotated by half the misfit, in opposite directions,
        # about the normal of the plane they span, so they become perpendicular
        # without preferring either measurement.
        ax = fvec.cross(lvec)
        ang = (lvec.angle(fvec) - 90) / 2
        self.fvec = Vector3(fvec.rotate(ax, ang))
        self.lvec = Vector3(lvec.rotate(ax, -ang))
        self.misfit = misfit
        self._attrs = checked_attrs(kwargs)

    @staticmethod
    def _parse_vectors(args):
        """Return planar and linear vectors from the constructor arguments."""
        match args:
            case ():
                return Vector3(0, 0, 1), Vector3(1, 0, 0)
            case (Pair() as p,):
                return p.fvec, p.lvec
            case (Vector3() as fvec, Vector3() as lvec):
                return fvec, lvec
            case (fazi, finc, lazi, linc):
                return Foliation(fazi, finc), Lineation(lazi, linc)
            case (data,):
                arr = np.asarray(data)
                if arr.shape == (4,):
                    fazi, finc, lazi, linc = (float(v) for v in arr)
                    return Foliation(fazi, finc), Lineation(lazi, linc)
                if arr.shape == Pair.__shape__:
                    return Vector3(arr[:3]), Vector3(arr[-3:])
        raise TypeError(
            "Not valid arguments for Pair, see help(Pair) for the accepted forms"
        )

    def __repr__(self):
        return f"P:{format_planar(*self.fol.geo)}-{format_linear(*self.lin.geo)}"

    def __eq__(self, other):
        """Return `True` if pairs are equal, otherwise `False`.

        The foliation normal and the lineation are axes, so reversing either
        of them gives the same pair.
        """
        cls = type(self)
        if not isinstance(other, cls):
            if np.asarray(other).shape == cls.__shape__:
                other = cls(other)
            else:
                return NotImplemented
        return (self.fol == other.fol) and (self.lin == other.lin)

    def __ne__(self, other):
        """Return `True` if pairs are not equal, otherwise `False`."""
        return not self == other

    def __array__(self, dtype=None, copy=None):
        return np.hstack((self.fvec, self.lvec)).astype(dtype)

    def label(self):
        """Return label."""

        return str(self)

    def to_json(self):
        """Return as JSON dict."""

        fazi, finc = vec2geo_planar_signed(self.fvec)
        lazi, linc = vec2geo_linear_signed(self.lvec)
        return {
            "datatype": type(self).__name__,
            "args": (fazi, finc, lazi, linc),
            "kwargs": self._attrs,
        }

    @classmethod
    def random(cls):
        """Random Pair."""

        lin, p = Vector3.random(), Vector3.random()
        fol = lin.cross(p).normalized()
        return cls(fol, lin)

    def rotate(self, axis, phi):
        """Rotates ``Pair`` by angle `phi` about `axis`.

        Args:
            axis (``Vector3``): axis of rotation
            phi (float): angle of rotation in degrees

        Examples:
            >>> p = pair(fol(140, 30), lin(110, 26))
            >>> p.rotate(lin(40, 50), 120)
            P:210/83-287/60

        Returns:
            Pair: The rotated pair.
        """
        try:
            axis = Vector3(axis)
        except TypeError:
            raise TypeError("Unsupported argument for rotate. Expecting Vector3")
        return type(self)(self.fvec.rotate(axis, phi), self.lvec.rotate(axis, phi))

    @property
    def rax(self):
        """Rotation axis: the cross product of ``fvec`` and ``lvec``."""
        return self.fvec.cross(self.lvec)

    @property
    def rake(self):
        """Return a rake of linear feature on planar feature of ``Pair`` in degrees."""
        return -np.degrees(
            np.arctan2(
                -self.lvec.dot(self.fol.rake(90)), self.lvec.dot(self.fol.rake(0))
            )
        )

    @property
    def fol(self):
        """Return a planar feature of ``Pair`` as ``Foliation``."""
        return Foliation(self.fvec)

    @property
    def lin(self):
        """Return a linear feature of ``Pair`` as ``Lineation``."""
        return Lineation(self.lvec)

    def transform(self, F, **kwargs):
        """Return an affine transformation of ``Pair`` by matrix `F`.

        Args:
            F: transformation matrix

        Keyword Args:
            norm: normalize transformed vectors. True or False. Default False

        Examples:
            >>> F = defgrad.from_axisangle(lin(0,0), 60)
            >>> p = pair(90, 90, 0, 50)
            >>> p.transform(F)
            P:270/30-314/23

        Returns:
            Pair: The transformed pair.
        """

        fvec = self.fol.transform(F)
        lvec = self.lin.transform(F)
        if kwargs.get("norm", False):
            fvec = fvec.normalized()
            lvec = lvec.normalized()
        return type(self)(fvec, lvec)


class Fault(Pair):
    """
    The class to store ``Pair`` with associated sense of movement.

    When ``Fault`` object is created, both planar and linear feature are
    adjusted, so linear feature perfectly fit onto planar one. Warning
    is issued, when misfit angle is bigger than 20 degrees.

    There are different way to create ``Fault`` object:

    - without arguments create default ``Fault`` with `fol(0,0)` and `lin(0,0)`
    - with single argument `p`:

        - `p` could be Pair or Fault
        - `p` could be tuple of (fazi, finc, lazi, linc, sense)
    - with 2 arguments p (Pair object) and sense
    - with 2 arguments f, l (Vector3 like objects), e.g. ``Foliation``
      and ``Lineation``
    - with 3 arguments f, l (Vector3 like objects), e.g. ``Foliation``
      and ``Lineation`` and sense
    - with 3 arguments fazi, finc, rake
    - with 5 arguments fazi, finc, lazi, linc, sense

    Args:
        fazi (float): dip azimuth of planar feature in degrees.
        finc (float): dip of planar feature in degrees.
        lazi (float): plunge direction of linear feature in degrees.
        linc (float): plunge of linear feature in degrees.
        sense (float or str): sense of movement +/-1 hanging-wall down/up. When str,
            must be one of 's', 'd', 'n', 'r'.


    Attributes:
        fvec (Vector3): corrected vector normal to plane.
        lvec (Vector3): corrected vector of linear feature.
        sense (int): sense of movement (+/-1).

    Examples:
        >>> f = fault(140, 30, 110, 26, -1)
        >>> f = fault(140, 30, 110, 26, 'r')
        >>> p = pair(140, 30, 110, 26)
        >>> f = fault(p, 'n')
        >>> f = fault(fol(120, 80), lin(32, 10), 's')

    """

    __shape__ = (7,)

    def __init__(self, *args, **kwargs):
        fvec, lvec, sense = self._parse_args(args)
        if sense is not None and Fault(fvec, lvec).sense != self.calc_sense(
            fvec, lvec, sense
        ):
            lvec = -lvec
        super().__init__(fvec, lvec, **kwargs)

    @staticmethod
    def _parse_args(args):
        """Return planar and linear vectors and the requested sense (``None``
        to keep the sense given by the vectors) from the constructor arguments."""
        match args:
            case ():
                return Vector3(0, 0, 1), Vector3(1, 0, 0), None
            case (Pair() as p,):
                return p.fvec, p.lvec, None
            case (Pair() as p, sense):
                return p.fvec, p.lvec, sense
            case (Vector3() as fvec, Vector3() as lvec):
                return fvec, lvec, None
            case (Vector3() as fvec, Vector3() as lvec, sense):
                return fvec, lvec, sense
            case (fazi, finc, rake):
                fvec = Foliation(fazi, finc)
                return fvec, fvec.rake(rake), None
            case (fazi, finc, lazi, linc, sense):
                return Foliation(fazi, finc), Lineation(lazi, linc), sense
            case (data,) if np.asarray(data).shape == (5,):
                fazi, finc, lazi, linc = (float(v) for v in data[:4])
                return Foliation(fazi, finc), Lineation(lazi, linc), data[4]
        raise TypeError(
            "Not valid arguments for Fault, see help(Fault) for the accepted forms"
        )

    @classmethod
    def calc_sense(cls, fvec, lvec, sense) -> int:
        """Return the requested sense of movement as +1 or -1.

        +1 is hanging wall down (normal), -1 hanging wall up (reverse), the
        same convention as ``Fault.sense``. A numeric `sense` is taken by its
        sign; a string is one of ``'n'`` (normal), ``'r'`` (reverse), ``'s'``
        (sinistral) or ``'d'`` (dextral). For ``'s'`` and ``'d'`` the result
        depends on the rake of `lvec` on `fvec`: sinistral is +1 when the
        absolute rake is below 90 degrees, dextral the opposite.
        """
        if not isinstance(sense, str):
            value = real(sense, "Fault sense")
            if value == 0:
                raise ValueError("Fault sense must be positive or negative, got 0")
            return 1 if value > 0 else -1
        match sense.lower():
            case "n":
                return 1
            case "r":
                return -1
            case "s" | "d":
                sinistral = 1 if abs(Pair(fvec, lvec).rake) < 90 else -1
                return sinistral if sense.lower() == "s" else -sinistral
        raise ValueError(f"Invalid sense '{sense}'. Must be one of 's', 'd', 'n', 'r'.")

    def __repr__(self):
        schar = self.sense_str
        return (
            f"F:{format_planar(*self.fol.geo)}-{format_linear(*self.lin.geo)} {schar}"
        )

    def __eq__(self, other):
        """Return `True` if pairs are equal, otherwise `False`."""
        cls = type(self)
        if not isinstance(other, cls):
            if np.asarray(other).shape == cls.__shape__:
                other = cls(other)
            else:
                return NotImplemented
        # the normal is an axis, the slip direction is a vector (it sets the sense)
        return (
            (self.fol == other.fol)
            and (self.lvec == other.lvec)
            and (self.sense == other.sense)
        )

    def __ne__(self, other):
        """Return `True` if pairs are not equal, otherwise `False`."""
        return not self == other

    def __array__(self, dtype=None, copy=None):
        return np.hstack((self.fvec, self.lvec, self.sense)).astype(dtype)

    def to_json(self):
        """Return as JSON dict."""

        fazi, finc = vec2geo_planar_signed(self.fvec)
        lazi, linc = vec2geo_linear_signed(self.lvec)
        return {
            "datatype": type(self).__name__,
            "args": (fazi, finc, lazi, linc, self.sense),
            "kwargs": self._attrs,
        }

    @classmethod
    def random(cls):
        """Random Fault."""
        import random

        lvec, p = Vector3.random(), Vector3.random()
        fvec = lvec.cross(p).normalized()
        return cls(fvec, lvec, random.choice([-1, 1]))

    @property
    def sense(self):
        """Return sense of movement, +1 hanging wall down or -1 hanging wall up."""
        return int(np.sign(self.rake))

    @property
    def sense_str(self):
        """Return sense of movement as ``'N'`` (normal), ``'R'`` (reverse),
        ``'S'`` (sinistral) or ``'D'`` (dextral).

        A fault whose rotation axis (``rax``) plunges more than 60 degrees is
        classified as strike-slip, otherwise as dip-slip.
        """
        if abs(self.rax.geo[1]) > 60:
            if abs(self.rake) < 90:
                schar = "S"
            else:
                schar = "D"
        else:
            if self.rake > 0:
                schar = "N"
            else:
                schar = "R"
        return schar

    def p_vector(self, ptangle=90):
        """Return P axis as ``Vector3``."""

        return self.fvec.rotate(self.lvec.cross(self.fvec), -ptangle / 2)

    def t_vector(self, ptangle=90):
        """Return T-axis as ``Vector3``."""

        return self.fvec.rotate(self.lvec.cross(self.fvec), ptangle / 2)

    @property
    def p(self):
        """Return P-axis as ``Lineation``."""

        return Lineation(self.p_vector())

    @property
    def t(self):
        """Return T-axis as ``Lineation``."""

        return Lineation(self.t_vector())

    @property
    def m(self):
        """Return kinematic M-plane as ``Foliation``."""

        return Foliation(self.lvec.cross(self.fvec))

    @property
    def d(self):
        """Return dihedra plane as ``Fol``."""

        return Foliation(self.lvec.cross(self.fvec).cross(self.fvec))

    def angular_misfit(self, sigma):
        """Angular misfit (°) between observed slip and predicted shear-traction direction.

        Args:
            sigma (Stress3): Stress tensor

        Returns:
            float: The angular misfit in degrees.
        """
        return self.lvec.angle(sigma.fault(self.fvec).lvec)


class Cone:
    """
    The class to store cone with given axis, secant line and revolution angle
    in degrees.

    There are different way to create ``Cone`` object according to number
    of arguments:

    - without args, you can create default``Cone`` with axis ``lin(0, 90)``,
      secant ``lin(0, 0)`` angle 360°
    - with single argument `c`, where `c` could be ``Cone``, 5-tuple of
      `(aazi, ainc, sazi, sinc, revangle)` or 7-tuple of
      `(ax, ay ,az, sx, sy, sz, revangle)`
    - with 2 arguments, axis and secant line as Vector3 like objects, or axis
      and apical angle in degrees (full revolution)
    - with 3 arguments, where axis and secant line could be Vector3 like objects,
      e.g. Lineation and third argument is revolution angle
    - with 4 arguments defining axis `lin(aazi, ainc)` and secant line
      `lin(sazi, sinc)` (full revolution)
    - with 5 arguments defining axis `lin(aazi, ainc)`, secant line
      `lin(sazi, sinc)` and angle of revolution

    Args:
        *args: Variable length argument list. See descriptions above.
        **kwargs: Additional keyword arguments.

    Attributes:
        axis (Vector3): axis of the cone
        secant (Vector3): secant line
        revangle (float): revolution angle

    Examples:
        >>> cone()
        >>> cone(c)
        >>> cone(a, s, revangle)
        >>> cone(aazi, ainc, sazi, sinc, revangle)
        >>> c = cone(140, 30, 110, 26, 360)

    """

    __slots__ = ("_attrs", "axis", "revangle", "secant")
    __shape__ = (7,)

    def __init__(self, *args, **kwargs):
        axis, secant, revangle = self._parse_args(args)
        self.axis = Vector3(axis)
        self.secant = Vector3(secant)
        self.revangle = float(revangle)
        if self.axis.angle(self.secant) > 90:
            self.secant = -self.secant
        self._attrs = checked_attrs(kwargs)

    @staticmethod
    def _parse_args(args):
        """Return axis, secant and revangle from the constructor arguments."""
        match args:
            case ():
                return Vector3(0, 0, 1), Vector3(1, 0, 0), 360
            case (Cone() as c,):
                return c.axis, c.secant, c.revangle
            case (Vector3() as axis, Vector3() as secant):
                return axis, secant, 360
            case (Vector3() as axis, apical_angle) if np.isscalar(apical_angle):
                apical_angle = real(apical_angle, "Cone apical angle")
                if not 0 <= apical_angle <= 180:
                    raise ValueError(
                        f"Cone apical angle must be in [0, 180], got {apical_angle:g}"
                    )
                # the secant is the axis tilted down by the apical angle in its
                # vertical plane, i.e. rotated about the perpendicular horizontal
                azi, _ = axis.geo
                return axis, axis.rotate(Vector3(azi + 90, 0), -apical_angle), 360
            case (Vector3() as axis, Vector3() as secant, revangle):
                return axis, secant, revangle
            case (aazi, ainc, sazi, sinc):
                return Lineation(aazi, ainc), Lineation(sazi, sinc), 360
            case (aazi, ainc, sazi, sinc, revangle):
                return Lineation(aazi, ainc), Lineation(sazi, sinc), revangle
            case (data,):
                arr = np.asarray(data)
                if arr.shape == (5,):
                    aazi, ainc, sazi, sinc, revangle = (float(v) for v in arr)
                    return Lineation(aazi, ainc), Lineation(sazi, sinc), revangle
                if arr.shape == Cone.__shape__:
                    return Vector3(arr[:3]), Vector3(arr[3:6]), arr[-1]
        raise TypeError(
            "Not valid arguments for Cone, see help(Cone) for the accepted forms"
        )

    def __repr__(self):
        azi, inc = vec2geo_linear(self.axis)
        return f"C:{format_linear(azi, inc)} [{self.apical_angle:g}]"

    def __eq__(self, other):
        cls = type(self)
        if not isinstance(other, cls):
            if np.asarray(other).shape == cls.__shape__:
                other = cls(other)
            else:
                return NotImplemented
        return (
            (self.axis == other.axis)
            and (self.secant == other.secant)
            and (self.revangle == other.revangle)
        )

    def __ne__(self, other):
        return not self == other

    def __array__(self, dtype=None, copy=None):
        return np.hstack((self.axis, self.secant, self.revangle)).astype(dtype)

    def label(self):
        """Return label."""

        return str(self)

    def to_json(self):
        """Return as JSON dict."""

        aazi, ainc = vec2geo_linear_signed(self.axis)
        sazi, sinc = vec2geo_linear_signed(self.secant)
        return {
            "datatype": type(self).__name__,
            "args": (aazi, ainc, sazi, sinc, self.revangle),
            "kwargs": self._attrs,
        }

    @classmethod
    def random(cls):
        """Random Cone."""

        axis, secant = Vector3.random(), Vector3.random()
        return cls(axis, secant, 360)

    def rotate(self, axis, phi):
        """Rotates ``Cone`` by angle `phi` about `axis`.

        Args:
            axis (``Vector3``): axis of rotation
            phi (float): angle of rotation in degrees

        Examples:
            >>> c = cone(lin(140, 30), lin(110, 26), 360)
            >>> c.rotate(lin(40, 50), 120)
            C:210/83-287/60

        Returns:
            Cone: The rotated cone.
        """
        try:
            axis = Vector3(axis)
        except TypeError:
            raise TypeError("Unsupported argument for rotate. Expecting Vector3")
        return type(self)(
            self.axis.rotate(axis, phi), self.secant.rotate(axis, phi), self.revangle
        )

    @property
    def apical_angle(self):
        """Return apical angle."""

        return self.axis.angle(self.secant)

    @property
    def rotated_secant(self):
        """Return revangle rotated secant vector."""

        return self.secant.rotate(self.axis, self.revangle)


_UNSET = object()


class Arc:
    """
    The class to store a generalized path between two vectors, with an
    optional curvature away from the plain great-circle connection.

    There are different way to create ``Arc`` object according to number
    of arguments:

    - without args, you can create default ``Arc`` from ``lin(0, 0)`` to ``lin(90, 0)``
    - with single argument `a`, where `a` could be ``Arc`` (copy constructor -- curvature,
      positive and short are inherited unless explicitly overridden) or a 6-tuple of
      `(p1x, p1y, p1z, p2x, p2y, p2z)`
    - with 2 arguments, where `p1` and `p2` are Vector3 like objects, e.g. Lineation
    - with 4 arguments defining `p1` as `lin(azi1, inc1)` and `p2` as `lin(azi2, inc2)`

    Axial endpoints (``Lineation``, ``Foliation``) are taken in the lower hemisphere,
    since a feature and its antipode are equivalent; plain ``Vector3`` endpoints are
    used as given.

    Args:
        *args: Variable length argument list. See descriptions above.

    Keyword Args:
        curvature (float): deviation of the arc from the great-circle path connecting
            `p1` and `p2`, in range 0..1. Default 0.
        positive (bool): direction of the curvature. Default True.
        short (bool): whether to take the short (<=180°) or the reflex path
            between `p1` and `p2`. Default True.
        **kwargs: Additional keyword arguments.

    Attributes:
        p1 (Vector3): arc start point
        p2 (Vector3): arc end point
        curvature (float): curvature of the arc
        positive (bool): direction of the curvature
        short (bool): short or reflex path

    Examples:
        >>> arc()
        >>> arc(a)
        >>> arc(p1, p2)
        >>> arc(p1, p2, curvature=0.5, positive=False, short=False)
        >>> arc(azi1, inc1, azi2, inc2)

    """

    __slots__ = ("_attrs", "curvature", "p1", "p2", "positive", "short")
    __shape__ = (6,)

    def __init__(
        self, *args, curvature=_UNSET, positive=_UNSET, short=_UNSET, **kwargs
    ):
        match args:
            case ():
                p1, p2 = Lineation(0, 0), Lineation(90, 0)
            case (Arc() as other,):
                p1, p2 = other.p1, other.p2
                if curvature is _UNSET:
                    curvature = other.curvature
                if positive is _UNSET:
                    positive = other.positive
                if short is _UNSET:
                    short = other.short
            case (Vector3() as p1, Vector3() as p2):
                pass
            case (azi1, inc1, azi2, inc2):
                p1, p2 = Lineation(azi1, inc1), Lineation(azi2, inc2)
            case (data,) if np.asarray(data).shape == Arc.__shape__:
                arr = np.asarray(data)
                p1, p2 = Vector3(arr[:3]), Vector3(arr[3:6])
            case _:
                raise TypeError(
                    "Not valid arguments for Arc, see help(Arc) for the accepted forms"
                )

        # A lineation/foliation and its antipode are the same feature, so axial
        # endpoints are taken in the lower hemisphere to make the path independent
        # of the (arbitrary) sign of the vector.
        p1 = p1.lower() if isinstance(p1, Axial3) else p1
        p2 = p2.lower() if isinstance(p2, Axial3) else p2
        self.p1 = Vector3(p1)
        self.p2 = Vector3(p2)
        self.curvature = float(
            np.clip(0 if curvature is _UNSET else curvature, 0.0, 1.0)
        )
        self.positive = bool(True if positive is _UNSET else positive)
        self.short = bool(True if short is _UNSET else short)
        self._attrs = checked_attrs(kwargs)

    def __repr__(self):
        azi1, inc1 = vec2geo_linear(self.p1)
        azi2, inc2 = vec2geo_linear(self.p2)
        sign = "+" if self.positive else "-"
        length = "s" if self.short else "l"
        return (
            f"A:{format_linear(azi1, inc1)}-{format_linear(azi2, inc2)} "
            f"[{self.curvature:g}{sign}{length}]"
        )

    def __eq__(self, other):
        cls = type(self)
        if not isinstance(other, cls):
            if np.asarray(other).shape == cls.__shape__:
                other = cls(other)
            else:
                return NotImplemented
        return (
            (self.p1 == other.p1)
            and (self.p2 == other.p2)
            and (self.curvature == other.curvature)
            and (self.positive == other.positive)
            and (self.short == other.short)
        )

    def __ne__(self, other):
        return not self == other

    def __array__(self, dtype=None, copy=None):
        return np.hstack((self.p1, self.p2)).astype(dtype)

    def label(self):
        """Return label."""

        return str(self)

    def to_json(self):
        """Return as JSON dict."""

        p1azi, p1inc = vec2geo_linear_signed(self.p1)
        p2azi, p2inc = vec2geo_linear_signed(self.p2)
        kwargs = dict(self._attrs)
        kwargs.update(
            curvature=self.curvature, positive=self.positive, short=self.short
        )
        return {
            "datatype": type(self).__name__,
            "args": (p1azi, p1inc, p2azi, p2inc),
            "kwargs": kwargs,
        }

    @classmethod
    def random(cls):
        """Random Arc."""

        return cls(Vector3.random(), Vector3.random())

    def rotate(self, axis, phi):
        """Rotates ``Arc`` by angle `phi` about `axis`.

        Args:
            axis (``Vector3``): axis of rotation
            phi (float): angle of rotation in degrees

        Returns:
            Arc: The rotated arc.
        """
        try:
            axis = Vector3(axis)
        except TypeError:
            raise TypeError("Unsupported argument for rotate. Expecting Vector3")
        return type(self)(
            self.p1.rotate(axis, phi),
            self.p2.rotate(axis, phi),
            curvature=self.curvature,
            positive=self.positive,
            short=self.short,
            **self._attrs,
        )

    def path(self):
        """Return list of ``Vector3`` points discretizing the arc from `p1` to `p2`.

        When `p1` and `p2` coincide the plane of the arc is undefined. A ``short``
        arc is then a zero-length path (a list with the single point `p1`), while the
        reflex one is the full closed circle. Its plane is the vertical plane through
        `p1` (for ``curvature=0``), the same plane that is used for antipodal
        endpoints.
        """

        from apsg.feature._tensor3 import Rotation3

        p1, p2 = self.p1, self.p2
        u1, u2 = p1.uv(), p2.uv()
        a0 = p1.cross(p2)
        full_circle = False
        if u1.cross(u2).magnitude() < 1e-7:
            # p1 == p2 or p1 == -p2: the great circle through them is not unique
            coincident = u1.dot(u2) > 0
            if coincident and self.short:
                return [p1]
            a0 = Vector3(0, 0, 1).cross(u1)
            if a0.magnitude() < 1e-7:  # p1 is vertical
                a0 = Vector3(1, 0, 0)
            a0 = a0.uv()
            a1 = p1 if coincident else a0.cross(p1)
            full_circle = coincident
        else:
            a1 = p1.slerp(p2, 0.5)
        a = a0.slerp(a1 if self.positive else -a1, self.curvature)
        if full_circle:
            axis, theta = a, 360
        else:
            axis, theta = Rotation3.axisangle_from_vectors_axis(p1, p2, a)
            if not self.short:
                theta = theta - 360 * np.sign(theta)
        n = max(2, abs(int(theta)))
        return [p1.rotate(axis, t * theta) for t in np.linspace(0, 1, n)]
