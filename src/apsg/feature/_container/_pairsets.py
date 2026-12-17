"""Sets of pairs (foliation + lineation) and faults."""

import csv
import warnings
from itertools import combinations
from os.path import basename

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from apsg.config import apsg_conf
from apsg.feature._container._base import (
    FeatureSet,
    _finite_float,
    _per_item,
    _read_csv_columns,
)
from apsg.feature._container._tensorsets import Stress3Set
from apsg.feature._container._vectorsets import (
    FoliationSet,
    LineationSet,
    Vector3Set,
)
from apsg.feature._distributions._frames import (
    Lisle,
    lisle_ellipses,
    lisle_moments,
    pair_arrays,
)
from apsg.feature._geodata import (
    Fault,
    Pair,
)
from apsg.feature._hypothesis import frame_uniformity_test
from apsg.feature._tensor3 import (
    OrientationTensor3,
    Rotation3,
    Stress3,
)
from apsg.math._vector import Vector3


class PairSet(FeatureSet):
    """
    Class to store set of ``Pair`` features.
    """

    __feature_class__ = Pair

    def __init__(self, data, name="Default"):
        super().__init__(data, name=name)
        if not all(isinstance(obj, Pair) for obj in data):
            raise TypeError("Data must be instances of Pair")

    def __repr__(self):
        return f"P({len(self)}) {self.name}"

    @property
    def fol(self):
        """Return Foliations of pairs as FoliationSet."""

        return FoliationSet([e.fol for e in self], name=self.name)

    @property
    def fvec(self):
        """Return planar normal vectors of pairs as Vector3Set."""

        return Vector3Set([e.fvec for e in self], name=self.name)

    @property
    def lin(self):
        """Return Lineation of pairs as LineationSet."""

        return LineationSet([e.lin for e in self], name=self.name)

    @property
    def lvec(self):
        """Return lineation vectors of pairs as Vector3Set"""

        return Vector3Set([e.lvec for e in self], name=self.name)

    misfit = _per_item("misfit", "Return array of misfits.")
    rake = _per_item(
        "rake", "Return array of rakes of linear features on planar features."
    )

    @property
    def rax(self):
        """Return vectors perpendicular to both planar and linear parts."""
        return Vector3Set([e.rax for e in self], name=self.name)

    def angle(self, other=None):
        """Return angles of all data in ``PairSet`` object."""
        res = []
        if other is None:
            res = [
                abs(Rotation3.from_two_pairs(e, f, symmetry=True).axisangle()[1])
                for e, f in combinations(self.data, 2)
            ]
        elif isinstance(other, PairSet):
            self._check_same_length(other, "angle")
            res = [
                abs(Rotation3.from_two_pairs(e, f, symmetry=True).axisangle()[1])
                for e, f in zip(self, other)
            ]
        elif isinstance(other, Pair):
            res = [
                abs(Rotation3.from_two_pairs(e, other, symmetry=True).axisangle()[1])
                for e in self
            ]
        else:
            raise TypeError("Wrong argument type!")
        return np.asarray(res)

    def ortensor(self):
        """Return Lisle (1989) orientation tensor ``OrientationTensor3`` of orientations."""
        self._require(1, "ortensor")
        return OrientationTensor3.from_pairs(self)

    def uniformity_test(self, level=0.95):
        """Test of uniformity of the pairs as orthogonal axial frames.

        The test of Arnold & Jupp (2013, eq. 5) of the frames ``(l, n)``, see
        ``frame_uniformity_test``; the sense of faults is not used.

        Args:
            level: confidence level. Default 0.95.

        Returns:
            TestResult: ``reject()`` is True when the pairs are not uniform.
        """
        self._require(1, "uniformity_test")
        return frame_uniformity_test(pair_arrays(self), level)

    def lisle_statistics(self, level=0.95):
        """Mean pair and confidence ellipses of its lineation and foliation normal.

        The mean is the pair of Lisle (1989): the lineation and the foliation
        normal are the first and the last eigenvector of the tensor
        ``mean(l l' - n n')``, which treats lineations and normals together and
        gives an orthogonal mean. The confidence ellipses are the large-sample
        (central limit theorem) regions of these eigenvectors. For faults the
        sense is not used.

        Lisle, R. (1989). The Statistical Analysis of Orthogonal Orientation Data.
            The Journal of Geology, 97(3), 360-364.

        Args:
            level: confidence level. Default 0.95.

        Returns:
            dict: with keys ``mean`` (``Pair``), ``eigenvalues`` (of the tensor,
                sum 0, ``(1, 0, -1)`` for identical pairs), ``lin`` and ``fol``
                (confidence ellipses of the mean lineation and normal, with keys
                ``mu``, ``axes`` and ``gamma`` as ``bingham_statistics``), ``n``
                and ``level``. ``Lisle.fit(pairs)`` also fits the
                concentrations of the ``Lisle`` distribution.
        """
        self._require(2, "lisle_statistics")
        X = pair_arrays(self)
        taus, vecs, moments = lisle_moments(X)
        lin, fol = lisle_ellipses(taus, vecs, moments, len(X), level)
        return {
            "mean": Pair(Vector3(vecs[2]), Vector3(vecs[0])),
            "eigenvalues": tuple(float(t) for t in taus),
            "lin": lin.as_dict(),
            "fol": fol.as_dict(),
            "n": len(X),
            "level": level,
        }

    def label(self):
        """Label used in plot legends."""
        return str(self)

    @classmethod
    def _uniform_model(cls):
        return Lisle(kappa1=0, kappa2=0)

    @classmethod
    def random_lisle(
        cls, n=100, mean=None, kappa1=1, kappa2=1, name="Default", *, rng=None
    ):
        """Return a set of random pairs sampled from the Lisle distribution
        ([`Lisle`][apsg.feature.Lisle]).

        Args:
            n: number of features. Default 100.
            mean: mean pair. Default ``Pair()``.
            kappa1: concentration of the lineations about the mean lineation.
                Default 1.
            kappa2: concentration of the frames about the mean pair.
                Default 1.
            name: name of the set. Default 'Default'.

        Keyword Args:
            rng: None, an integer seed or a ``numpy.random.Generator``.
                Default None uses numpy's global random state.

        Examples:
            >>> p = pairset.random_lisle(30, mean=pair(120, 40, 160, 34), kappa1=4, kappa2=8)

        Returns:
            PairSet: the sample.
        """
        return cls._sample(Lisle(mean, kappa1, kappa2), n, rng, name)

    @classmethod
    def from_csv(
        cls,
        filename,
        delimiter=None,
        facol=0,
        ficol=1,
        lacol=2,
        licol=3,
        name=None,
    ):
        """Read ``PairSet`` from csv file.

        Args:
            filename (str): name of CSV file to load.

        Keyword Args:
            delimiter (str): values delimiter. Default None, i.e. detected
                from the file.
            facol, ficol, lacol, licol (int or str): columns of the planar
                azimuth and inclination and the linear azimuth and
                inclination, as indexes (starting from 0) or column headers.
                Default 0, 1, 2, 3.
            name (str): name of the created ``PairSet``. Default is the
                filename without its directory part.
        """

        fazi, finc, lazi, linc = _read_csv_columns(
            filename, (facol, ficol, lacol, licol), delimiter
        )
        return cls.from_array(
            fazi,
            finc,
            lazi,
            linc,
            name=name if name is not None else basename(filename),
        )

    def to_csv(self, filename, delimiter=","):
        """Save ``PairSet`` object to csv file.

        Args:
            filename (str): name of CSV file to save.

        Keyword Args:
            delimiter (str): values delimiter. Default ','.

        Note:
            Written values are rounded according to `ndigits` settings in apsg_conf.

        Returns:
            None
        """

        n = apsg_conf.ndigits

        with open(filename, "w", newline="") as csvfile:
            fieldnames = ["fazi", "finc", "lazi", "linc"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, delimiter=delimiter)
            writer.writeheader()
            for dt in self:
                fazi, finc = dt.fol.geo
                lazi, linc = dt.lin.geo
                writer.writerow(
                    {
                        "fazi": round(fazi, n),
                        "finc": round(finc, n),
                        "lazi": round(lazi, n),
                        "linc": round(linc, n),
                    }
                )

    @classmethod
    def from_array(cls, fazis, fincs, lazis, lincs, senses=None, name="Default"):
        """Create ``PairSet`` from arrays of azimuths, inclinations and senses.

        Args:
            fazis: list or array of azimuths.
            fincs: list or array of inclinations.
            lazis: list or array of azimuths.
            lincs: list or array of inclinations.

        Keyword Args:
            name: name of ``PairSet`` object. Default is 'Default'.
        Returns:
            PairSet: The created feature set.
        """

        return cls(
            [
                cls.__feature_class__(fazi, finc, lazi, linc)
                for fazi, finc, lazi, linc in zip(fazis, fincs, lazis, lincs)
            ],
            name=name,
        )


def _michael_rows(normal):
    """The three rows of Michael's linear system for a fault plane `normal`.

    They are the components of the shear traction
    tau = sigma n - (n . sigma n) n (Michael 1984, eq. 2) on the plane with
    normal n, written out for the unknowns s11, s12, s13, s22, s23 with
    s33 = -(s11 + s22). The coefficients are frame independent (the same as in
    Michael's eq. 3 and in SATSI).
    """
    nx, ny, nz = normal
    return [
        [
            nx * (1 - nx**2 + nz**2),
            ny * (1 - 2 * nx**2),
            nz * (1 - 2 * nx**2),
            -nx * (ny**2 - nz**2),
            -2 * nx * ny * nz,
        ],
        [
            -ny * (nx**2 - nz**2),
            nx * (1 - 2 * ny**2),
            -2 * nx * ny * nz,
            ny * (1 - ny**2 + nz**2),
            nz * (1 - 2 * ny**2),
        ],
        [
            -nz * (1 + nx**2 - nz**2),
            -2 * nx * ny * nz,
            nx * (1 - 2 * nz**2),
            -nz * (1 + ny**2 - nz**2),
            ny * (1 - 2 * nz**2),
        ],
    ]


# condition number of Michael's system above which the data are considered
# to constrain the tensor poorly: about 2-3 for ten or more randomly oriented
# faults, above 10 when the fault normals cluster within a few degrees
_POOR_CONDITION = 10


def _michael_system(faults):
    """Michael's linear system ``A x = d`` of a sequence of faults."""
    A = np.empty((3 * len(faults), 5))
    d = np.empty(3 * len(faults))
    for i, fault in enumerate(faults):
        A[3 * i : 3 * i + 3] = _michael_rows(fault.fvec._coords)
        d[3 * i : 3 * i + 3] = fault.lvec._coords
    return A, d


def _inversion_problem(faults, method):
    """Why the faults cannot determine a stress tensor, or ``None``."""
    A, _ = _michael_system(faults)
    rank = np.linalg.matrix_rank(A) if len(faults) else 0
    if rank < 5:
        return (
            f"the fault data have rank {rank}, 5 is needed (at least three "
            "faults of sufficiently different orientation)"
        )
    if method == "angelier":
        # one equation per distinct fault and four unknowns; n l' does not
        # change when the normal and the slip vector are both reversed
        axes = [np.outer(f.fvec._coords, f.lvec._coords).ravel() for f in faults]
        distinct = len(np.unique(np.round(axes, 6), axis=0))
        if distinct < 4:
            return f"at least four different faults are needed, got {distinct}"
    return None


def _michael_inversion(faults):
    """Linear inversion for the deviatoric stress tensor components."""
    A, d = _michael_system(faults)
    x, _, _, _ = np.linalg.lstsq(A, d, rcond=None)
    s11, s12, s13, s22, s23 = x
    s33 = -(s11 + s22)
    solution = np.array([[s11, s12, s13], [s12, s22, s23], [s13, s23, s33]])
    # Michael's n points from the footwall into the hanging wall and his
    # stress is tension positive. Fault.fvec is the opposite normal (as
    # in Stress3.fault, lvec = -tau(fvec)), so the solution is minus the
    # tension-positive tensor, whatever stress_convention is active.
    return Stress3._from_canonical(-solution)


def _reduced_stress(rotvecs, ratios):
    """Compression positive reduced tensors with principal values (1, R, 0).

    `rotvecs` is (M, 3) and `ratios` (M,); the columns of each rotation are the
    directions of sigma1, sigma2 and sigma3.
    """
    R = Rotation.from_rotvec(rotvecs).as_matrix()
    values = np.zeros((len(R), 3))
    values[:, 0] = 1
    values[:, 1] = ratios
    return (R * values[:, None, :]) @ R.transpose(0, 2, 1)


def _slip_residuals(tensors, normals, slips):
    """Predicted minus observed unit slip vectors, shape (M, N, 3).

    The squared length of a residual is 4 sin^2(alpha / 2) of the angle alpha
    between the two.
    """
    traction = np.einsum("mij,nj->mni", tensors, normals)
    normal_part = np.einsum("mni,ni->mn", traction, normals)
    shear = traction - normal_part[..., None] * normals
    length = np.linalg.norm(shear, axis=2, keepdims=True)
    return shear / np.maximum(length, 1e-12) - slips


def _angelier_inversion(faults, n_orientations=1000, n_starts=12):
    """Search for the reduced tensor with the least slip-shear misfit."""
    normals = np.array([f.fvec._coords for f in faults], dtype=float)
    slips = np.array([f.lvec._coords for f in faults], dtype=float)

    # coarse search over uniformly distributed orientations and stress ratios,
    # seeded so that the same data always give the same result
    q = np.random.default_rng(0).standard_normal((n_orientations, 4))
    rotvecs = Rotation.from_quat(q).as_rotvec()
    ratios = np.linspace(0.05, 0.95, 10)
    rotvecs = np.repeat(rotvecs, len(ratios), axis=0)
    ratios = np.tile(ratios, n_orientations)
    misfit = np.concatenate(
        [
            (
                _slip_residuals(
                    _reduced_stress(rotvecs[i : i + 1000], ratios[i : i + 1000]),
                    normals,
                    slips,
                )
                ** 2
            ).sum(axis=(1, 2))
            for i in range(0, len(ratios), 1000)
        ]
    )

    def residuals(x):
        return _slip_residuals(
            _reduced_stress(x[None, :3], x[3:]), normals, slips
        ).ravel()

    # the misfit has several minima, so refine the best few starting points
    best = min(
        (
            least_squares(
                residuals,
                np.append(rotvecs[i], ratios[i]),
                bounds=([-np.inf] * 3 + [0], [np.inf] * 3 + [1]),
            )
            for i in np.argsort(misfit)[:n_starts]
        ),
        key=lambda fit: fit.cost,
    )
    C = _reduced_stress(best.x[None, :3], best.x[3:])[0]
    # the predicted slip is the shear of the compression positive tensor on
    # fvec, so the mechanical (tension positive) deviator is its negative
    return Stress3._from_canonical(np.trace(C) / 3 * np.eye(3) - C)


_INVERSIONS = {"michael": _michael_inversion, "angelier": _angelier_inversion}


class FaultSet(PairSet):
    """
    Class to store set of ``Fault`` features.
    """

    __feature_class__ = Fault

    def __init__(self, data, name="Default"):
        super().__init__(data, name=name)
        if not all(isinstance(obj, Fault) for obj in data):
            raise TypeError("Data must be instances of Fault")

    def __repr__(self):
        return f"F({len(self)}) {self.name}"

    sense = _per_item("sense", "Return array of sense values.")
    sense_str = _per_item("sense_str", "Return array of sense characters.")

    def p_vector(self, ptangle=90):
        """Return p-axes of FaultSet as Vector3Set."""

        return Vector3Set([e.p_vector(ptangle) for e in self], name=self.name)

    def t_vector(self, ptangle=90):
        """Return t-axes of FaultSet as Vector3Set."""

        return Vector3Set([e.t_vector(ptangle) for e in self], name=self.name)

    @property
    def p(self):
        """Return p-axes of FaultSet as LineationSet."""

        return LineationSet([e.p for e in self], name=self.name + "-P")

    @property
    def t(self):
        """Return t-axes of FaultSet as LineationSet."""

        return LineationSet([e.t for e in self], name=self.name + "-T")

    @property
    def m(self):
        """Return m-planes of FaultSet as FoliationSet."""

        return FoliationSet([e.m for e in self], name=self.name + "-M")

    @property
    def d(self):
        """Return dihedra planes of FaultSet as FoliationSet."""

        return FoliationSet([e.d for e in self], name=self.name + "-D")

    def angle(self, other=None):
        """Return angles of all data in ``FaultSet`` object."""
        res = []
        if other is None:
            res = [
                abs(Rotation3.from_two_pairs(e, f, symmetry=False).axisangle()[1])
                for e, f in combinations(self.data, 2)
            ]
        elif isinstance(other, FaultSet):
            self._check_same_length(other, "angle")
            res = [
                abs(Rotation3.from_two_pairs(e, f, symmetry=False).axisangle()[1])
                for e, f in zip(self, other)
            ]
        elif isinstance(other, Fault):
            res = [
                abs(Rotation3.from_two_pairs(e, other, symmetry=False).axisangle()[1])
                for e in self
            ]
        else:
            raise TypeError("Wrong argument type!")
        return np.asarray(res)

    @classmethod
    def _sample(cls, dist, n, rng, name):
        # the sense of a fault follows the sign of its lineation, which is
        # random in a sample of pairs
        pairs = PairSet._sample(dist, n, rng, name)
        return cls([Fault(p) for p in pairs], name=name)

    @classmethod
    def from_csv(
        cls,
        filename,
        delimiter=None,
        sense_str=False,
        facol=0,
        ficol=1,
        lacol=2,
        licol=3,
        scol=4,
        name=None,
    ):
        """Read ``FaultSet`` from csv file.

        Args:
            filename (str): name of CSV file to load.

        Keyword Args:
            delimiter (str): values delimiter. Default None, i.e. detected
                from the file.
            sense_str (bool): True when the sense column holds N, R, S or D,
                False when it holds integers. Default False.
            facol, ficol, lacol, licol, scol (int or str): columns of the
                planar azimuth and inclination, the linear azimuth and
                inclination and the sense, as indexes (starting from 0) or
                column headers. Default 0, 1, 2, 3, 4.
            name (str): name of the created ``FaultSet``. Default is the
                filename without its directory part.
        """

        fazi, finc, lazi, linc, sense = _read_csv_columns(
            filename,
            (facol, ficol, lacol, licol, scol),
            delimiter,
            convert=(*(_finite_float,) * 4, str if sense_str else int),
        )
        return cls.from_array(
            fazi,
            finc,
            lazi,
            linc,
            sense,
            name=name if name is not None else basename(filename),
        )

    def to_csv(self, filename, delimiter=",", sense_str=False):
        """Save ``FaultSet`` object to csv file.

        Args:
            filename (str): name of CSV file to save.

        Keyword Args:
            delimiter (str): values delimiter. Default ','.
            sense_str (bool): save sense as N, R, S or D. Default False.

        Note:
            Written values are rounded according to `ndigits` settings in apsg_conf.

        Returns:
            None
        """

        n = apsg_conf.ndigits

        with open(filename, "w", newline="") as csvfile:
            fieldnames = ["fazi", "finc", "lazi", "linc", "sense"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, delimiter=delimiter)
            writer.writeheader()
            for dt in self:
                fazi, finc = dt.fol.geo
                lazi, linc = dt.lin.geo
                writer.writerow(
                    {
                        "fazi": round(fazi, n),
                        "finc": round(finc, n),
                        "lazi": round(lazi, n),
                        "linc": round(linc, n),
                        "sense": dt.sense_str if sense_str else dt.sense,
                    }
                )

    @classmethod
    def from_array(cls, fazis, fincs, lazis, lincs, senses=None, name="Default"):
        """Create ``FaultSet`` from arrays of azimuths, inclinations and senses.

        Args:
            fazis: list or array of azimuths.
            fincs: list or array of inclinations.
            lazis: list or array of azimuths.
            lincs: list or array of inclinations.
            senses: list or array of senses.

        Keyword Args:
            name: name of ``FaultSet`` object. Default is 'Default'.
        Returns:
            FaultSet: The created feature set.
        """
        if senses is None:
            senses = []
        return cls(
            [
                cls.__feature_class__(fazi, finc, lazi, linc, sense)
                for fazi, finc, lazi, linc, sense in zip(
                    fazis, fincs, lazis, lincs, senses
                )
            ],
            name=name,
        )

    def stress_inversion(self, bootstrap=False, n=100, method="michael"):
        """Stress inversion from fault-slip data.

        Both methods assume that one homogeneous stress tensor explains all the
        faults and that each slip vector is parallel to the shear traction
        resolved on its fault plane. Fault-slip data determine only the
        orientations of the principal stresses (σ1, σ2, σ3) and the stress
        ratio R, so the result is a trace-free (deviatoric) tensor whose
        absolute magnitudes have no meaning.

        `method="michael"` is the linear inversion of Michael (1984). It also
        assumes that the shear traction has the same magnitude on every fault,
        which turns the problem into a linear least-squares one (three
        equations per fault, five unknowns, σ33 = -(σ11 + σ22)). It is fast,
        but it is biased when that assumption does not hold.

        `method="angelier"` searches the three orientation angles and R for the
        least sum of sin²(α/2), where α is the angle between the observed slip
        and the predicted shear traction (the function S2 of Angelier, 1984).
        It uses the sense of slip and assumes nothing about shear magnitudes.
        The result is scaled to σ1 - σ3 = 1. It takes about a second per
        inversion, so a bootstrap of 100 samples takes tens of seconds.

        The two methods agree for data one stress explains well, but can differ
        strongly for data it fits poorly. Compare them with `angular_misfit`.

        Args:
            bootstrap (bool): When True return set of stress tensors. Resamples
                which cannot determine a tensor are drawn again.
            n (int): number of bootstrapped samples. Default 100.
            method (str): "michael" (default) or "angelier".

        Returns:
            Stress3: Stress inversion from fault-slip data, or a ``Stress3Set``
                when `bootstrap` is True.

        Raises:
            ValueError: When `method` is unknown or the data cannot determine
                a tensor: the linear system has rank below 5 or, for
                "angelier", there are fewer than four different faults.

        Warns:
            UserWarning: When the fault orientations constrain the tensor
                poorly (badly conditioned linear system). The condition number
                of Michael's system is used for both methods.

        References:
            Michael, A.J. (1984). Determination of stress from slip data:
                faults and folds. Journal of Geophysical Research 89(B13),
                11517-11526.
            Angelier, J. (1984). Tectonic analysis of fault slip data sets.
                Journal of Geophysical Research 89(B7), 5835-5848.
        """

        if method not in _INVERSIONS:
            raise ValueError(
                f"Unknown method {method!r}, expected 'michael' or 'angelier'"
            )
        faults = list(self)
        problem = _inversion_problem(faults, method)
        if problem is not None:
            raise ValueError(f"Stress inversion is not possible: {problem}")
        condition = np.linalg.cond(_michael_system(faults)[0])
        if condition > _POOR_CONDITION:
            warnings.warn(
                "The fault orientations constrain the stress tensor poorly "
                f"(condition number {condition:.0f}), the result is unreliable.",
                UserWarning,
                stacklevel=2,
            )
        invert = _INVERSIONS[method]
        if not bootstrap:
            return invert(faults)
        results = []
        for _ in range(100 * n):
            if len(results) == n:
                break
            sample = list(next(self.bootstrap(n=1)))
            if _inversion_problem(sample, method) is None:
                results.append(invert(sample))
        if len(results) < n:
            raise ValueError(
                "Too few bootstrap samples can determine a stress tensor, add more data"
            )
        return Stress3Set(results)

    def angular_misfit(self, sigma):
        """Angular misfit (°) between observed slip and predicted shear-traction direction.

        Args:
            sigma (Stress3): Stress tensor

        Returns:
            np.ndarray: Array of angular misfits in degrees.
        """
        return np.array([f.angular_misfit(sigma) for f in self])
