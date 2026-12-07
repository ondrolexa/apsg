import sys

import numpy as np

from apsg.feature._container import (
    ArcSet,
    BinghamClusters,
    ClusterSet,
    ConeSet,
    Direction2Set,
    EllipseSet,
    EllipsoidSet,
    FaultSet,
    FeatureSet,
    FoliationSet,
    G,
    LineationSet,
    OrientationTensor2Set,
    OrientationTensor3Set,
    PairSet,
    RotationSet,
    Stress2Set,
    Stress3Set,
    Vector2Set,
    Vector3Set,
)
from apsg.feature._distributions import (
    ACG,
    ESAG,
    AxialUniform2,
    AxialUniform3,
    AxialVonMises,
    Bingham,
    BinghamMixture,
    Cardioid,
    JonesPewsey,
    Kent,
    Lisle,
    MatrixFisher,
    OrientationDistribution,
    Uniform2,
    Uniform3,
    VonMises,
    VonMisesFisher,
    Watson,
    WrappedCauchy,
    WrappedNormal,
)
from apsg.feature._geodata import (
    Arc,
    Cone,
    Direction,
    Fault,
    Foliation,
    Lineation,
    Pair,
)
from apsg.feature._hypothesis import (
    TestResult,
    axial_common_mean_test,
    bingham_test,
    common_mean_test,
    equal_kappa_test,
    fisher_goodness_of_fit,
    fisher_kent_test,
    frame_uniformity_test,
    hodges_ajne_test,
    kuiper_test,
    likelihood_ratio_test,
    rao_spacing_test,
    rayleigh_test,
    watson_symmetry_test,
    watson_u2_test,
)
from apsg.feature._sampling import terzaghi_weights
from apsg.feature._statistics import (
    TensorBootstrap,
    anisotropy_test,
    compare_tensor_means,
    jelinek_shape,
    tensor_bootstrap,
    tensor_error_bootstrap,
)
from apsg.feature._tensor2 import (
    DeformationGradient2,
    Ellipse,
    OrientationTensor2,
    Rotation2,
    Stress2,
    VelocityGradient2,
)
from apsg.feature._tensor3 import (
    DeformationGradient3,
    Ellipsoid,
    OrientationTensor3,
    Rotation3,
    Stress3,
    VelocityGradient3,
)
from apsg.math._matrix import Matrix2, Matrix3
from apsg.math._vector import Axial2, Axial3, Vector2, Vector3

__all__ = (
    "ACG",
    "ESAG",
    "Arc",
    "ArcSet",
    "Axial2",
    "Axial3",
    "AxialUniform2",
    "AxialUniform3",
    "AxialVonMises",
    "Bingham",
    "BinghamClusters",
    "BinghamMixture",
    "Cardioid",
    "ClusterSet",
    "Cone",
    "ConeSet",
    "DeformationGradient2",
    "DeformationGradient3",
    "Direction",
    "Direction2Set",
    "Ellipse",
    "EllipseSet",
    "Ellipsoid",
    "EllipsoidSet",
    "Fault",
    "FaultSet",
    "FeatureSet",
    "Foliation",
    "FoliationSet",
    "G",
    "JonesPewsey",
    "Kent",
    "Lineation",
    "LineationSet",
    "Lisle",
    "Matrix2",
    "Matrix3",
    "MatrixFisher",
    "OrientationDistribution",
    "OrientationTensor2",
    "OrientationTensor2Set",
    "OrientationTensor3",
    "OrientationTensor3Set",
    "Pair",
    "PairSet",
    "Rotation2",
    "Rotation3",
    "RotationSet",
    "Stress2",
    "Stress2Set",
    "Stress3",
    "Stress3Set",
    "TensorBootstrap",
    "TestResult",
    "Uniform2",
    "Uniform3",
    "Vector2",
    "Vector2Set",
    "Vector3",
    "Vector3Set",
    "VelocityGradient2",
    "VelocityGradient3",
    "VonMises",
    "VonMisesFisher",
    "Watson",
    "WrappedCauchy",
    "WrappedNormal",
    "anisotropy_test",
    "axial_common_mean_test",
    "bingham_test",
    "common_mean_test",
    "compare_tensor_means",
    "equal_kappa_test",
    "fisher_goodness_of_fit",
    "fisher_kent_test",
    "frame_uniformity_test",
    "hodges_ajne_test",
    "jelinek_shape",
    "kuiper_test",
    "likelihood_ratio_test",
    "rao_spacing_test",
    "rayleigh_test",
    "tensor_bootstrap",
    "tensor_error_bootstrap",
    "terzaghi_weights",
    "watson_symmetry_test",
    "watson_u2_test",
)


def feature_from_json(obj_json):
    """Rebuild a feature, set or distribution from its ``to_json`` dict."""
    if not isinstance(obj_json, dict) or "datatype" not in obj_json:
        raise TypeError("JSON of a feature must be a dict with a 'datatype' key")
    datatype = obj_json["datatype"]
    # only the public classes of this module, not any of its attributes
    dtype_cls = getattr(sys.modules[__name__], datatype, None)
    if datatype not in __all__ or not hasattr(dtype_cls, "__mro__"):
        raise ValueError(f"Unknown datatype {datatype!r}")
    if issubclass(dtype_cls, OrientationDistribution):
        return dtype_cls.from_json(obj_json)
    if not isinstance(obj_json.get("args"), (list, tuple)):
        raise TypeError(f"JSON of {datatype} must have a list of 'args'")
    args = []
    for arg in obj_json["args"]:
        if isinstance(arg, dict):
            args.append([feature_from_json(jd) for jd in arg["collection"]])
        else:
            args.append(arg)
    kwargs = obj_json.get("kwargs", {})
    if dtype_cls in (Stress2, Stress3):
        coefs = args[0]
        if "stress_convention" not in obj_json:
            # files written before the mechanical storage hold the geological matrix
            coefs = (-np.asarray(coefs, dtype=float)).tolist()
        return dtype_cls._from_canonical(coefs, **kwargs)
    return dtype_cls(*args, **kwargs)
