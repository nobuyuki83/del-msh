from dataclasses import dataclass
from typing import Any, Literal, Union

# PyCapsule returned by `tensor.__dlpack__()`; Python < 3.13 has no public type for it
DLPackCapsule = Any


@dataclass(frozen=True)
class ScreenedPoisson:
    lambda_: float


@dataclass(frozen=True)
class Elastic:
    nu: float


Model = Union[ScreenedPoisson, Elastic]


def filter_bruteforce(
    vtx2co: DLPackCapsule,
    vtx2rhs: DLPackCapsule,
    wtx2co: DLPackCapsule,
    wtx2lhs: DLPackCapsule,
    model: Model,
    kernel_distribution_radius: DLPackCapsule | float,
    stream_ptr: int = 0,
) -> None:
    """The radius is a number (shared by all the source points) or a per-source-point
    array (DLPack capsule); the Rust side tells them apart."""
    match model:
        case ScreenedPoisson(lambda_=model_param):
            from ..del_msh_dlpack import nbody_bruteforce_spoisson as filter_fn
        case Elastic(nu=model_param):
            from ..del_msh_dlpack import nbody_bruteforce_elastic as filter_fn
        case _:
            raise TypeError(f"unsupported model: {model!r}")
    filter_fn(
        vtx2co,
        vtx2rhs,
        wtx2co,
        wtx2lhs,
        model_param,
        kernel_distribution_radius,
        stream_ptr,
    )


def filter_with_acceleration(
    vtx2co: DLPackCapsule,
    vtx2rhs: DLPackCapsule,
    wtx2co: DLPackCapsule,
    wtx2lhs: DLPackCapsule,
    model: Model,
    transform_world2unit: DLPackCapsule,
    idx2jdx_offset: DLPackCapsule,
    jdx2vtx: DLPackCapsule,
    onodes: DLPackCapsule,
    onode2center: DLPackCapsule,
    onode2depth: DLPackCapsule,
    onode2gcunit: DLPackCapsule,
    onode2rhs: DLPackCapsule,
    theta: float,
    kernel_distribution_radius: DLPackCapsule | float,
    stream_ptr: int,
) -> None:
    """For a shared radius, onode2rhs sums the original source vectors.

    For per-source radii, weight each source before summing by its radius
    (elastic) or radius * exp(radius / sqrt(lambda)) (screened Poisson).
    Keep vtx2rhs unweighted for direct interactions.
    """
    match model:
        case ScreenedPoisson(lambda_=model_param):
            from ..del_msh_dlpack import nbody_acceleration_spoisson as filter_fn
        case Elastic(nu=model_param):
            from ..del_msh_dlpack import nbody_acceleration_elastic as filter_fn
        case _:
            raise TypeError(f"unsupported model: {model!r}")
    filter_fn(
        vtx2co,
        vtx2rhs,
        wtx2co,
        wtx2lhs,
        model_param,
        kernel_distribution_radius,
        transform_world2unit,
        idx2jdx_offset,
        jdx2vtx,
        onodes,
        onode2center,
        onode2depth,
        onode2gcunit,
        onode2rhs,
        theta,
        stream_ptr,
    )
