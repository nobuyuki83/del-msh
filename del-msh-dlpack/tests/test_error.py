"""Invalid arguments raise ordinary exceptions with the location in the Rust code, not `PanicException`"""

import ctypes
import pathlib
import re

import numpy as np
import pytest

from del_msh_dlpack import del_msh_dlpack as rust

PATH_REPO = pathlib.Path(__file__).parents[2]
DEVICE_CUDA = 2
DEVICE_OPENCL = 4  # not supported in any build
DEVICE_METAL = 8


def _capsule(array, device_type=None):
    cap = array.__dlpack__()
    if device_type is not None:
        # `DLManagedTensor` starts with the data pointer, which is followed by the device type
        get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
        get_pointer.restype = ctypes.c_void_p
        get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        ptr = get_pointer(cap, b"dltensor")
        ctypes.c_int32.from_address(ptr + 8).value = device_type
    return cap


def _source_line(exc_info):
    """line of the Rust code in the message"""
    m = re.search(r"\[(.+\.rs):(\d+)\]$", str(exc_info.value))
    assert m, str(exc_info.value)
    path = PATH_REPO / m.group(1).replace("\\", "/")
    return path.name, path.read_text(encoding="utf-8").splitlines()[int(m.group(2)) - 1]


def _args(**kwargs):
    """arguments of `vtx2vtx_laplacian_smoothing` for a graph with one edge"""
    args = {
        "vtx2idx": np.array([0, 1, 2], np.uint32),
        "idx2vtx": np.array([1, 0], np.uint32),
        "lambda": 1.0,
        "vtx2val": np.zeros((2, 3), np.float32),
        "vtx2ave": np.zeros((2, 3), np.float32),
    }
    return {**args, **kwargs}


def _smooth(args, device_type=None):
    args = [
        _capsule(a, device_type) if isinstance(a, np.ndarray) else a
        for a in args.values()
    ]
    rust.vtx2vtx_laplacian_smoothing(*args, 1, 0)


def test_valid():
    _smooth(_args())


@pytest.mark.parametrize(
    "name, array",
    [
        ("vtx2ave", np.zeros((3, 3), np.float32)),  # shape
        ("vtx2ave", np.zeros((2, 3), np.float64)),  # data type
        ("vtx2ave", np.zeros((2, 6), np.float32)[:, ::2]),  # not contiguous
        ("vtx2ave", np.zeros(6, np.float32)),  # number of dimensions
        ("vtx2val", np.zeros(6, np.float32)),
        ("idx2vtx", np.zeros(2, np.int32)),
        ("vtx2idx", np.array(0, np.uint32)),  # scalar
    ],
)
def test_invalid_array(name, array):
    with pytest.raises(ValueError, match=f"^{name}") as exc_info:
        _smooth(_args(**{name: array}))
    file, line = _source_line(exc_info)
    assert file == "vtx2vtx.rs"
    assert name in line


def test_different_device():
    args = _args()
    caps = [_capsule(a) if isinstance(a, np.ndarray) else a for a in args.values()]
    caps[1] = _capsule(args["idx2vtx"], DEVICE_METAL)
    with pytest.raises(ValueError, match="^idx2vtx.*device"):
        rust.vtx2vtx_laplacian_smoothing(*caps, 1, 0)


def test_unsupported_device():
    with pytest.raises(NotImplementedError, match="OPENCL") as exc_info:
        _smooth(_args(), DEVICE_OPENCL)
    file, line = _source_line(exc_info)
    assert file == "vtx2vtx.rs"
    assert "unsupported_device" in line


def test_unsupported_device_edge2elem():
    arrays = [
        np.array([[0, 1], [1, 2], [2, 0]], np.uint32),  # edge2vtx
        np.array([[0, 1, 2]], np.uint32),  # tri2vtx
        np.array([0, 1, 2, 3], np.uint32),  # vtx2idx
        np.array([1, 2, 0], np.uint32),  # idx2vtx
        np.zeros((3, 2), np.uint32),  # edge2tri
    ]
    caps = [_capsule(a, DEVICE_OPENCL) for a in arrays]
    with pytest.raises(NotImplementedError, match="OPENCL"):
        rust.edge2elem_from_edge2vtx_of_tri2vtx_with_vtx2vtx(*caps, 0)


@pytest.mark.skipif(
    rust.get_cuda_driver_version()[0] != 2**32 - 1, reason="built with CUDA"
)
def test_cuda_without_feature():
    with pytest.raises(NotImplementedError, match="compile with --features cuda"):
        _smooth(_args(), DEVICE_CUDA)


@pytest.mark.skipif(rust.is_metal_supported(), reason="built with Metal")
def test_metal_without_feature():
    with pytest.raises(NotImplementedError, match="compile with --features metal"):
        _smooth(_args(), DEVICE_METAL)
