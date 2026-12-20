import numpy as np
import pytest
import torch

from del_msh_dlpack.IoWavefrontObj import numpy as obj_np
from del_msh_dlpack.IoWavefrontObj import torch as obj_torch


def test_load_polygons(tmp_path):
    path = tmp_path / "mesh.obj"
    path.write_text(
        """mtllib colors.mtl
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 0 1
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 1
vn 0 1 0
g base
usemtl red
f 1/4/1 2/3/1 3/2/1 4/1/1
usemtl blue
f 1/1/2 5/2/2 2/3/2
"""
    )
    expected = (
        np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1]], np.float32),
        np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32),
        np.array([[0, 0, 1], [0, 1, 0]], np.float32),
        np.array([0, 4, 7], np.uint32),
        np.array([0, 1, 2, 3, 0, 4, 1], np.uint32),
        np.array([3, 2, 1, 0, 0, 1, 2], np.uint32),
        np.array([0, 0, 0, 0, 1, 1, 1], np.uint32),
        np.array([1, 1], np.uint32),
        ["_default", "base"],
        np.array([1, 2], np.uint32),
        ["_default", "red", "blue"],
        "colors.mtl",
    )
    for ref, array, tensor in zip(
        expected, obj_np.load(str(path)), obj_torch.load(path), strict=True
    ):
        if isinstance(ref, np.ndarray):
            assert array.dtype == ref.dtype and array.flags.writeable
            np.testing.assert_array_equal(array, ref)
            torch.testing.assert_close(tensor, torch.from_numpy(ref))
        else:
            assert ref == array == tensor


def test_load_without_attributes(tmp_path):
    path = tmp_path / "plain.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    for load in (obj_np.load, obj_torch.load):
        fields = load(path)
        assert fields[1].shape == (0, 2)
        assert fields[2].shape == (0, 3)
        assert fields[-1] == ""


def test_missing_file(tmp_path):
    with pytest.raises(OSError, match="missing.obj"):
        obj_np.load(tmp_path / "missing.obj")
