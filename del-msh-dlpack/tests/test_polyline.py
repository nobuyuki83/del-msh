import numpy as np
import pytest
import torch

from del_msh_dlpack.Polyline import numpy as poly_np
from del_msh_dlpack.Polyline import torch as poly_torch


def test_helix_and_frames(tmp_path):
    xyz = poly_np.vtx2xyz_from_helix(30, 0.2, 0.2, 0.5)
    frames = poly_np.vtx2framex_from_vtx2xyz(xyz)
    assert xyz.shape == frames.shape == (30, 3)
    assert xyz.dtype == frames.dtype == np.float32
    edges = np.diff(xyz, axis=0)
    np.testing.assert_allclose(np.linalg.norm(edges, axis=1), 0.2, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(frames, axis=1), 1, atol=1e-5)
    np.testing.assert_allclose((edges * frames[:-1]).sum(axis=1), 0, atol=1e-6)
    np.testing.assert_array_equal(frames[-1], frames[-2])

    points = poly_torch.vtx2xyz_from_helix(30, 0.2, 0.2, 0.5)
    axes = poly_torch.vtx2framex_from_vtx2xyz(points)
    torch.testing.assert_close(points, torch.from_numpy(xyz))
    torch.testing.assert_close(axes, torch.from_numpy(frames))

    path = tmp_path / "helix.obj"
    poly_np.save_wavefront_obj(xyz, str(path))
    lines = path.read_text().splitlines()
    assert sum(line.startswith("v ") for line in lines) == len(xyz)
    assert [line for line in lines if line.startswith("l ")] == [
        f"l {i} {i + 1}" for i in range(1, len(xyz))
    ]
    torch_path = tmp_path / "torch.obj"
    poly_torch.save_wavefront_obj(points, str(torch_path))
    assert torch_path.read_bytes() == path.read_bytes()


@pytest.mark.parametrize("dtype", [np.uint32, np.uintp])
def test_rods(dtype):
    roots = np.array([0, 4, 7], dtype=dtype)
    offsets, neighbors = poly_np.vtx2vtx_rods(roots)
    assert offsets.dtype == neighbors.dtype == dtype
    np.testing.assert_array_equal(offsets, [0, 2, 5, 8, 10, 12, 14, 16])
    np.testing.assert_array_equal(
        neighbors, [1, 2, 0, 2, 3, 0, 1, 3, 1, 2, 5, 6, 4, 6, 4, 5]
    )

    if dtype == np.uint32:
        result = poly_torch.vtx2vtx_rods(torch.from_numpy(roots))
        torch.testing.assert_close(
            result, (torch.from_numpy(offsets), torch.from_numpy(neighbors))
        )


def test_invalid_inputs(tmp_path):
    with pytest.raises(ValueError):
        poly_np.vtx2framex_from_vtx2xyz(np.zeros((1, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        poly_np.vtx2framex_from_vtx2xyz(np.zeros((3, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        poly_np.vtx2vtx_rods(np.array([0, 3, 2], dtype=np.uint32))
    with pytest.raises(OSError):
        poly_np.save_wavefront_obj(np.zeros((2, 3), dtype=np.float32), str(tmp_path))
