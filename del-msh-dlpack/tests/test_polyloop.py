import numpy as np
import pytest
import torch

from del_msh_dlpack.PolyLoop import numpy as loop_np
from del_msh_dlpack.PolyLoop import torch as loop_torch


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_signed_area(dtype):
    # A float32 conversion would lose the extra width in the float64 case.
    width = dtype(1.0 + 1.0e-10)
    xy = np.array([[0, 0], [width, 0], [width, 1], [0, 1]], dtype=dtype)
    assert loop_np.area2(xy) == float(width)
    assert loop_np.area2(xy[::-1]) == -float(width)
    assert loop_torch.area2(torch.from_numpy(xy)) == float(width)
    assert loop_torch.area2(torch.from_numpy(xy).T.contiguous().T) == float(width)


@pytest.mark.parametrize(
    "edge, face", [(-1.0, -1.0), (0.2, -1.0), (-1.0, 0.2), (0.2, 0.2)]
)
def test_tesselation2d(edge, face):
    xy = np.array(
        [[0, 0], [1, 0], [1, 0.6], [0.6, 0.6], [0.6, 1], [0, 1]], dtype=np.float32
    )
    tri, points = loop_np.tesselation2d(xy, resolution_edge=edge, resolution_face=face)
    assert tri.dtype == np.uint32 and points.dtype == np.float32
    assert tri.shape[1] == 3 and points.shape[1] == 2
    np.testing.assert_array_equal(points[: len(xy)], xy)
    if edge < 0 and face < 0:
        assert len(tri) == len(xy) - 2 and len(points) == len(xy)
    else:
        assert len(points) > len(xy)

    a, b, c = points[tri].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    areas = (ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]) * 0.5
    assert np.all(areas > 0)
    assert areas.sum() == pytest.approx(loop_np.area2(xy), abs=1e-5)

    t, p = loop_torch.tesselation2d(torch.from_numpy(xy), edge, face)
    torch.testing.assert_close(t, torch.from_numpy(tri))
    torch.testing.assert_close(p, torch.from_numpy(points))


def test_tesselation_with_trimesh():
    from del_msh_dlpack.TriMesh import numpy as tm_np

    xy = np.array([[0, 0], [1, 0], [1, 0.1], [0, 0.1]], dtype=np.float32)
    tri, points = loop_np.tesselation2d(xy, resolution_edge=0.11)
    centers = tm_np.tri2circumcenter(tri, points)
    bedge2vtx, _ = tm_np.boundaryedge2vtx(tri, len(points))
    assert centers.shape == (len(tri), 2)
    # a disk-like triangulation: Euler's formula V - E + F = 1 gives E = F + V - 1
    edges = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
    assert len(edges) == len(tri) + len(points) - 1
    assert len(bedge2vtx) == len(points)  # no interior vertex with resolution_face < 0
    assert tm_np.tri2area(tri, points).sum() == pytest.approx(loop_np.area2(xy))


def test_invalid_loop():
    with pytest.raises(ValueError):
        loop_np.area2(np.zeros((3, 3), dtype=np.float64))
    with pytest.raises(ValueError):
        loop_np.area2(np.zeros((3, 2), dtype=np.int32))
    with pytest.raises(ValueError):
        loop_np.tesselation2d(np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        loop_np.tesselation2d(np.zeros((3, 2), dtype=np.float32))


@pytest.mark.parametrize("resolution", [-1.0, 0.1])
@pytest.mark.parametrize(
    "xy, message",
    [
        ([[0, 1], [1, 1], [1, 0], [0, 0]], "counterclockwise"),
        ([[0, 0], [1, 1], [1, 0], [0, 1]], "intersect"),  # bow tie
        ([[0, 0], [1, 0], [2, 0]], "intersect"),  # zero area
        ([[0, 0], [2, 0], [2, 2], [1, 0], [0, 2]], "intersect"),  # vertex on edge
        ([[0, 0], [2, 0], [1, 0], [1, 1]], "intersect"),  # folded edge
    ],
)
def test_tesselation2d_not_simple(xy, message, resolution):
    xy = np.array(xy, dtype=np.float32)
    with pytest.raises(ValueError, match=message):
        loop_np.tesselation2d(xy, resolution, resolution)
    with pytest.raises(ValueError, match=message):
        loop_torch.tesselation2d(torch.from_numpy(xy), resolution, resolution)


def _circle(num_vtx, dtype):
    t = np.linspace(0, 2 * np.pi, num_vtx, endpoint=False)
    return np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], axis=1).astype(dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("num_iter", [0, 3])
def test_tube_mesh_avoid_intersection3(dtype, num_iter):
    num_vtx, step = 64, 0.05
    xyz = _circle(num_vtx, dtype)
    tri, tube = loop_np.tube_mesh_avoid_intersection3(xyz, step, num_iter)
    assert tri.dtype == np.uint32 and tri.shape == (num_vtx * 16, 3)
    assert tube.dtype == dtype and tube.shape == (num_vtx * 8, 3)
    # every edge is shared by two triangles: the tube is closed around the loop
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    _, counts = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    assert np.all(counts == 2)
    # the tube is about step * (num_iter + 1) away from the unit circle
    dist = np.hypot(np.linalg.norm(tube[:, :2], axis=1) - 1.0, tube[:, 2])
    np.testing.assert_allclose(dist, step * (num_iter + 1), rtol=0.3)

    t_tri, t_tube = loop_torch.tube_mesh_avoid_intersection3(
        torch.from_numpy(xyz), step, num_iter
    )
    np.testing.assert_array_equal(t_tri.numpy(), tri)
    np.testing.assert_array_equal(t_tube.numpy(), tube)


def test_tube_mesh_invalid():
    with pytest.raises(ValueError):  # too few vertices
        loop_np.tube_mesh_avoid_intersection3(np.zeros((2, 3), np.float32), 0.1, 1)
    with pytest.raises(ValueError):  # zero-length edge
        xyz = _circle(8, np.float32)
        xyz[1] = xyz[0]
        loop_np.tube_mesh_avoid_intersection3(xyz, 0.1, 1)
    with pytest.raises(ValueError):  # not 3D
        loop_np.tube_mesh_avoid_intersection3(np.zeros((4, 2), np.float32), 0.1, 1)
