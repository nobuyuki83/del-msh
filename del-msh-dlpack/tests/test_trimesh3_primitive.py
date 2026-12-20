import numpy as np
import pytest
import torch

from del_msh_dlpack.TriMesh3 import numpy as tm3_np
from del_msh_dlpack.TriMesh3 import torch as tm3_torch


def signed_volume(tri2vtx, vtx2xyz):
    p0, p1, p2 = (vtx2xyz[tri2vtx[:, i].astype(np.int64)].astype(np.float64) for i in range(3))
    return np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() / 6.0


def edge_valence(tri2vtx):
    e = np.concatenate([tri2vtx[:, [0, 1]], tri2vtx[:, [1, 2]], tri2vtx[:, [2, 0]]])
    _, counts = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    return counts


def check_types(tri2vtx, vtx2xyz):
    assert tri2vtx.dtype == np.uint32 and tri2vtx.shape[1] == 3
    assert vtx2xyz.dtype == np.float32 and vtx2xyz.shape[1] == 3
    assert tri2vtx.max() < len(vtx2xyz)


def check_torch_matches(fn_np, fn_torch, *args):
    tri2vtx, vtx2xyz = fn_np(*args)
    t_tri2vtx, t_vtx2xyz = fn_torch(*args)
    np.testing.assert_array_equal(t_tri2vtx.numpy(), tri2vtx)
    np.testing.assert_array_equal(t_vtx2xyz.numpy(), vtx2xyz)


def test_capsule():
    r, l = 0.5, 2.0
    tri2vtx, vtx2xyz = tm3_np.capsule(r, l, 64, 32, 8)
    check_types(tri2vtx, vtx2xyz)
    assert np.all(edge_valence(tri2vtx) == 2)  # closed surface
    vol = np.pi * r * r * l + 4.0 / 3.0 * np.pi * r**3
    assert abs(signed_volume(tri2vtx, vtx2xyz) - vol) / vol < 0.01
    radial = np.linalg.norm(vtx2xyz[:, [0, 2]], axis=1)
    assert np.abs(vtx2xyz[:, 1]).max() == pytest.approx(0.5 * l + r, rel=1e-5)
    assert radial.max() == pytest.approx(r, rel=1e-5)
    check_torch_matches(tm3_np.capsule, tm3_torch.capsule, r, l, 16, 4, 3)


@pytest.mark.parametrize("is_center", [True, False])
def test_cylinder(is_center):
    r, l = 0.5, 2.0
    tri2vtx, vtx2xyz = tm3_np.cylinder(r, l, 64, 4, True, is_center)
    check_types(tri2vtx, vtx2xyz)
    assert np.all(edge_valence(tri2vtx) == 2)  # closed surface
    vol = np.pi * r * r * l
    assert abs(signed_volume(tri2vtx, vtx2xyz) - vol) / vol < 0.01
    y0 = -0.5 * l if is_center else 0.0
    assert vtx2xyz[:, 1].min() == pytest.approx(y0, abs=1e-6)
    assert vtx2xyz[:, 1].max() == pytest.approx(y0 + l, abs=1e-6)
    check_torch_matches(tm3_np.cylinder, tm3_torch.cylinder, r, l, 16, 3, True, is_center)


def test_cylinder_open_end():
    tri2vtx, vtx2xyz = tm3_np.cylinder(0.5, 2.0, 16, 3, False, True)
    check_types(tri2vtx, vtx2xyz)
    # every vertex lies on the side surface, and the two rims are boundary edges
    np.testing.assert_allclose(np.linalg.norm(vtx2xyz[:, [0, 2]], axis=1), 0.5, rtol=1e-5)
    assert np.sum(edge_valence(tri2vtx) == 1) == 2 * 16
    check_torch_matches(tm3_np.cylinder, tm3_torch.cylinder, 0.5, 2.0, 16, 3, False, True)


def test_hemisphere():
    r = 0.7
    tri2vtx, vtx2xyz = tm3_np.hemisphere(r, 16, 32)
    check_types(tri2vtx, vtx2xyz)
    np.testing.assert_allclose(np.linalg.norm(vtx2xyz, axis=1), r, rtol=1e-5)
    assert vtx2xyz[:, 2].min() > -1e-6
    assert np.sum(edge_valence(tri2vtx) == 1) == 32  # the equator is the only boundary
    check_torch_matches(tm3_np.hemisphere, tm3_torch.hemisphere, r, 4, 8)


@pytest.mark.parametrize(
    "fn, args",
    [
        (tm3_np.capsule, (1.0, 1.0, 2, 4, 4)),
        (tm3_np.cylinder, (1.0, 1.0, 16, 0)),
        (tm3_np.hemisphere, (1.0, 0, 8)),
        (tm3_np.hemisphere, (1.0, 4, 2)),
    ],
)
def test_invalid_division(fn, args):
    with pytest.raises(ValueError):
        fn(*args)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("num_iter", [1, 4])
def test_extend_avoid_intersection(dtype, num_iter):
    tri2vtx, vtx2xyz = tm3_torch.sphere(1.0, 16, 8)
    tri2vtx, vtx2xyz = tri2vtx.numpy(), vtx2xyz.numpy().astype(dtype)
    step = 0.05
    vtx2xyz1 = tm3_np.extend_avoid_intersection(tri2vtx, vtx2xyz, step, num_iter)
    assert vtx2xyz1.dtype == dtype and vtx2xyz1.shape == vtx2xyz.shape
    # on a sphere every vertex moves outward by about step * num_iter
    dr = np.linalg.norm(vtx2xyz1, axis=1) - np.linalg.norm(vtx2xyz, axis=1)
    np.testing.assert_allclose(dr, step * num_iter, rtol=0.3)
    t = tm3_torch.extend_avoid_intersection(
        torch.from_numpy(tri2vtx), torch.from_numpy(vtx2xyz), step, num_iter
    )
    np.testing.assert_array_equal(t.numpy(), vtx2xyz1)


def test_extend_avoid_intersection_invalid():
    tri2vtx, vtx2xyz = tm3_np.hemisphere(1.0, 4, 8)
    with pytest.raises(ValueError):
        tm3_np.extend_avoid_intersection(tri2vtx, vtx2xyz, 0.1, 0)
