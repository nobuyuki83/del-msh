import numpy as np
import pytest
import torch

from del_msh_dlpack.TriMesh import numpy as tm_np
from del_msh_dlpack.TriMesh import torch as tm_torch

# two triangles sharing the edge (1, 2)
TRI2VTX = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.uint32)
NEIGHBORS = [[1, 2], [0, 2, 3], [0, 1, 3], [1, 2]]


def as_lists(vtx2idx, idx2vtx):
    return [sorted(idx2vtx[vtx2idx[i] : vtx2idx[i + 1]].tolist()) for i in range(len(vtx2idx) - 1)]


@pytest.mark.parametrize("is_self", [False, True])
def test_vtx2vtx(is_self):
    expected = [sorted(n + [i]) if is_self else n for i, n in enumerate(NEIGHBORS)]
    vtx2idx, idx2vtx = tm_np.vtx2vtx(TRI2VTX, 4, is_self)
    assert vtx2idx.dtype == np.uint32 and idx2vtx.dtype == np.uint32
    assert as_lists(vtx2idx, idx2vtx) == expected

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        t_vtx2idx, t_idx2vtx = tm_torch.vtx2vtx(
            torch.from_numpy(TRI2VTX).to(device), 4, is_self
        )
        assert t_vtx2idx.device.type == device
        assert as_lists(t_vtx2idx.cpu().numpy(), t_idx2vtx.cpu().numpy()) == expected


def test_vtx2vtx_rejects_non_triangles():
    with pytest.raises(AssertionError):
        tm_np.vtx2vtx(np.array([[0, 1, 2, 3]], dtype=np.uint32), 4)


def test_tri2distance():
    m = np.iinfo(np.uint32).max
    # a strip of four triangles 0-1-2-3 and an isolated triangle 4
    tri2tri = np.array(
        [[1, m, m], [0, 2, m], [1, 3, m], [2, m, m], [m, m, m]], dtype=np.uint32
    )
    tri2dist = tm_np.tri2distance(1, tri2tri)
    assert tri2dist.dtype == np.uint32
    np.testing.assert_array_equal(tri2dist, [1, 0, 1, 2, m])
    t = tm_torch.tri2distance(1, torch.from_numpy(tri2tri))
    np.testing.assert_array_equal(t.numpy(), tri2dist)
    with pytest.raises(ValueError):
        tm_np.tri2distance(5, tri2tri)
    with pytest.raises(ValueError):
        tm_np.tri2distance(0, np.array([[7, m, m]], dtype=np.uint32))


def test_tri2tri():
    m = np.iinfo(np.uint32).max
    tri2tri = tm_np.tri2tri(TRI2VTX, 4)
    assert tri2tri.dtype == np.uint32
    # edge (1,2) of triangle 0 is edge 0 (2,1) of triangle 1
    np.testing.assert_array_equal(tri2tri, [[m, 1, m], [0, m, m]])
    t = tm_torch.tri2tri(torch.from_numpy(TRI2VTX), 4)
    np.testing.assert_array_equal(t.numpy(), tri2tri)
    with pytest.raises(ValueError):
        tm_np.tri2tri(TRI2VTX, 3)


def test_tri2distance_on_sphere():
    from del_msh_dlpack.TriMesh3 import torch as tm3_torch

    tri2vtx, vtx2xyz = tm3_torch.sphere(1.0, 16, 8)
    tri2vtx = tri2vtx.numpy()
    tri2tri = tm_np.tri2tri(tri2vtx, vtx2xyz.shape[0])
    assert np.all(tri2tri != np.iinfo(np.uint32).max)  # closed surface
    tri2dist = tm_np.tri2distance(0, tri2tri)
    assert tri2dist[0] == 0 and np.all(tri2dist < len(tri2vtx))
    # neighbors differ in distance by at most one
    assert np.all(np.abs(tri2dist[tri2tri].astype(np.int64) - tri2dist[:, None]) <= 1)


def test_tri2area_2d():
    # a counterclockwise and a clockwise triangle
    tri2vtx = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.uint32)
    vtx2xy = np.array([[0, 0], [2, 0], [0, 3]], dtype=np.float32)
    tri2area = tm_np.tri2area(tri2vtx, vtx2xy)
    assert tri2area.dtype == np.float32
    np.testing.assert_allclose(tri2area, [3.0, -3.0])
    t = tm_torch.tri2area(torch.from_numpy(tri2vtx), torch.from_numpy(vtx2xy))
    np.testing.assert_array_equal(t.numpy(), tri2area)


def test_tri2area_3d():
    from del_msh_dlpack.TriMesh3 import torch as tm3_torch

    r = 0.8
    t_tri2vtx, t_vtx2xyz = tm3_torch.sphere(r, 64, 32)
    tri2vtx, vtx2xyz = t_tri2vtx.numpy(), t_vtx2xyz.numpy()
    tri2area = tm_np.tri2area(tri2vtx, vtx2xyz)
    assert np.all(tri2area >= 0)
    assert tri2area.sum() == pytest.approx(4 * np.pi * r * r, rel=0.01)
    # same as the torch implementation in TriMesh3
    torch.testing.assert_close(
        tm_torch.tri2area(t_tri2vtx, t_vtx2xyz), tm3_torch.make_tri2area(t_tri2vtx, t_vtx2xyz)
    )


def test_tri2area_invalid():
    with pytest.raises(ValueError):  # vertex index out of range
        tm_np.tri2area(
            np.array([[0, 1, 5]], dtype=np.uint32), np.zeros((3, 2), dtype=np.float32)
        )


def test_unify_two_indices():
    # a quad split into two triangles; xyz shares vertices, uv has a seam on (1,2)
    tri2xyz = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.uint32)
    tri2uv = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32)
    tri2uni, uni2xyz, uni2uv = tm_np.unify_two_indices(tri2xyz, tri2uv)
    assert tri2uni.dtype == np.uint32 and tri2uni.shape == (2, 3)
    assert len(uni2xyz) == len(uni2uv) == 6
    np.testing.assert_array_equal(uni2xyz[tri2uni], tri2xyz)
    np.testing.assert_array_equal(uni2uv[tri2uni], tri2uv)
    # with identical index sets, nothing is split
    tri2uni, uni2a, uni2b = tm_np.unify_two_indices(tri2xyz, tri2xyz)
    assert len(uni2a) == 4
    np.testing.assert_array_equal(uni2a[tri2uni], tri2xyz)
    for a, b in zip(
        tm_torch.unify_two_indices(torch.from_numpy(tri2xyz), torch.from_numpy(tri2uv)),
        tm_np.unify_two_indices(tri2xyz, tri2uv),
    ):
        np.testing.assert_array_equal(a.numpy(), b)
    with pytest.raises(ValueError):
        tm_np.unify_two_indices(tri2xyz[:0], tri2uv[:0])


# two triangles sharing the edge (1, 2) inside the square 0-1-3-2
SQUARE_TRI2VTX = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.uint32)


def test_unify_two_indices():
    # the uv seam splits vertices 1 and 2: the two triangles use different uv indices there
    tri2uv = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32)
    tri2uni, uni2xyz, uni2uv = tm_np.unify_two_indices(SQUARE_TRI2VTX, tri2uv)
    assert tri2uni.dtype == np.uint32 and tri2uni.shape == (2, 3)
    assert len(uni2xyz) == len(uni2uv) == 6
    np.testing.assert_array_equal(uni2xyz[tri2uni], SQUARE_TRI2VTX)
    np.testing.assert_array_equal(uni2uv[tri2uni], tri2uv)
    # without a seam nothing is split
    tri2uni, uni2xyz, uni2uv = tm_np.unify_two_indices(SQUARE_TRI2VTX, SQUARE_TRI2VTX)
    assert len(uni2xyz) == 4
    np.testing.assert_array_equal(uni2xyz[tri2uni], SQUARE_TRI2VTX)
    t = tm_torch.unify_two_indices(
        torch.from_numpy(SQUARE_TRI2VTX), torch.from_numpy(tri2uv)
    )
    for a, b in zip(t, tm_np.unify_two_indices(SQUARE_TRI2VTX, tri2uv)):
        np.testing.assert_array_equal(a.numpy(), b)


@pytest.mark.parametrize("num_dim", [1, 2, 3, 4])
def test_unindexing(num_dim):
    vtx2val = np.arange(4 * num_dim, dtype=np.float32).reshape(4, num_dim)
    tri2node2val = tm_np.unindexing(SQUARE_TRI2VTX, vtx2val)
    assert tri2node2val.shape == (2, 3, num_dim) and tri2node2val.dtype == np.float32
    np.testing.assert_array_equal(tri2node2val, vtx2val[SQUARE_TRI2VTX])
    t = tm_torch.unindexing(torch.from_numpy(SQUARE_TRI2VTX), torch.from_numpy(vtx2val))
    np.testing.assert_array_equal(t.numpy(), tri2node2val)


def test_unindexing_invalid():
    with pytest.raises(ValueError):  # too many columns
        tm_np.unindexing(SQUARE_TRI2VTX, np.zeros((4, 5), dtype=np.float32))
    with pytest.raises(ValueError):  # vertex index out of range
        tm_np.unindexing(SQUARE_TRI2VTX, np.zeros((3, 2), dtype=np.float32))


def test_boundaryedge2vtx():
    bedge2vtx, tri2tri = tm_np.boundaryedge2vtx(SQUARE_TRI2VTX, 4)
    assert bedge2vtx.dtype == np.uint32 and tri2tri.dtype == np.uint32
    # the four sides of the square, each oriented as in its triangle
    assert {tuple(e) for e in bedge2vtx.tolist()} == {(0, 1), (2, 0), (1, 3), (3, 2)}
    num_tri = len(SQUARE_TRI2VTX)
    for i_tri, tri in enumerate(SQUARE_TRI2VTX):
        for i_node in range(3):
            j = tri2tri[i_tri, i_node]
            edge = (tri[(i_node + 1) % 3], tri[(i_node + 2) % 3])
            if j < num_tri:  # interior edge: the neighbor has the same edge
                assert set(edge) <= set(SQUARE_TRI2VTX[j].tolist())
            else:
                assert tuple(bedge2vtx[j - num_tri]) == edge
    b, t = tm_torch.boundaryedge2vtx(torch.from_numpy(SQUARE_TRI2VTX), 4)
    np.testing.assert_array_equal(b.numpy(), bedge2vtx)
    np.testing.assert_array_equal(t.numpy(), tri2tri)


@pytest.mark.parametrize("num_dim", [2, 3])
def test_tri2circumcenter(num_dim):
    rng = np.random.default_rng(0)
    vtx2xyz = rng.random((4, num_dim)).astype(np.float32)
    tri2cc = tm_np.tri2circumcenter(TRI2VTX, vtx2xyz)
    assert tri2cc.dtype == np.float32 and tri2cc.shape == (2, num_dim)
    for tri, cc in zip(TRI2VTX, tri2cc):
        p = vtx2xyz[tri].astype(np.float64)
        d = np.linalg.norm(p - cc, axis=1)
        np.testing.assert_allclose(d, d[0], rtol=1e-3)
        if num_dim == 3:  # on the plane of the triangle
            n = np.cross(p[1] - p[0], p[2] - p[0])
            assert abs(np.dot(cc - p[0], n)) < 1e-4
    t = tm_torch.tri2circumcenter(torch.from_numpy(TRI2VTX), torch.from_numpy(vtx2xyz))
    np.testing.assert_array_equal(t.numpy(), tri2cc)


def test_tri2circumcenter_invalid():
    with pytest.raises(ValueError):
        tm_np.tri2circumcenter(TRI2VTX, np.zeros((3, 2), np.float32))


def _cumsum(tri2area):
    return np.concatenate([[0], np.cumsum(tri2area)]).astype(np.float32)


def test_sample_uniformly():
    # two triangles whose areas are 1 and 3
    tri2vtx = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.uint32)
    vtx2xy = np.array([[0, 0], [1, 0], [0, 2], [3, 2]], dtype=np.float32)
    tri2area = tm_np.tri2area(tri2vtx, vtx2xy)
    np.testing.assert_allclose(tri2area, [1, 3])
    rng = np.random.default_rng(0)
    smpl2val01 = rng.random((20000, 2), dtype=np.float32)
    smpl2tri, smpl2r01 = tm_np.sample_uniformly(_cumsum(tri2area), smpl2val01)
    assert smpl2tri.dtype == np.uint32 and smpl2r01.shape == (20000, 2)
    # triangles are chosen in proportion to their areas
    assert np.mean(smpl2tri == 1) == pytest.approx(0.75, abs=0.02)
    # barycentric coordinates are inside the triangle
    r0, r1 = smpl2r01[:, 0], smpl2r01[:, 1]
    assert np.all(r0 >= 0) and np.all(r1 >= 0) and np.all(r0 + r1 <= 1 + 1e-6)
    # the points are uniform: their mean is the area-weighted centroid
    p = vtx2xy[tri2vtx[smpl2tri]]
    xy = r0[:, None] * p[:, 0] + r1[:, None] * p[:, 1] + (1 - r0 - r1)[:, None] * p[:, 2]
    centroid = (vtx2xy[tri2vtx].mean(axis=1) * tri2area[:, None]).sum(0) / tri2area.sum()
    np.testing.assert_allclose(xy.mean(axis=0), centroid, atol=0.03)

    t_tri, t_r01 = tm_torch.sample_uniformly(
        torch.from_numpy(_cumsum(tri2area)), torch.from_numpy(smpl2val01)
    )
    np.testing.assert_array_equal(t_tri.numpy(), smpl2tri)
    np.testing.assert_array_equal(t_r01.numpy(), smpl2r01)


def test_sample_uniformly_invalid():
    val = np.zeros((1, 2), dtype=np.float32)
    with pytest.raises(ValueError):  # does not start at 0
        tm_np.sample_uniformly(np.array([1, 2], np.float32), val)
    with pytest.raises(ValueError):  # decreasing
        tm_np.sample_uniformly(np.array([0, 2, 1], np.float32), val)
    with pytest.raises(ValueError):  # no area
        tm_np.sample_uniformly(np.array([0, 0], np.float32), val)
    with pytest.raises(ValueError):  # random number out of [0, 1]
        tm_np.sample_uniformly(np.array([0, 1], np.float32), np.full((1, 2), 2, np.float32))


def test_extract():
    m = np.iinfo(np.uint32).max
    # a strip of three triangles; keep the last two, in reverse order
    tri2vtx = np.array([[0, 1, 2], [2, 1, 3], [2, 3, 4]], dtype=np.uint32)
    vtx2xyz = np.arange(15, dtype=np.float32).reshape(5, 3)
    tri2trinew = np.array([m, 1, 0], dtype=np.uint32)
    trinew2vtxnew, num_vtx_new, vtx2vtxnew = tm_np.extract(tri2vtx, 5, tri2trinew, 2)
    assert trinew2vtxnew.dtype == np.uint32 and trinew2vtxnew.shape == (2, 3)
    assert num_vtx_new == 4
    assert vtx2vtxnew[0] == m  # vertex 0 is used only by the dropped triangle
    # carry the positions over and check every new triangle has the same corners
    vtxnew2xyz = np.zeros((num_vtx_new, 3), np.float32)
    used = vtx2vtxnew != m
    vtxnew2xyz[vtx2vtxnew[used]] = vtx2xyz[used]
    for i_tri, i_new in ((1, 1), (2, 0)):
        np.testing.assert_array_equal(
            vtxnew2xyz[trinew2vtxnew[i_new]], vtx2xyz[tri2vtx[i_tri]]
        )
    t = tm_torch.extract(torch.from_numpy(tri2vtx), 5, torch.from_numpy(tri2trinew), 2)
    np.testing.assert_array_equal(t[0].numpy(), trinew2vtxnew)
    assert t[1] == num_vtx_new
    np.testing.assert_array_equal(t[2].numpy(), vtx2vtxnew)


def test_extract_invalid():
    m = np.iinfo(np.uint32).max
    tri2vtx = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.uint32)
    for tri2trinew, num_tri_new in (
        ([0, 0], 2),  # duplicated
        ([0, m], 2),  # new triangle 1 is never filled
        ([0, 5], 2),  # out of range
    ):
        with pytest.raises(ValueError):
            tm_np.extract(tri2vtx, 4, np.array(tri2trinew, np.uint32), num_tri_new)
