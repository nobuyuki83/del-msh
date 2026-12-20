import numpy as np
import pytest
import torch

from del_msh_dlpack.UniformMesh import numpy as um_np
from del_msh_dlpack.UniformMesh import torch as um_torch

M = np.iinfo(np.uint32).max


def check_symmetric(elem2elem):
    # if j is adjacent to i, then i is adjacent to j
    for i, adj in enumerate(elem2elem):
        for j in adj:
            if j != M:
                assert i in elem2elem[j]


def test_triangle():
    # two triangles sharing the edge (1, 2)
    tri2vtx = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.uint32)
    poly = um_np.elem2elem_polygon_indexing(tri2vtx, 4)
    simp = um_np.elem2elem_simplex_indexing(tri2vtx, 4)
    assert poly.dtype == np.uint32 and poly.shape == (2, 3)
    # polygon: face i is the edge (i, i+1); the shared edge is face 1 of tri 0, face 0 of tri 1
    np.testing.assert_array_equal(poly, [[M, 1, M], [0, M, M]])
    # simplex: face i is opposite to node i; the shared edge is opposite to node 0 / node 2
    np.testing.assert_array_equal(simp, [[1, M, M], [M, M, 0]])
    t = um_torch.elem2elem_polygon_indexing(torch.from_numpy(tri2vtx), 4)
    np.testing.assert_array_equal(t.numpy(), poly)
    t = um_torch.elem2elem_simplex_indexing(torch.from_numpy(tri2vtx), 4)
    np.testing.assert_array_equal(t.numpy(), simp)


def test_quad_grid():
    # 2x2 grid of quads on a 3x3 grid of vertices
    quad2vtx = np.array(
        [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]], dtype=np.uint32
    )
    elem2elem = um_np.elem2elem_polygon_indexing(quad2vtx, 9)
    np.testing.assert_array_equal(
        elem2elem, [[M, 1, 2, M], [M, M, 3, 0], [0, 3, M, M], [1, M, M, 2]]
    )


def test_tet():
    # two tetrahedra sharing the face (1, 2, 3)
    tet2vtx = np.array([[0, 1, 2, 3], [4, 1, 3, 2]], dtype=np.uint32)
    elem2elem = um_np.elem2elem_simplex_indexing(tet2vtx, 5)
    np.testing.assert_array_equal(elem2elem, [[1, M, M, M], [0, M, M, M]])


def test_line():
    # a polyline 0-1-2-3: face i of a segment is its node 1 - i
    line2vtx = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.uint32)
    elem2elem = um_np.elem2elem_simplex_indexing(line2vtx, 4)
    np.testing.assert_array_equal(elem2elem, [[1, M], [2, 0], [M, 1]])


def test_sphere_is_closed():
    from del_msh_dlpack.TriMesh3 import torch as tm3_torch

    tri2vtx, vtx2xyz = tm3_torch.sphere(1.0, 32, 16)
    tri2vtx = tri2vtx.numpy()
    for fn in (um_np.elem2elem_polygon_indexing, um_np.elem2elem_simplex_indexing):
        elem2elem = fn(tri2vtx, len(vtx2xyz))
        assert np.all(elem2elem != M)
        check_symmetric(elem2elem)


def test_with_tri2distance():
    from del_msh_dlpack.TriMesh import numpy as tm_np

    # a strip of three triangles
    tri2vtx = np.array([[0, 1, 2], [2, 1, 3], [2, 3, 4]], dtype=np.uint32)
    tri2tri = um_np.elem2elem_polygon_indexing(tri2vtx, 5)
    np.testing.assert_array_equal(tm_np.tri2distance(0, tri2tri), [0, 1, 2])


def test_invalid():
    with pytest.raises(ValueError):  # vertex index out of range
        um_np.elem2elem_polygon_indexing(np.array([[0, 1, 5]], np.uint32), 3)
    with pytest.raises(ValueError):  # a polygon must have 3 or 4 nodes
        um_np.elem2elem_polygon_indexing(np.array([[0, 1]], np.uint32), 2)
    with pytest.raises(ValueError):  # no simplex has 5 nodes
        um_np.elem2elem_simplex_indexing(np.array([[0, 1, 2, 3, 4]], np.uint32), 5)


def test_elem2group():
    import numpy as np
    import torch
    from del_msh_dlpack.UniformMesh import numpy as um_np
    from del_msh_dlpack.UniformMesh import torch as um_torch

    # two triangles sharing an edge, a separate triangle, and a quad mesh of two quads
    tri2vtx = np.array([[0, 1, 2], [2, 1, 3], [4, 5, 6]], dtype=np.uint32)
    num_group, elem2group = um_np.elem2group(um_np.elem2elem_polygon_indexing(tri2vtx, 7))
    assert num_group == 2 and elem2group.dtype == np.uint32
    assert elem2group[0] == elem2group[1] != elem2group[2]
    quad2vtx = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [6, 7, 9, 8]], dtype=np.uint32)
    elem2elem = um_np.elem2elem_polygon_indexing(quad2vtx, 10)
    num_group, elem2group = um_np.elem2group(elem2elem)
    assert num_group == 2 and elem2group[0] == elem2group[1] != elem2group[2]
    n, g = um_torch.elem2group(torch.from_numpy(elem2elem))
    assert n == num_group
    np.testing.assert_array_equal(g.numpy(), elem2group)
    with pytest.raises(ValueError):
        um_np.elem2group(np.array([[5, 0, 0]], dtype=np.uint32))
