import numpy as np
import pytest
import torch

from del_msh_dlpack.PolygonMesh import numpy as pm_np
from del_msh_dlpack.PolygonMesh import torch as pm_torch

# a quad (0,1,2,3) and a triangle (1,4,2) sharing the edge (1,2)
ELEM2IDX = np.array([0, 4, 7], dtype=np.uint32)
IDX2VTX = np.array([0, 1, 2, 3, 1, 4, 2], dtype=np.uint32)


def test_tri2vtx():
    tri2vtx, tri2elem = pm_np.tri2vtx(ELEM2IDX, IDX2VTX)
    assert tri2vtx.dtype == np.uint32 and tri2elem.dtype == np.uint32
    np.testing.assert_array_equal(tri2vtx, [[0, 1, 2], [0, 2, 3], [1, 4, 2]])
    np.testing.assert_array_equal(tri2elem, [0, 0, 1])
    t, e = pm_torch.tri2vtx(torch.from_numpy(ELEM2IDX), torch.from_numpy(IDX2VTX))
    np.testing.assert_array_equal(t.numpy(), tri2vtx)
    np.testing.assert_array_equal(e.numpy(), tri2elem)


def test_edge2vtx():
    edge2vtx = pm_np.edge2vtx(ELEM2IDX, IDX2VTX, 5)
    assert edge2vtx.dtype == np.uint32 and edge2vtx.shape == (6, 2)
    assert np.all(edge2vtx[:, 0] < edge2vtx[:, 1])
    assert {tuple(e) for e in edge2vtx.tolist()} == {
        (0, 1), (1, 2), (2, 3), (0, 3), (1, 4), (2, 4)
    }
    e = pm_torch.edge2vtx(torch.from_numpy(ELEM2IDX), torch.from_numpy(IDX2VTX), 5)
    np.testing.assert_array_equal(e.numpy(), edge2vtx)


def test_invalid():
    with pytest.raises(ValueError):  # a polygon with two vertices
        pm_np.tri2vtx(np.array([0, 2], np.uint32), np.array([0, 1], np.uint32))
    with pytest.raises(ValueError):  # last offset != len(idx2vtx)
        pm_np.edge2vtx(np.array([0, 4], np.uint32), IDX2VTX, 5)
    with pytest.raises(ValueError):  # vertex index out of range
        pm_np.edge2vtx(ELEM2IDX, IDX2VTX, 4)


def test_unify_two_indices():
    # quad (0,1,2,3) and triangle (1,4,2) for positions; the two polygons use different
    # normals (flat shading), so the shared vertices 1 and 2 must be split
    idx2nrm = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.uint32)
    idx2uni, uni2xyz, uni2nrm = pm_np.unify_two_indices(ELEM2IDX, IDX2VTX, idx2nrm)
    assert idx2uni.dtype == np.uint32 and len(idx2uni) == len(IDX2VTX)
    assert len(uni2xyz) == len(uni2nrm) == 7
    # each corner keeps its original pair of indices
    np.testing.assert_array_equal(uni2xyz[idx2uni], IDX2VTX)
    np.testing.assert_array_equal(uni2nrm[idx2uni], idx2nrm)
    # the pairs are unique
    assert len({(a, b) for a, b in zip(uni2xyz.tolist(), uni2nrm.tolist())}) == 7

    # smooth shading: the second index equals the first, so nothing is split
    idx2uni, uni2xyz, uni2nrm = pm_np.unify_two_indices(ELEM2IDX, IDX2VTX, IDX2VTX)
    assert len(uni2xyz) == 5
    np.testing.assert_array_equal(uni2xyz[idx2uni], IDX2VTX)

    t = pm_torch.unify_two_indices(
        torch.from_numpy(ELEM2IDX), torch.from_numpy(IDX2VTX), torch.from_numpy(idx2nrm)
    )
    expected = pm_np.unify_two_indices(ELEM2IDX, IDX2VTX, idx2nrm)
    for a, b in zip(t, expected):
        np.testing.assert_array_equal(a.numpy(), b)


def test_unify_two_indices_empty_and_invalid():
    empty = np.zeros(0, dtype=np.uint32)
    out = pm_np.unify_two_indices(np.array([0], np.uint32), empty, empty)
    assert all(len(a) == 0 for a in out)
    with pytest.raises(AssertionError):  # lengths differ
        pm_np.unify_two_indices(ELEM2IDX, IDX2VTX, IDX2VTX[:-1])


def test_extract_flagged():
    for flag, offset, vtx in [
        ([False, True], [0, 3], [1, 4, 2]),
        ([True, False], [0, 4], [0, 1, 2, 3]),
        ([True, True], ELEM2IDX, IDX2VTX),
        ([False, False], [0], []),
    ]:
        elem2flag = np.array(flag)
        o, v = pm_np.extract_flagged(ELEM2IDX, IDX2VTX, elem2flag)
        assert o.dtype == np.uint32 and v.dtype == np.uint32
        np.testing.assert_array_equal(o, offset)
        np.testing.assert_array_equal(v, vtx)
        ot, vt = pm_torch.extract_flagged(
            torch.from_numpy(ELEM2IDX), torch.from_numpy(IDX2VTX), torch.from_numpy(elem2flag)
        )
        np.testing.assert_array_equal(ot.numpy(), o)
        np.testing.assert_array_equal(vt.numpy(), v)
    with pytest.raises(AssertionError):  # flag length differs from num_elem
        pm_np.extract_flagged(ELEM2IDX, IDX2VTX, np.array([True]))
