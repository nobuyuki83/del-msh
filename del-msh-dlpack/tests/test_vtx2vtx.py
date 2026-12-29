import numpy
import pytest
import torch

#
import del_msh_dlpack.Vtx2Vtx.numpy


def test_01():
    """
    test Vtx2Vtx for numpy
    """
    import del_msh_dlpack.TriMesh3.torch

    tri2vtx, vtx2xyz = del_msh_dlpack.TriMesh3.torch.torus(1.0, 0.3, 64, 32)
    tri2vtx, vtx2xyz = tri2vtx.numpy(), vtx2xyz.numpy()
    vtx2vtx = del_msh_dlpack.Vtx2Vtx.numpy.from_uniform_mesh(
        tri2vtx, vtx2xyz.shape[0], False
    )
    assert vtx2vtx[0].dtype == vtx2vtx[1].dtype == numpy.uint32
    #
    vtx2rhs = numpy.random.rand(vtx2xyz.shape[0], 3).astype(numpy.float32)
    vtx2lhs = numpy.zeros_like(vtx2rhs)
    vtx2lhs_tmp = vtx2lhs.copy()
    #
    lambda0 = 1.0
    del_msh_dlpack.Vtx2Vtx.numpy.graph_screened_poisson(
        *vtx2vtx, lambda0, vtx2lhs, vtx2rhs, 100, vtx2lhs_tmp
    )
    #
    residual = numpy.linalg.norm(
        vtx2lhs
        + lambda0
        * del_msh_dlpack.Vtx2Vtx.numpy.multiply_graph_laplacian(*vtx2vtx, vtx2lhs)
        - vtx2rhs
    )
    assert residual < 3.0e-5


def test_02():
    """
    test Vtx2Vtx for pytorch
    """
    import del_msh_dlpack.TriMesh3.torch
    import del_msh_dlpack.Vtx2Vtx.torch

    tri2vtx, vtx2xyz = del_msh_dlpack.TriMesh3.torch.torus(1.0, 0.3, 64, 32)
    vtx2vtx = del_msh_dlpack.Vtx2Vtx.torch.from_uniform_mesh(
        tri2vtx, vtx2xyz.shape[0], False
    )
    assert vtx2vtx[0].dtype == vtx2vtx[1].dtype == torch.uint32
    #
    vtx2rhs = torch.rand(size=(vtx2xyz.shape[0], 3)).to(torch.float32)
    vtx2lhs = torch.zeros_like(vtx2rhs)
    vtx2lhstmp = vtx2lhs.clone()
    #
    lambda0 = 1.0
    # [I + lambda * L] {vtx2lhs} = {vtx2rhs}
    # where L = [ .., -1, .., valence, ..,-1, .. ]
    del_msh_dlpack.Vtx2Vtx.torch.graph_screened_poisson(
        *vtx2vtx, lambda0, vtx2lhs, vtx2rhs, 100, vtx2lhstmp
    )
    l_vtx2lhs = del_msh_dlpack.Vtx2Vtx.torch.multiply_graph_laplacian(*vtx2vtx, vtx2lhs)
    res = vtx2lhs + lambda0 * l_vtx2lhs - vtx2rhs
    assert torch.norm(res) < 3.0e-5
    #
    if torch.cuda.is_available():
        print("test screened_poisson on gpu")
        vtx2vtx = (vtx2vtx[0].cuda(), vtx2vtx[1].cuda())
        vtx2rhs = vtx2rhs.cuda()
        vtx2lhs = torch.zeros_like(vtx2rhs).cuda()
        # [I + lambda * L] {vtx2lhs} = {vtx2rhs}
        # where L = [ .., -1, .., valence, ..,-1, .. ]
        del_msh_dlpack.Vtx2Vtx.torch.graph_screened_poisson(
            *vtx2vtx, lambda0, vtx2lhs, vtx2rhs, 100, None
        )
        l_vtx2lhs = del_msh_dlpack.Vtx2Vtx.torch.multiply_graph_laplacian(
            *vtx2vtx, vtx2lhs
        )
        res = vtx2lhs + lambda0 * l_vtx2lhs - vtx2rhs
        assert torch.norm(res) < 3.0e-5


def test_03():
    """
    test Vtx2Vtx for pytorch
    """
    import del_msh_dlpack.TriMesh3.torch
    import del_msh_dlpack.Vtx2Vtx.torch

    tri2vtx, vtx2xyz = del_msh_dlpack.TriMesh3.torch.torus(1.0, 0.3, 3, 3)
    #
    h_vtx2vtx = del_msh_dlpack.Vtx2Vtx.torch.from_uniform_mesh(
        tri2vtx, vtx2xyz.shape[0], False
    )
    if torch.cuda.is_available():
        d_vtx2vtx = del_msh_dlpack.Vtx2Vtx.torch.from_uniform_mesh(
            tri2vtx.cuda(), vtx2xyz.shape[0], False
        )
        assert torch.equal(h_vtx2vtx[0], d_vtx2vtx[0].cpu())
        assert torch.equal(h_vtx2vtx[1], d_vtx2vtx[1].cpu())
    #
    h_vtx2vtx = del_msh_dlpack.Vtx2Vtx.torch.from_uniform_mesh(
        tri2vtx, vtx2xyz.shape[0], True
    )
    if torch.cuda.is_available():
        d_vtx2vtx = del_msh_dlpack.Vtx2Vtx.torch.from_uniform_mesh(
            tri2vtx.cuda(), vtx2xyz.shape[0], True
        )
        assert torch.equal(h_vtx2vtx[0], d_vtx2vtx[0].cpu())
        assert torch.equal(h_vtx2vtx[1], d_vtx2vtx[1].cpu())


@pytest.mark.parametrize("shape", [(), (1,), (2,), (3,), (12,), (3, 4)])
def test_graph_screened_poisson_any_dimension(shape):
    import del_msh_dlpack.TriMesh3.torch as TriMesh3
    import del_msh_dlpack.Vtx2Vtx.torch as Vtx2Vtx

    tri2vtx, vtx2xyz = TriMesh3.torus(1.0, 0.3, 16, 8)
    num_vtx = vtx2xyz.shape[0]
    vtx2idx, idx2vtx = Vtx2Vtx.from_uniform_mesh(tri2vtx, num_vtx, False)
    lambda0, num_iter = 1.0, 100
    #
    offset, adj = vtx2idx.to(torch.int64), idx2vtx.to(torch.int64)
    valence = offset.diff()
    mat = torch.diag(1.0 + lambda0 * valence.to(torch.float64))
    mat[torch.repeat_interleave(torch.arange(num_vtx), valence), adj] -= lambda0
    vtx2rhs = torch.rand((num_vtx, *shape), dtype=torch.float32)
    expected = torch.linalg.solve(mat, vtx2rhs.reshape(num_vtx, -1).to(torch.float64))
    expected = expected.reshape(vtx2rhs.shape).to(torch.float32)
    #
    lhs_np = numpy.zeros_like(vtx2rhs.numpy())
    del_msh_dlpack.Vtx2Vtx.numpy.graph_screened_poisson(
        vtx2idx.numpy(), idx2vtx.numpy(), lambda0, lhs_np, vtx2rhs.numpy(), num_iter, None
    )
    torch.testing.assert_close(torch.from_numpy(lhs_np), expected, rtol=0, atol=1e-5)
    #
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        rhs = vtx2rhs.to(device)
        lhs = torch.zeros_like(rhs)
        Vtx2Vtx.graph_screened_poisson(
            vtx2idx.to(device), idx2vtx.to(device), lambda0, lhs, rhs, num_iter, None
        )
        torch.testing.assert_close(lhs.cpu(), expected, rtol=0, atol=1e-5)
        assert torch.equal(rhs.cpu(), vtx2rhs)


def test_graph_screened_poisson_shape_mismatch():
    import del_msh_dlpack.Vtx2Vtx.torch as Vtx2Vtx

    tri2vtx = torch.tensor([[0, 1, 2]], dtype=torch.uint32)
    vtx2vtx = Vtx2Vtx.from_uniform_mesh(tri2vtx, 3, False)
    with pytest.raises(AssertionError):
        Vtx2Vtx.graph_screened_poisson(
            *vtx2vtx, 1.0, torch.zeros(3, 2), torch.zeros(3, 3), 1, None
        )
