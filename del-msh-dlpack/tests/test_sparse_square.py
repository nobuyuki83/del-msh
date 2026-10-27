import pathlib

import torch

import del_msh_dlpack.IoWavefrontObj.torch as IoWavefrontObj
import del_msh_dlpack.SparseSquare.torch as SparseSquare
import del_msh_dlpack.TriMesh3.torch as TriMesh3


def _to_dense(sparse: SparseSquare.Matrix):
    num_row = sparse.num_row
    rows = torch.repeat_interleave(
        torch.arange(num_row), torch.diff(sparse.row2idx.to(torch.int64))
    )
    a = torch.zeros((num_row, num_row), dtype=torch.float64)
    a[rows, sparse.idx2col.to(torch.int64)] = sparse.idx2val.to(torch.float64)
    a += torch.diag(sparse.row2val.to(torch.float64))
    return a


def test_mult_vec_cotangent_laplacian():
    path_asset = pathlib.Path(__file__).parent.parent.parent / "asset" / "bunny_1k.obj"
    tri2vtx, vtx2xyz = IoWavefrontObj.load_tri_mesh3(path_asset)
    sparse = TriMesh3.make_cotangent_laplacian(tri2vtx, vtx2xyz)
    assert isinstance(sparse, SparseSquare.Matrix)
    dense = _to_dense(sparse)
    # each row of the Laplacian sums to zero
    assert dense.sum(dim=1).abs().max() < 1.0e-3
    #
    torch.manual_seed(0)
    num_vtx = vtx2xyz.shape[0]
    x1 = torch.rand(num_vtx, dtype=torch.float32)
    y1 = torch.rand(num_vtx, dtype=torch.float32)
    y = sparse.mult_vec(x1, alpha=2.0, beta=0.5, y_vec=y1)
    y_ref = 2.0 * dense @ x1.to(torch.float64) + 0.5 * y1.to(torch.float64)
    assert (y.to(torch.float64) - y_ref).abs().max() < 1.0e-3
    #
    # scalar matrix applied to each column of (num_vtx, 3) positions
    y3 = sparse.mult_vec(vtx2xyz)
    y3_ref = dense @ vtx2xyz.to(torch.float64)
    assert (y3.to(torch.float64) - y3_ref).abs().max() < 1.0e-3
    #
    area0 = (y3 * vtx2xyz).sum().item() * 0.5
    area1 = TriMesh3.make_tri2area(tri2vtx, vtx2xyz).sum().item()
    print("area_ref:", area0, area1)
    assert abs(area0 - area1) / area1 < 1.0e-6


def test_mult_vec_autograd():
    path_asset = pathlib.Path(__file__).parent.parent.parent / "asset" / "bunny_1k.obj"
    tri2vtx, vtx2xyz = IoWavefrontObj.load_tri_mesh3(path_asset)
    lap = TriMesh3.make_cotangent_laplacian(tri2vtx, vtx2xyz)
    torch.manual_seed(0)
    num_vtx = lap.num_row
    num_idx = lap.idx2col.shape[0]
    # random values on the Laplacian's pattern give a non-symmetric matrix
    sparse = SparseSquare.Matrix(
        lap.row2idx,
        lap.idx2col,
        torch.rand(num_idx, dtype=torch.float32),
        torch.rand(num_vtx, dtype=torch.float32),
    )
    dense = _to_dense(sparse)
    alpha, beta = 2.0, 0.5
    for shape in [(num_vtx,), (num_vtx, 3)]:
        x = torch.rand(shape, dtype=torch.float32, requires_grad=True)
        y0 = torch.rand(shape, dtype=torch.float32, requires_grad=True)
        w = torch.rand(shape, dtype=torch.float32)
        y = SparseSquare.MultVec.apply(sparse, x, alpha, beta, y0)
        (y * w).sum().backward()
        dldx_ref = alpha * dense.T @ w.to(torch.float64)
        assert (x.grad.to(torch.float64) - dldx_ref).abs().max() < 1.0e-3
        assert (y0.grad - beta * w).abs().max() < 1.0e-6
    #
    # 3x3 block matrix; blocks are column-major
    blk_idx = torch.rand((num_idx, 9), dtype=torch.float32)
    blk_row = torch.rand((num_vtx, 9), dtype=torch.float32)
    sparse = SparseSquare.Matrix(lap.row2idx, lap.idx2col, blk_idx, blk_row)
    x = torch.rand((num_vtx, 3), dtype=torch.float32, requires_grad=True)
    w = torch.rand((num_vtx, 3), dtype=torch.float32)
    y = SparseSquare.MultVec.apply(sparse, x)
    (y * w).sum().backward()
    dense = torch.zeros((num_vtx * 3, num_vtx * 3), dtype=torch.float64)
    idx2row = sparse.idx2row()
    idx2col = sparse.idx2col.to(torch.int64)
    for k in range(num_idx):
        i, j = idx2row[k], idx2col[k]
        dense[i * 3 : i * 3 + 3, j * 3 : j * 3 + 3] += blk_idx[k].view(3, 3).T
    for i in range(num_vtx):
        dense[i * 3 : i * 3 + 3, i * 3 : i * 3 + 3] += blk_row[i].view(3, 3).T
    y_ref = dense @ x.detach().reshape(-1).to(torch.float64)
    assert (y.to(torch.float64).reshape(-1) - y_ref).abs().max() < 1.0e-3
    dldx_ref = dense.T @ w.reshape(-1).to(torch.float64)
    assert (x.grad.to(torch.float64).reshape(-1) - dldx_ref).abs().max() < 1.0e-3
