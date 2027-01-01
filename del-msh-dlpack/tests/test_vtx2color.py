import pytest
import torch

import del_msh_dlpack.TriMesh3.torch
import del_msh_dlpack.Vtx2Color.torch as Vtx2Color
import del_msh_dlpack.Vtx2Vtx.torch


def test_from_uniform_mesh():
    tri2vtx, vtx2xyz = del_msh_dlpack.TriMesh3.torch.torus(1.0, 0.3, 64, 32)
    num_vtx = vtx2xyz.shape[0]
    for seed in range(3):
        num_color, vtx2color = Vtx2Color.from_uniform_mesh(tri2vtx, num_vtx, seed)
        assert vtx2color.dtype == torch.uint32
        assert vtx2color.shape == (num_vtx,)
        # vertices of a triangle have different colors
        tri2color = vtx2color.to(torch.int64)[tri2vtx.to(torch.int64)]
        assert tri2color.max() == num_color - 1
        for i, j in [(0, 1), (1, 2), (2, 0)]:
            assert torch.all(tri2color[:, i] != tri2color[:, j])
        # list of vertices for each color
        color2idx_offset, idx2vtx = Vtx2Color.color2vtx(vtx2color, num_color)
        assert color2idx_offset[0] == 0 and color2idx_offset[-1] == num_vtx
        for i_color in range(num_color):
            idx0, idx1 = int(color2idx_offset[i_color]), int(color2idx_offset[i_color + 1])
            vtxs = torch.nonzero(vtx2color.to(torch.int64) == i_color).flatten()
            assert torch.equal(idx2vtx[idx0:idx1].to(torch.int64), vtxs)
        # coloring from the adjacency
        vtx2vtx = del_msh_dlpack.Vtx2Vtx.torch.from_uniform_mesh(
            tri2vtx, num_vtx, False
        )
        num_color1, vtx2color1 = Vtx2Color.from_vtx2vtx(*vtx2vtx, seed)
        assert num_color1 == num_color
        assert torch.equal(vtx2color1, vtx2color)
        #
        if torch.cuda.is_available():
            d_num_color, d_vtx2color = Vtx2Color.from_uniform_mesh(
                tri2vtx.cuda(), num_vtx, seed
            )
            assert d_num_color == num_color
            assert d_vtx2color.device.type == "cuda"
            assert torch.equal(d_vtx2color.cpu(), vtx2color)
            d_num_color, d_vtx2color = Vtx2Color.from_vtx2vtx(
                *(v.cuda() for v in vtx2vtx), seed
            )
            assert d_num_color == num_color
            assert torch.equal(d_vtx2color.cpu(), vtx2color)
            d_color2idx_offset, d_idx2vtx = Vtx2Color.color2vtx(d_vtx2color, num_color)
            assert torch.equal(d_color2idx_offset.cpu(), color2idx_offset)
            assert torch.equal(d_idx2vtx.cpu(), idx2vtx)


def test_too_many_colors():
    """complete graph with 65 vertices"""
    n = 65
    vtx2idx = (torch.arange(n + 1) * n).to(torch.uint32)
    idx2vtx = torch.arange(n).repeat(n).to(torch.uint32)
    with pytest.raises(ValueError):
        Vtx2Color.from_vtx2vtx(vtx2idx, idx2vtx)
    if torch.cuda.is_available():
        with pytest.raises(ValueError):
            Vtx2Color.from_vtx2vtx(vtx2idx.cuda(), idx2vtx.cuda())
