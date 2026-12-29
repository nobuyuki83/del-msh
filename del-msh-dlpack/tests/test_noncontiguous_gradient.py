"""The gradient given to `backward` is not contiguous if the loss is the sum of the output"""

import pytest
import torch
import del_msh_dlpack.DifferentiableAntialias.torch as DifferentiableAntialias
import del_msh_dlpack.EdgeGrad.torch as EdgeGrad
import del_msh_dlpack.Edge2Vtx.torch as Edge2Vtx
import del_msh_dlpack.Mat44.torch as Mat44
import del_msh_dlpack.Pix2Tri.torch as Pix2Tri
import del_msh_dlpack.TriMesh3.torch as TriMesh3
import del_msh_dlpack.Vtx2Vtx.torch as Vtx2Vtx

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def compare_with_contiguous(func, x):
    """`func(x).sum()` should have the same gradient as the one with contiguous weights"""
    grads = []
    for is_contiguous in [False, True]:
        x1 = x.detach().clone().requires_grad_(True)
        y = func(x1)
        if is_contiguous:
            y.backward(torch.ones_like(y).contiguous())
        else:
            y.sum().backward()
        grads.append(x1.grad)
    assert torch.allclose(grads[0], grads[1], atol=1.0e-5)
    # the last two axes are swapped
    x1 = x.detach().clone().requires_grad_(True)
    y = func(x1)
    y.backward(torch.ones_like(y.transpose(-1, -2)).contiguous().transpose(-1, -2))
    assert torch.allclose(x1.grad, grads[1], atol=1.0e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_mesh(device):
    tri2vtx, vtx2xyz = [t.to(device) for t in TriMesh3.torus(1.3, 0.4, 16, 8)]
    vtx2idx, idx2vtx = Vtx2Vtx.from_uniform_mesh(tri2vtx, vtx2xyz.shape[0], False)
    compare_with_contiguous(
        lambda x: Vtx2Vtx.GraphLaplacian.apply(vtx2idx, idx2vtx, x), vtx2xyz
    )
    compare_with_contiguous(
        lambda x: Vtx2Vtx.SmoothGradient.apply(vtx2idx, idx2vtx, x, 3), vtx2xyz
    )
    compare_with_contiguous(lambda x: TriMesh3.Tri2Normal.apply(tri2vtx, x), vtx2xyz)


@pytest.mark.parametrize("device", DEVICES)
def test_image(device):
    tri2vtx, vtx2xyz = [t.to(device) for t in TriMesh3.torus(1.3, 0.4, 32, 16)]
    img_shape = (48, 40)
    world2ndc = Mat44.from_scale(0.5, 0.5, 0.5).to(device)
    world2pix = Mat44.from_transform_ndc2pix(img_shape).to(device) @ world2ndc
    ndc2world = world2ndc.inverse().contiguous()
    num_vtx = vtx2xyz.shape[0]
    edge2vtx = TriMesh3.make_edge2vtx(tri2vtx, num_vtx)
    edge2tri = TriMesh3.make_edge2tri(tri2vtx, num_vtx, edge2vtx)
    bvhnodes, bvhnode2aabb = TriMesh3.make_bvhnodes_bvhnode2aabb(tri2vtx, vtx2xyz)
    pix2tri = Pix2Tri.by_raycasting(
        tri2vtx, vtx2xyz, bvhnodes, bvhnode2aabb, ndc2world, img_shape
    )
    cedge2vtx = Edge2Vtx.contour_for_triangle_mesh(
        tri2vtx, vtx2xyz, world2ndc, edge2vtx, edge2tri
    )
    pix2occ = (pix2tri.to(torch.int64) != torch.iinfo(torch.uint32).max).float()

    def func_antialias(x):
        return DifferentiableAntialias.DifferentiableAntialiasFunction.apply(
            cedge2vtx, x, world2pix, pix2tri, pix2occ
        )

    def func_antialias_image(v):
        return DifferentiableAntialias.DifferentiableAntialiasFunction.apply(
            cedge2vtx, vtx2xyz, world2pix, pix2tri, v
        )

    compare_with_contiguous(func_antialias, vtx2xyz)
    compare_with_contiguous(func_antialias_image, pix2occ)
    # the input is returned as it is, thus make it a result of a computation
    pix2val = torch.stack([pix2occ, pix2occ * 0.5], dim=-1)
    compare_with_contiguous(
        lambda x: EdgeGrad.Autograd.apply(tri2vtx, x, world2pix, pix2tri, pix2val * 1),
        vtx2xyz,
    )
