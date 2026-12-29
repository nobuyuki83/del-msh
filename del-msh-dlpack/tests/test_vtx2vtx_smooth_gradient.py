import torch
import del_msh_dlpack.TriMesh3.torch as TriMesh3
import del_msh_dlpack.Vtx2Vtx.torch as Vtx2Vtx


def test_smooth_gradient_keeps_incoming_gradient():
    tri2vtx, vtx2xyz = TriMesh3.torus(1.3, 0.4, 16, 8)
    generator = torch.Generator().manual_seed(0)
    weight = torch.rand(vtx2xyz.shape, generator=generator)
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        vtx2idx, idx2vtx = Vtx2Vtx.from_uniform_mesh(
            tri2vtx.to(device), vtx2xyz.shape[0], False
        )
        x = vtx2xyz.to(device).clone().requires_grad_(True)
        y = Vtx2Vtx.SmoothGradient.apply(vtx2idx, idx2vtx, x, 5)
        dldw_y = weight.to(device).clone()
        y.backward(dldw_y)
        assert torch.equal(dldw_y, weight.to(device))
        # the gradient is smoothed
        assert x.grad.std() < 0.5 * dldw_y.std()
