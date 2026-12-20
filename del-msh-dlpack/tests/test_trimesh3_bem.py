import pytest
import torch
import del_msh_dlpack.TriMesh3.torch
import del_msh_dlpack.TriMesh3_Bem.torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_eval_kelvinlet_bruteforce_cuda():
    tri2vtx, vtx2xyz = del_msh_dlpack.TriMesh3.torch.sphere(1.0, 32, 32)
    torch.manual_seed(0)
    vtx2rhs = torch.rand(size=(vtx2xyz.shape[0], 3), dtype=torch.float32) * 2.0 - 1.0
    # points both on and off the surface
    wtx2xyz = torch.cat([vtx2xyz[::7], vtx2xyz[::11] * 1.7])
    mu, nu = 1.3, 0.3
    wtx2lhs0 = del_msh_dlpack.TriMesh3_Bem.torch.eval_kelvinlet_bruteforce(
        tri2vtx, vtx2xyz, vtx2rhs, wtx2xyz, mu, nu
    )
    wtx2lhs1 = del_msh_dlpack.TriMesh3_Bem.torch.eval_kelvinlet_bruteforce(
        tri2vtx.cuda(), vtx2xyz.cuda(), vtx2rhs.cuda(), wtx2xyz.cuda(), mu, nu
    ).cpu()
    scale = wtx2lhs0.norm(dim=1).max().item()
    # the f32 analytic integral itself deviates ~5e-4 from f64 (far-field cancellation)
    assert (wtx2lhs0 - wtx2lhs1).norm(dim=1).max().item() / scale < 2.0e-3


def test_eval_kelvinlet_barnes_hut():
    tri2vtx, vtx2xyz = del_msh_dlpack.TriMesh3.torch.sphere(1.0, 32, 32)
    torch.manual_seed(0)
    vtx2rhs = torch.rand(size=(vtx2xyz.shape[0], 3), dtype=torch.float32) * 2.0 - 1.0
    # points both on and off the surface
    wtx2xyz = torch.cat([vtx2xyz[::7], vtx2xyz[::11] * 1.7])
    mu, nu = 1.3, 0.3
    wtx2lhs0 = del_msh_dlpack.TriMesh3_Bem.torch.eval_kelvinlet_bruteforce(
        tri2vtx, vtx2xyz, vtx2rhs, wtx2xyz, mu, nu
    )
    bvhnodes, _ = del_msh_dlpack.TriMesh3.torch.make_bvhnodes_bvhnode2aabb(
        tri2vtx, vtx2xyz
    )
    scale = wtx2lhs0.norm(dim=1).max().item()

    def max_err(theta):
        wtx2lhs1 = del_msh_dlpack.TriMesh3_Bem.torch.eval_kelvinlet_barnes_hut(
            tri2vtx, vtx2xyz, vtx2rhs, wtx2xyz, mu, nu, bvhnodes, theta
        )
        return (wtx2lhs0 - wtx2lhs1).norm(dim=1).max().item() / scale

    assert max_err(0.0) < 1.0e-5
    err_coarse = max_err(0.5)
    err_fine = max_err(0.2)
    assert err_fine < err_coarse
    assert err_fine < 1.0e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_eval_kelvinlet_barnes_hut_cuda():
    tri2vtx, vtx2xyz = del_msh_dlpack.TriMesh3.torch.sphere(1.0, 32, 32)
    torch.manual_seed(0)
    vtx2rhs = torch.rand(size=(vtx2xyz.shape[0], 3), dtype=torch.float32) * 2.0 - 1.0
    # points both on and off the surface
    wtx2xyz = torch.cat([vtx2xyz[::7], vtx2xyz[::11] * 1.7])
    mu, nu = 1.3, 0.3
    d_tri2vtx, d_vtx2xyz = tri2vtx.cuda(), vtx2xyz.cuda()
    d_vtx2rhs, d_wtx2xyz = vtx2rhs.cuda(), wtx2xyz.cuda()
    d_bvhnodes, _ = del_msh_dlpack.TriMesh3.torch.make_bvhnodes_bvhnode2aabb(
        d_tri2vtx, d_vtx2xyz
    )
    wtx2lhs_exact = del_msh_dlpack.TriMesh3_Bem.torch.eval_kelvinlet_bruteforce(
        d_tri2vtx, d_vtx2xyz, d_vtx2rhs, d_wtx2xyz, mu, nu
    ).cpu()
    scale = wtx2lhs_exact.norm(dim=1).max().item()
    for theta in [0.0, 0.2, 0.5]:
        # the same BVH on CPU and GPU
        wtx2lhs_cpu = del_msh_dlpack.TriMesh3_Bem.torch.eval_kelvinlet_barnes_hut(
            tri2vtx, vtx2xyz, vtx2rhs, wtx2xyz, mu, nu, d_bvhnodes.cpu(), theta
        )
        wtx2lhs_gpu = del_msh_dlpack.TriMesh3_Bem.torch.eval_kelvinlet_barnes_hut(
            d_tri2vtx, d_vtx2xyz, d_vtx2rhs, d_wtx2xyz, mu, nu, d_bvhnodes, theta
        ).cpu()
        err_cpu = (wtx2lhs_cpu - wtx2lhs_gpu).norm(dim=1).max().item() / scale
        err_exact = (wtx2lhs_exact - wtx2lhs_gpu).norm(dim=1).max().item() / scale
        assert err_cpu < 2.0e-3
        if theta == 0.0:
            assert err_exact < 1.0e-5
        else:
            assert err_exact < 2.0e-2
