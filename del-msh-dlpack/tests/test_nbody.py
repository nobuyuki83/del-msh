import pytest
import torch
import del_msh_dlpack.NBody.torch


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "model",
    [del_msh_dlpack.NBody.Elastic(0.2), del_msh_dlpack.NBody.ScreenedPoisson(10000.0)],
)
def test_adaptive_far_field(device, model):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from del_msh_dlpack.NBody.torch import TreeAccelerator, filter

    # Opposite corners have equal weights. The unweighted forces sum to zero.
    axis = torch.tensor([-1.0, 1.0], device=device)
    xyz = torch.cartesian_prod(axis, axis, axis).contiguous()
    sign = xyz[:, 0] * xyz[:, 1]
    radius = 0.625 + 0.375 * sign
    rhs = sign[:, None] * torch.tensor([1.0, 2.0, 3.0], device=device)
    queries = torch.tensor([[100.0, 0.0, 0.0], [200.0, 0.0, 0.0]], device=device)
    tree = TreeAccelerator()
    tree.initialize(xyz)

    direct = filter(xyz, rhs, model, queries, None, radius)
    far = filter(xyz, rhs, model, queries, (tree, 0.6), radius)
    torch.testing.assert_close(far, direct, rtol=1e-3, atol=0.0)
    if isinstance(model, del_msh_dlpack.NBody.Elastic):
        torch.testing.assert_close(far[0], 2 * far[1], rtol=1e-5, atol=0.0)

    # With tree approximation disabled, leaves must still apply each radius once.
    leaves = filter(xyz, rhs, model, xyz, (tree, 0.0), radius)
    torch.testing.assert_close(leaves, filter(xyz, rhs, model, xyz, None, radius))


def test_spoisson_3d():
    num_dim = 3
    torch.manual_seed(0)
    num_vtx = 1_000
    vtx2xyz = torch.rand((num_vtx, num_dim)) * 3.0 - 1.0
    vtx2rhs = torch.rand(size=(vtx2xyz.shape[0], 3), dtype=torch.float32) * 2.0 - 1.0
    num_wtx = 1_000
    wtx2xyz = torch.rand((num_wtx, num_dim)) * 10.0 - 5.0
    model = del_msh_dlpack.NBody.ScreenedPoisson(0.1)
    theta = 0.2
    kernel_distribution_radius = 0.0001
    wtx2lhs0 = del_msh_dlpack.NBody.torch.filter(
        vtx2xyz, vtx2rhs, model, wtx2xyz, None, kernel_distribution_radius
    )
    #
    acc = del_msh_dlpack.NBody.torch.TreeAccelerator()
    acc.initialize(vtx2xyz)
    wtx2lhs1 = del_msh_dlpack.NBody.torch.filter(
        vtx2xyz, vtx2rhs, model, wtx2xyz, (acc, theta), kernel_distribution_radius
    )
    diff = (wtx2lhs0 - wtx2lhs1).abs().max().item()
    scale = wtx2lhs0.abs().max().item()
    assert diff / scale < 0.006
    #
    if torch.cuda.is_available():
        d_vtx2xyz = vtx2xyz.cuda()
        d_acc = del_msh_dlpack.NBody.torch.TreeAccelerator()
        d_acc.initialize(d_vtx2xyz)
        d_wtx2lhs1 = del_msh_dlpack.NBody.torch.filter(
            d_vtx2xyz,
            vtx2rhs.cuda(),
            model,
            wtx2xyz.cuda(),
            (d_acc, theta),
            kernel_distribution_radius,
        )
        diff = (d_wtx2lhs1.cpu() - wtx2lhs1).abs().max().item()
        print(diff)
        assert diff / scale < 1.0e-6


def test_elastic_3d():
    num_dim = 3
    torch.manual_seed(0)
    num_vtx = 1_000
    vtx2xyz = torch.rand((num_vtx, num_dim)) * 3.0 - 1.0
    vtx2rhs = torch.rand(size=(vtx2xyz.shape[0], 3), dtype=torch.float32) * 2.0 - 1.0
    num_wtx = 1_000
    wtx2xyz = torch.rand((num_wtx, num_dim)) * 10.0 - 5.0
    model = del_msh_dlpack.NBody.Elastic(0.1)
    theta = 0.2
    kernel_distribution_radius = 0.0001
    wtx2lhs0 = del_msh_dlpack.NBody.torch.filter(
        vtx2xyz, vtx2rhs, model, wtx2xyz, None, kernel_distribution_radius
    )
    #
    acc = del_msh_dlpack.NBody.torch.TreeAccelerator()
    acc.initialize(vtx2xyz)
    wtx2lhs1 = del_msh_dlpack.NBody.torch.filter(
        vtx2xyz, vtx2rhs, model, wtx2xyz, (acc, theta), kernel_distribution_radius
    )
    diff = (wtx2lhs0 - wtx2lhs1).abs().max().item()
    scale = wtx2lhs0.abs().max().item()
    print("elastic", diff, scale, diff / scale)
    assert diff / scale < 0.03
    if torch.cuda.is_available():
        d_vtx2xyz = vtx2xyz.cuda()
        d_acc = del_msh_dlpack.NBody.torch.TreeAccelerator()
        d_acc.initialize(d_vtx2xyz)
        d_wtx2lhs1 = del_msh_dlpack.NBody.torch.filter(
            d_vtx2xyz,
            vtx2rhs.cuda(),
            model,
            wtx2xyz.cuda(),
            (d_acc, theta),
            kernel_distribution_radius,
        )
        diff = (d_wtx2lhs1.cpu() - wtx2lhs1).abs().max().item()
        print(diff / scale)
        assert diff / scale < 1.4e-6
