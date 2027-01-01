"""Compare the functions on the GPU of Mac (the device "mps" of PyTorch) with the CPU"""

import pytest
import torch

import del_msh_dlpack
import del_msh_dlpack.TriMesh3.torch as TriMesh3
import del_msh_dlpack.Vtx2Vtx.torch as Vtx2Vtx

pytestmark = pytest.mark.skipif(
    not del_msh_dlpack.is_metal_supported()
    or not torch.backends.mps.is_available()
    or torch.__version__ < (2, 10),
    reason="Metal is not available",
)


def _mesh():
    tri2vtx, vtx2xyz = TriMesh3.torus(1.0, 0.3, 64, 32)
    num_vtx = vtx2xyz.shape[0]
    return num_vtx, Vtx2Vtx.from_uniform_mesh(tri2vtx, num_vtx, False)


def _to_mps(t, is_view):
    """If `is_view` is true, the tensor starts from the middle of the buffer"""
    if not is_view:
        return t.to("mps")
    base = torch.cat([torch.full_like(t[:1], 7), t, torch.full_like(t[:1], 7)])
    view = base.to("mps")[1:-1]
    assert view.storage_offset() != 0
    return view


def _assert_outside_is_kept(view):
    num = view[0].numel()
    flat = torch.empty(0, dtype=view.dtype, device="mps")
    flat.set_(view.untyped_storage(), 0, (view.numel() + 2 * num,))
    assert (flat[:num] == 7).all() and (flat[-num:] == 7).all()


@pytest.mark.parametrize("is_view", [False, True])
@pytest.mark.parametrize("num_iter", [0, 1, 100])
def test_laplacian_smoothing(is_view, num_iter):
    num_vtx, vtx2vtx = _mesh()
    val, ave = torch.rand(num_vtx, 3), torch.rand(num_vtx, 3)
    d_vtx2vtx = [_to_mps(t, is_view) for t in vtx2vtx]
    d_val, d_ave = _to_mps(val, is_view), _to_mps(ave, is_view)
    Vtx2Vtx.laplacian_smoothing(*vtx2vtx, 0.7, val, ave, num_iter)
    Vtx2Vtx.laplacian_smoothing(*d_vtx2vtx, 0.7, d_val, d_ave, num_iter)
    torch.testing.assert_close(d_val.cpu(), val, rtol=0, atol=1e-5)
    torch.testing.assert_close(d_ave.cpu(), ave, rtol=0, atol=1e-5)
    if is_view:
        _assert_outside_is_kept(d_val)
        _assert_outside_is_kept(d_ave)


@pytest.mark.parametrize("shape", [(), (2,), (3, 4)])
def test_graph_screened_poisson(shape):
    num_vtx, vtx2vtx = _mesh()
    rhs = torch.rand(num_vtx, *shape)
    lhs = torch.zeros_like(rhs)
    d_vtx2vtx = [t.to("mps") for t in vtx2vtx]
    d_rhs = rhs.to("mps")
    d_lhs = torch.zeros_like(d_rhs)
    Vtx2Vtx.graph_screened_poisson(*vtx2vtx, 1.0, lhs, rhs, 20, None)
    Vtx2Vtx.graph_screened_poisson(*d_vtx2vtx, 1.0, d_lhs, d_rhs, 20, None)
    torch.testing.assert_close(d_lhs.cpu(), lhs, rtol=0, atol=1e-5)


def test_synchronization_with_pytorch():
    """the input is computed in PyTorch just before, and the output is used in PyTorch just after"""
    num_vtx, vtx2vtx = _mesh()
    d_vtx2vtx = [t.to("mps") for t in vtx2vtx]
    x0 = torch.rand(num_vtx, 64)
    x, d_x = x0, x0.to("mps")
    for _ in range(20):
        x = Vtx2Vtx.multiply_graph_laplacian(*vtx2vtx, x.sin() * 0.1).cos()
        d_x = Vtx2Vtx.multiply_graph_laplacian(*d_vtx2vtx, d_x.sin() * 0.1).cos()
    torch.testing.assert_close(d_x.cpu(), x, rtol=0, atol=1e-4)


def test_autograd():
    num_vtx, vtx2vtx = _mesh()
    x0, weight = torch.rand(num_vtx, 3), torch.rand(num_vtx, 3)
    grads = []
    for device in ["cpu", "mps"]:
        v2v = [t.to(device) for t in vtx2vtx]
        x = x0.to(device).clone().requires_grad_(True)
        y = Vtx2Vtx.SmoothGradient.apply(*v2v, x, 5)
        y = Vtx2Vtx.GraphLaplacian.apply(*v2v, y)
        (y * weight.to(device)).sum().backward()
        grads.append(x.grad.cpu())
    torch.testing.assert_close(grads[1], grads[0], rtol=0, atol=1e-5)


def test_no_edge():
    vtx2idx = torch.zeros(4, dtype=torch.uint32, device="mps")
    idx2vtx = torch.zeros(0, dtype=torch.uint32, device="mps")
    lhs = Vtx2Vtx.multiply_graph_laplacian(
        vtx2idx, idx2vtx, torch.ones(3, 2, device="mps")
    )
    assert (lhs == 0).all()


def test_function_without_metal_version():
    tri2vtx = torch.tensor([[0, 1, 2]], dtype=torch.uint32).to("mps")
    with pytest.raises(NotImplementedError, match="METAL"):
        Vtx2Vtx.from_uniform_mesh(tri2vtx, 3, False)
