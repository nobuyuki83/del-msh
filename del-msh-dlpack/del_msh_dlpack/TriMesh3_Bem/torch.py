import torch

from .. import util_torch


def eval_kelvinlet(
    tri2vtx: torch.Tensor,
    vtx2xyz: torch.Tensor,
    vtx2rhs: torch.Tensor,
    wtx2xyz: torch.Tensor,
    mu: float,
    nu: float,
    accelerator: tuple[torch.Tensor, float] | None = None,
) -> torch.Tensor:
    """Evaluate the Kelvinlet potential by direct integration or Barnes-Hut summation.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - source vertex positions
        vtx2rhs: (num_vtx, 3) float32 - source vertex right-hand side values
        wtx2xyz: (num_wtx, 3) float32 - evaluation point positions
        mu: shear modulus
        nu: Poisson's ratio
        accelerator: None for brute force, or (node2elem_btree, theta) for Barnes-Hut.
            The tree is a (2*num_tri-1, 3) uint32 BVH from
            TriMesh3.torch.make_bvhnodes_bvhnode2aabb. A node is approximated
            when radius < theta * distance. Use 0 <= theta < 1, with 0 for
            exact integration.
    Returns:
        wtx2lhs: (num_wtx, 3) float32 - Kelvinlet potential at evaluation points
    """
    wtx2xyz = wtx2xyz.detach()
    vtx2xyz = vtx2xyz.detach()
    num_tri = tri2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    num_wtx = wtx2xyz.shape[0]
    device = tri2vtx.device
    #
    util_torch.assert_shape_dtype_device(tri2vtx, (num_tri, 3), torch.uint32, device)
    util_torch.assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    util_torch.assert_shape_dtype_device(vtx2rhs, (num_vtx, 3), torch.float32, device)
    util_torch.assert_shape_dtype_device(wtx2xyz, (num_wtx, 3), torch.float32, device)
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    wtx2lhs = torch.zeros(size=(num_wtx, 3), dtype=torch.float32, device=device)
    from .. import TriMesh3_Bem

    args = (
        util_torch.to_dlpack_safe(tri2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(vtx2rhs, stream_ptr),
        util_torch.to_dlpack_safe(wtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(wtx2lhs, stream_ptr),
        mu,
        nu,
    )
    if accelerator is None:
        TriMesh3_Bem.eval_kelvinlet_bruteforce(*args, stream_ptr=stream_ptr)
    else:
        node2elem_btree, theta = accelerator
        util_torch.assert_shape_dtype_device(
            node2elem_btree, (2 * num_tri - 1, 3), torch.uint32, device
        )
        assert 0.0 <= theta < 1.0
        TriMesh3_Bem.eval_kelvinlet_barnes_hut(
            *args,
            util_torch.to_dlpack_safe(node2elem_btree, stream_ptr),
            theta,
            stream_ptr=stream_ptr,
        )
    return wtx2lhs
