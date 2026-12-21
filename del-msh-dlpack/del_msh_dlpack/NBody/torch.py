import math

import torch
from .. import util_torch
import del_msh_dlpack.QuadOctTree.torch
import del_msh_dlpack.Mortons.torch
import del_msh_dlpack.Array1D.torch
import del_msh_dlpack.Mat44.torch as Mat44
import del_msh_dlpack.OffsetArray.torch
from .. import NBody


class TreeAccelerator:
    """Acceleration structure for N-body filtering using a quad/oct-tree with Morton codes.

    Organizes source points into a hierarchical tree to enable fast approximate
    N-body summation via the `filter_with_acceleration` function.
    """

    def __init__(self):
        self.tree2idx = del_msh_dlpack.QuadOctTree.torch.QuadOctTree()

    def initialize(self, vtx2xyz: torch.Tensor):
        """Build the tree from a set of source points.

        Args:
            vtx2xyz: (num_vtx, 3) float32 - source point positions
        """
        device = vtx2xyz.device
        num_dim = vtx2xyz.shape[1]
        assert vtx2xyz.dtype == torch.float
        self.transform_world2unit = Mat44.from_transfrom_world2unit(vtx2xyz, device)
        vtx2morton = del_msh_dlpack.Mortons.torch.make_vtx2morton_from_vtx2co(
            vtx2xyz, self.transform_world2unit
        )
        (self.jdx2vtx, jdx2morton) = del_msh_dlpack.Array1D.torch.argsort(vtx2morton)
        jdx2idx, idx2morton, self.idx2jdx_offset = (
            del_msh_dlpack.Array1D.torch.unique_for_sorted_array(jdx2morton)
        )
        self.tree2idx.construct_from_idx2morton(idx2morton, num_dim, False)
        self.onode2cgunit = self.construct_center_of_gravity(
            self.idx2jdx_offset, self.jdx2vtx, vtx2xyz, self.transform_world2unit
        )
        self.vtx2xyz = vtx2xyz

    def construct_center_of_gravity(
        self, idx2jdx_offset, jdx2vtx, vtx2xyz, transform_world2unit
    ):
        """Compute the center of gravity of each tree node in unit-cube coordinates."""
        num_vtx = jdx2vtx.shape[0]
        device = idx2jdx_offset.device
        assert vtx2xyz.shape[0] == num_vtx
        idx2aggxyz = del_msh_dlpack.OffsetArray.torch.aggregate(
            idx2jdx_offset, jdx2vtx, vtx2xyz
        )
        idx2nvtx = del_msh_dlpack.OffsetArray.torch.aggregate(
            idx2jdx_offset,
            jdx2vtx,
            torch.ones(size=(num_vtx, 1), dtype=torch.float, device=device),
        )
        onode2aggxyz = self.tree2idx.aggregate(idx2aggxyz)
        onode2nvtx = self.tree2idx.aggregate(idx2nvtx)
        assert onode2nvtx[0] == float(num_vtx)
        onode2cgxyz = onode2aggxyz / onode2nvtx
        ones = torch.ones(
            (onode2cgxyz.shape[0], 1), dtype=torch.float, device=onode2cgxyz.device
        )
        onode2cgxyzw = torch.cat([onode2cgxyz, ones], dim=1)  # (N,4)
        return (onode2cgxyzw @ transform_world2unit.T)[:, 0:3].clone()


def filter(
    vtx2xyz: torch.Tensor,
    vtx2rhs: torch.Tensor,
    model: NBody.Model,
    wtx2xyz: torch.Tensor,
    accelerator: tuple[TreeAccelerator, float] | None,
    kernel_distribution_radius: float | torch.Tensor,
):
    """Evaluate an N-body filter: for each query point, sum the kernel-weighted source values.

    `wtx2lhs[i] = sum_j K(wtx2xyz[i] - vtx2xyz[j]) vtx2rhs[j]`, where the kernel K is given
    by `model`. With `accelerator`, distant source points are grouped into tree nodes
    (Barnes-Hut style), which approximates the full O(num_vtx * num_wtx) sum; without it,
    the sum is evaluated exactly by brute force.

    The kernel is regularized with `kernel_distribution_radius` (eps): the distance r is
    replaced by sqrt(r^2 + eps^2), and the kernel is scaled to equal the identity at r = 0.

    Args:
        vtx2xyz: (num_vtx, 3) float32 - source point positions; only used for brute force
            (the accelerated path uses `accelerator[0].vtx2xyz`)
        vtx2rhs: (num_vtx, 3) float32 - source point values (right-hand side)
        model: NBody.Model - kernel model defining the interaction
        wtx2xyz: (num_wtx, 3) float32 - query point positions
        accelerator: (tree, theta) or None
            tree: TreeAccelerator - pre-built acceleration structure over the source points
            theta: float - opening angle threshold; smaller = more accurate but slower
            None evaluates the exact sum by brute force.
        kernel_distribution_radius: float or (num_vtx,) float32 tensor - regularization radius
            eps of the kernel, either shared by all source points or one per source point.
            With per-source-point radii, distant tree nodes use zero regularization.
            Their sums include each source's radius-dependent normalization.
    Returns:
        wtx2lhs: (num_wtx, 3) float32 - filter output per query point
    No gradient flows through this function.
    """
    vtx2xyz = vtx2xyz.detach()
    wtx2xyz = wtx2xyz.detach()
    num_vtx = vtx2rhs.shape[0]
    num_wtx = wtx2xyz.shape[0]
    device = vtx2rhs.device
    #
    util_torch.assert_shape_dtype_device(wtx2xyz, (num_wtx, 3), torch.float32, device)
    util_torch.assert_shape_dtype_device(vtx2rhs, (num_vtx, 3), torch.float32, device)
    wtx2lhs = torch.zeros((num_wtx, 3), dtype=torch.float32, device=device)
    if isinstance(kernel_distribution_radius, torch.Tensor):
        util_torch.assert_shape_dtype_device(
            kernel_distribution_radius, (num_vtx,), torch.float32, device
        )
        kernel_distribution_radius = kernel_distribution_radius.detach().contiguous()

    if accelerator is not None:
        tree = accelerator[0]
        num_idx = tree.idx2jdx_offset.shape[0] - 1
        num_onode = tree.tree2idx.onodes.shape[0]
        util_torch.assert_shape_dtype_device(
            tree.vtx2xyz.detach(), (num_vtx, 3), torch.float32, device
        )
        util_torch.assert_shape_dtype_device(
            tree.jdx2vtx, (num_vtx,), torch.uint32, device
        )
        util_torch.assert_shape_dtype_device(
            tree.tree2idx.idx2onode, (num_idx,), torch.uint32, device
        )
        util_torch.assert_shape_dtype_device(
            tree.tree2idx.onodes, (num_onode, 9), torch.uint32, device
        )
        util_torch.assert_shape_dtype_device(
            tree.tree2idx.onode2depth, (num_onode,), torch.uint32, device
        )
        util_torch.assert_shape_dtype_device(
            tree.tree2idx.onode2center, (num_onode, 3), torch.float32, device
        )
        #
        # Only the far-field sum needs preweighting. Leaves use the original RHS.
        node_rhs = vtx2rhs
        if isinstance(kernel_distribution_radius, torch.Tensor):
            weight = kernel_distribution_radius
            if isinstance(model, NBody.ScreenedPoisson):
                weight = weight * torch.exp(weight / math.sqrt(model.lambda_))
            node_rhs = vtx2rhs.detach() * weight[:, None]
        idx2aggrhs = del_msh_dlpack.OffsetArray.torch.aggregate(
            tree.idx2jdx_offset, tree.jdx2vtx, node_rhs
        )
        onode2aggrhs = tree.tree2idx.aggregate(idx2aggrhs)
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    if isinstance(kernel_distribution_radius, torch.Tensor):
        kernel_distribution_radius = util_torch.to_dlpack_safe(
            kernel_distribution_radius, stream_ptr
        )
    else:
        kernel_distribution_radius = float(kernel_distribution_radius)

    if accelerator is not None:
        tree = accelerator[0]
        NBody.filter_with_acceleration(
            util_torch.to_dlpack_safe(tree.vtx2xyz.detach(), stream_ptr),
            util_torch.to_dlpack_safe(vtx2rhs, stream_ptr),
            util_torch.to_dlpack_safe(wtx2xyz, stream_ptr),
            util_torch.to_dlpack_safe(wtx2lhs, stream_ptr),
            model,
            util_torch.to_dlpack_safe(
                tree.transform_world2unit.permute(1, 0).contiguous().view(-1),
                stream_ptr,
            ),
            util_torch.to_dlpack_safe(tree.idx2jdx_offset, stream_ptr),
            util_torch.to_dlpack_safe(tree.jdx2vtx, stream_ptr),
            util_torch.to_dlpack_safe(tree.tree2idx.onodes, stream_ptr),
            util_torch.to_dlpack_safe(tree.tree2idx.onode2center, stream_ptr),
            util_torch.to_dlpack_safe(tree.tree2idx.onode2depth, stream_ptr),
            util_torch.to_dlpack_safe(tree.onode2cgunit, stream_ptr),
            util_torch.to_dlpack_safe(onode2aggrhs, stream_ptr),
            accelerator[1],
            kernel_distribution_radius,
            stream_ptr,
        )
    else:
        NBody.filter_bruteforce(
            util_torch.to_dlpack_safe(vtx2xyz, stream_ptr),
            util_torch.to_dlpack_safe(vtx2rhs, stream_ptr),
            util_torch.to_dlpack_safe(wtx2xyz, stream_ptr),
            util_torch.to_dlpack_safe(wtx2lhs, stream_ptr),
            model,
            kernel_distribution_radius,
            stream_ptr,
        )
    return wtx2lhs
