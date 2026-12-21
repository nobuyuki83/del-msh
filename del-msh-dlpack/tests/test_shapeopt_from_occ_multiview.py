import pathlib

from PIL import Image
import torch

import del_msh_dlpack.EdgeGrad.torch as EdgeGrad
import del_msh_dlpack.TriMesh3.torch as TriMesh3
import del_msh_dlpack.Pix2Tri.torch as Pix2Tri
import del_msh_dlpack.Mat44.torch as Mat44
import del_msh_dlpack.Vtx2Vtx.torch as Vtx2Vtx
from del_msh_dlpack.PerspectiveCamera.torch import (
    PerspectiveCamera,
    fibonacci_camera_origin,
)


def render_directional_silhouette(
    tri2vtx,
    vtx2xyz,
    view2world2ndc,
    img_shape,
):
    """Render geometry with directional lighting using del-msh + EdgeGrad.

    Args:
        vtx2xyz: Vertex positions (N, 3).
        tri2vtx: Triangle indices (M, 3), int32.
        view2world2ndc: Camera matrices (B, 4, 4) (world-to-NDC per view).
        light2dir: Lighting directions (K, 3).
        light2color: Lighting colors (K, 3).
        resolution: Tuple (height, width) for rasterization.
        background: Background color tensor (3,).

    Returns:
        Rendered color image tensor with shape (B, H, W, 3).
    """
    device = vtx2xyz.device

    # del-msh expects uint32 connectivity; keep the int32 `tri` for torch indexing.
    tri2vtx = tri2vtx.to(torch.uint32).contiguous()

    # Acceleration structure (BVH) for ray-casting. Unlike the antialias back-end
    # we do NOT need the edge2vtx / edge2tri silhouette connectivity here --
    # EdgeGrad works directly on the rasterized pixel grid.
    bvhnodes, bvhnode2aabb = TriMesh3.make_bvhnodes_bvhnode2aabb(tri2vtx, vtx2xyz)

    transform_ndc2pix = Mat44.from_transform_ndc2pix(img_shape, device=device)

    uint32_max = torch.iinfo(torch.uint32).max

    images = []
    # greencloud uses OpenGL NDC (near=-1, far=+1), whereas del-msh's ray
    # generator starts at z=+1 and marches toward z=-1.  Flip NDC z before
    # unprojection so ray casting selects the camera-facing surface.
    ndc_z_flip = torch.eye(4, dtype=vtx2xyz.dtype, device=device)
    ndc_z_flip[2, 2] = -1
    for i in range(view2world2ndc.shape[0]):
        transform_world2ndc = view2world2ndc[i]
        transform_ndc2world = (transform_world2ndc.inverse() @ ndc_z_flip).contiguous()
        transform_world2pix = transform_ndc2pix @ transform_world2ndc

        # Rasterize: triangle index per pixel (non-differentiable visibility).
        pix2tri = Pix2Tri.by_raycasting(
            tri2vtx, vtx2xyz, bvhnodes, bvhnode2aabb, transform_ndc2world, img_shape
        )

        pix2occ = (
            torch.where(pix2tri == torch.iinfo(torch.uint32).max, 0.0, 1.0)
            .to(torch.float32)
            .unsqueeze(-1)
            .cuda()
        )

        # Edge-gradient estimator (del-msh's analogue of dr.antialias / DRTK's
        # edge_grad): leaves the forward image unchanged but backpropagates
        # silhouette gradients w.r.t. vertex positions. Handles all channels at
        # once, so no per-channel loop is needed.
        color = EdgeGrad.Autograd.apply(
            tri2vtx,
            vtx2xyz,
            transform_world2pix,
            pix2tri,
            pix2occ.contiguous(),
        )

        images.append(color)

    return torch.stack(images, dim=0)


def test_silhouette_opt_multiview():
    if not torch.cuda.is_available():
        return
    path_dir = pathlib.Path(__file__).parent.parent.parent / "target" / "out_dlpack"
    path_dir.mkdir(parents=True, exist_ok=True)

    tri2vtx0, vtx2xyz0 = TriMesh3.sphere(1.0, 64, 32)
    tri2vtx0 = tri2vtx0.cuda()
    vtx2xyz0 = vtx2xyz0.cuda()
    vtx2vtx0 = Vtx2Vtx.from_uniform_mesh(tri2vtx0, vtx2xyz0.shape[0], False)

    aabb = torch.stack([vtx2xyz0.amin(dim=0), vtx2xyz0.amax(dim=0)], dim=0)
    distance = (aabb[1] - aabb[0]).norm() * 1.4
    target = aabb.mean(dim=0, keepdim=True).float()

    view2origin = fibonacci_camera_origin(target, 1, distance)

    view2world2ndc = (
        PerspectiveCamera(
            near=torch.tensor([1e-2]).float(),
            far=torch.tensor([distance * 3.0]).float(),
        )
        .look_at(
            origin=view2origin,
            target=target,
            up=torch.tensor([[0, 0, 1]]).float(),
        )
        .cuda()
    )
    print(view2world2ndc.shape)
    #
    img_shape = (128, 128)
    #
    view2pix2occ0 = render_directional_silhouette(
        tri2vtx0,
        vtx2xyz0,
        view2world2ndc,
        img_shape,
    )

    for i in range(view2pix2occ0.shape[0]):
        filename = path_dir / f"silhouette_opt_multi_view_trg_{i:05d}.png"
        img = (
            (view2pix2occ0[i].cpu().squeeze().numpy() * 255)
            .clip(0, 255)
            .astype("uint8")
        )
        Image.fromarray(img).save(filename)

    tri2vtx, vtx2xyz = TriMesh3.sphere(0.1, 64, 32)
    tri2vtx = tri2vtx.cuda()
    vtx2xyz = vtx2xyz.cuda().requires_grad_(True)
    vtx2vtx = Vtx2Vtx.from_uniform_mesh(tri2vtx, vtx2xyz.shape[0], False)

    from del_msh_dlpack.util_adam_uniform import UniformAdam

    opt = UniformAdam([vtx2xyz], lr=0.01)

    for i_iter in range(301):
        torch.cuda.synchronize()
        view2pix2occ = render_directional_silhouette(
            tri2vtx,
            vtx2xyz,
            view2world2ndc,
            img_shape,
        )
        # loss = image_pyramid_loss(reference, color, num_scales=4)
        loss = torch.nn.functional.mse_loss(view2pix2occ, view2pix2occ0)
        print(i_iter, loss.item())
        loss.backward()

        with torch.no_grad():
            dldw_vtx2xyz = vtx2xyz.grad.detach().clone()
            dldw_vtx2xyz0 = dldw_vtx2xyz.clone()
            Vtx2Vtx.laplacian_smoothing(
                vtx2vtx[0], vtx2vtx[1], 0.0, dldw_vtx2xyz, dldw_vtx2xyz0, 10
            )
            vtx2xyz.grad[:, :] = dldw_vtx2xyz0[:, :]
        opt.step()
        opt.zero_grad()
        torch.cuda.synchronize()

        # optimization_times.append(time.perf_counter() - iteration_start)
        # remeshing_times.append(remeshing_time)
        # losses.append(loss.item())
        # mae.append((reference - color.detach()).abs().mean().item())

        if i_iter % 50 == 0:
            for i in range(view2pix2occ.shape[0]):
                filename = (
                    path_dir / f"silhouette_opt_multi_view_out_{i_iter}_{i:05d}.png"
                )
                img = (
                    (view2pix2occ[i].detach().cpu().squeeze().numpy() * 255)
                    .clip(0, 255)
                    .astype("uint8")
                )
                Image.fromarray(img).save(filename)

    TriMesh3.save_wavefront_obj(
        tri2vtx.cpu(),
        vtx2xyz.cpu(),
        str(path_dir / "silhouette_opt_multi_view_final.obj"),
    )
