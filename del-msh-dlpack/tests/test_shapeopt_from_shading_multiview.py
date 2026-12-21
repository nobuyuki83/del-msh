import pathlib

from PIL import Image
import torch
import numpy as np

import del_msh_dlpack.EdgeGrad.torch as EdgeGrad
import del_msh_dlpack.TriMesh3.torch as TriMesh3
import del_msh_dlpack.Pix2Tri.torch as Pix2Tri
import del_msh_dlpack.Mat44.torch as Mat44
import del_msh_dlpack.Vtx2Vtx.torch as Vtx2Vtx
from render_util import generate_lighting


def render_directional(
    tri2vtx,
    vtx2vtx,
    vtx2xyz,
    view2world2ndc,
    light2dir,
    light2color,
    img_shape,
    background,
    *,
    num_mesh_smoothing=1,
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

    # Per-vertex directional shading (differentiable w.r.t. pos through the normals).
    nrm = TriMesh3.make_vtx2normal(tri2vtx.int(), vtx2xyz)
    shading = torch.zeros_like(nrm[..., :3])
    for i in range(len(light2dir)):
        dir = torch.nn.functional.normalize(light2dir[i], dim=0)
        ndotl = torch.clamp((nrm @ dir).unsqueeze(-1), min=0.0)
        shading += ndotl * light2color[i]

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

        # Perspective-correct interpolation of the per-vertex shading (differentiable).
        color = Pix2Tri.interpolate(
            pix2tri, tri2vtx, vtx2xyz, shading, transform_ndc2world
        )

        alpha = (pix2tri != uint32_max).unsqueeze(-1).to(torch.float32)
        color = color * alpha + background * (1 - alpha)

        # Edge-gradient estimator (del-msh's analogue of dr.antialias / DRTK's
        # edge_grad): leaves the forward image unchanged but backpropagates
        # silhouette gradients w.r.t. vertex positions. Handles all channels at
        # once, so no per-channel loop is needed.
        color = EdgeGrad.Autograd.apply(
            tri2vtx,
            vtx2xyz,
            transform_world2pix,
            pix2tri,
            color.contiguous(),
        )

        images.append(color)

    return torch.stack(images, dim=0)


def save_image(
    img_tensor: torch.Tensor,
    filename: str | pathlib.Path,
    gamma: float = 2.2,
    flip_vertical: bool = False,
) -> None:
    """Save a single image tensor with gamma correction.

    Args:
        img_tensor:
            Image tensor with shape (H, W, 3) and values in [0, 1].
        filename:
            Output image filename.
        gamma:
            Gamma value for correction.
        flip_vertical:
            Flip rows before saving. This is needed for backends whose
            framebuffer origin is bottom-left, such as nvdiffrast.
    """
    if img_tensor.ndim != 3 or img_tensor.shape[-1] != 3:
        raise ValueError(
            f"Expected an image tensor with shape (H, W, 3), "
            f"but got {tuple(img_tensor.shape)}"
        )

    if gamma <= 0.0:
        raise ValueError(f"gamma must be positive, but got {gamma}")

    img = img_tensor.detach().cpu().numpy()

    img = np.clip(img, 0.0, 1.0)
    img = img ** (1.0 / gamma)
    img = np.round(img * 255.0).astype(np.uint8)

    if flip_vertical:
        img = np.flip(img, axis=0)

    # np.flip() may produce an array with negative strides.
    img = np.ascontiguousarray(img)

    Image.fromarray(img, mode="RGB").save(filename)


def test_shading_opt_multiview():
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

    import del_msh_dlpack.PerspectiveCamera.torch as PerspectiveCamera

    view2origin = PerspectiveCamera.fibonacci_camera_origin(target, 4, distance)

    view2world2ndc = (
        PerspectiveCamera.PerspectiveCamera(
            near=torch.tensor([1e-2]).float(),
            far=torch.tensor([distance * 10.0]).float(),
        )
        .look_at(
            origin=view2origin,
            target=target,
            up=torch.tensor([[0, 0, 1]]).float(),
        )
        .cuda()
    )
    #
    light2dir, light2color = generate_lighting(low=0.1, mid=0.5, high=0.9)
    # Remove lighting from negative Z direction
    light2dir = light2dir[:-1].cuda()
    light2color = light2color[:-1].cuda()
    #
    background = torch.zeros(3, device=vtx2xyz0.device)
    img_shape = (128, 128)
    #
    view2pix2rgb0 = render_directional(
        tri2vtx0,
        vtx2vtx0,
        vtx2xyz0,
        view2world2ndc,
        light2dir,
        light2color,
        img_shape,
        background,
    )

    for i in range(view2pix2rgb0.shape[0]):
        filename = path_dir / f"shading_opt_multi_view_trg_{i:05d}.png"
        save_image(view2pix2rgb0[i], filename)

    tri2vtx, vtx2xyz = TriMesh3.sphere(0.8, 64, 32)
    tri2vtx = tri2vtx.cuda()
    vtx2xyz = vtx2xyz.cuda().requires_grad_(True)
    vtx2vtx = Vtx2Vtx.from_uniform_mesh(tri2vtx, vtx2xyz.shape[0], False)

    from del_msh_dlpack.util_adam_uniform import UniformAdam

    opt = UniformAdam([vtx2xyz], lr=0.01)

    lr = 10.0

    for i_iter in range(301):
        torch.cuda.synchronize()
        vtx2xyz.grad = None
        opt.zero_grad()
        view2pix2rgb = render_directional(
            tri2vtx,
            vtx2vtx,
            vtx2xyz,
            view2world2ndc,
            light2dir,
            light2color,
            img_shape,
            background,
            num_mesh_smoothing=1,
        )
        # loss = image_pyramid_loss(reference, color, num_scales=4)
        loss = torch.nn.functional.mse_loss(view2pix2rgb, view2pix2rgb0)
        print(i_iter, loss.item())
        loss.backward()

        with torch.no_grad():
            dldw_vtx2xyz = vtx2xyz.grad.detach().clone()
            dldw_vtx2xyz0 = dldw_vtx2xyz.detach().clone()
            Vtx2Vtx.laplacian_smoothing(
                vtx2vtx[0], vtx2vtx[1], 0.0, dldw_vtx2xyz0, dldw_vtx2xyz, 3
            )
            vtx2xyz.grad = dldw_vtx2xyz

        torch.cuda.synchronize()
        opt.step()

        """
        dldw_vtx2xyz = vtx2xyz.grad
        with torch.no_grad():
            vtx2xyz -= lr * dldw_vtx2xyz
        """

        opt.zero_grad()

        # optimization_times.append(time.perf_counter() - iteration_start)
        # remeshing_times.append(remeshing_time)
        # losses.append(loss.item())
        # mae.append((reference - color.detach()).abs().mean().item())

        if i_iter % 50 == 0:
            for i in range(view2pix2rgb.shape[0]):
                filename = path_dir / f"shading_opt_multi_view_out_{i_iter}_{i:05d}.png"
                save_image(view2pix2rgb[i], filename)

    TriMesh3.save_wavefront_obj(
        tri2vtx.cpu(), vtx2xyz.cpu(), str(path_dir / "shading_opt_multi_view_fin.obj")
    )
