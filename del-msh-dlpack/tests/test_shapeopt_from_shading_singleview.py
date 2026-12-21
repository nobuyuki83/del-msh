import pathlib

from PIL import Image
import torch

import del_msh_dlpack.EdgeGrad.torch as EdgeGrad
import del_msh_dlpack.TriMesh3.torch as TriMesh3
import del_msh_dlpack.Pix2Tri.torch as Pix2Tri
import del_msh_dlpack.Mat44.torch as Mat44
import del_msh_dlpack.Vtx2Xyz.torch as Vtx2Xyz
import del_msh_dlpack.Vtx2Vtx.torch as Vtx2Vtx
from render_util import generate_lighting, render_lambertian_shading_gouraud


def example1(L_dir, L_color):
    tri2vtx0, vtx2xyz0 = TriMesh3.sphere(1.0, 64, 32)
    transform1 = Mat44.from_translation(0.0, 0, 0.0)
    vtx2xyz0 = Vtx2Xyz.transform_homography(vtx2xyz0, transform1)  # move up
    img_shape = (128, 128)

    tri2vtx, vtx2xyz = TriMesh3.sphere(1.6, 64, 32)
    transform1 = Mat44.from_translation(0.0, 0, 0.0)
    vtx2xyz = Vtx2Xyz.transform_homography(vtx2xyz, transform1)  # move up
    transform_world2ndc = Mat44.from_scale(0.5, 0.5, 0.5)
    transform_ndc2world = transform_world2ndc.inverse()
    vtx2nrm = TriMesh3.make_vtx2normal(tri2vtx.int(), vtx2xyz)
    bvhnodes, bvhnode2aabb = TriMesh3.make_bvhnodes_bvhnode2aabb(tri2vtx, vtx2xyz)
    pix2tri = Pix2Tri.by_raycasting(
        tri2vtx, vtx2xyz, bvhnodes, bvhnode2aabb, transform_ndc2world, img_shape
    )

    pix2rgb_target = render_lambertian_shading_gouraud(
        tri2vtx, vtx2xyz, vtx2nrm, transform_ndc2world, L_dir, L_color, pix2tri
    )
    return tri2vtx0, vtx2xyz0, transform_world2ndc, img_shape, pix2rgb_target


def test_shading_opt_one_view():
    path_dir = pathlib.Path(__file__).parent.parent.parent / "target" / "out_dlpack"
    path_dir.mkdir(parents=True, exist_ok=True)
    #
    light2dir, light2color = generate_lighting(low=0.1, mid=0.5, high=0.9)
    # Remove lighting from negative Z direction
    light2dir = light2dir[:-1]
    light2color = light2color[:-1]
    #
    tri2vtx, vtx2xyz, transform_world2ndc, img_shape, pix2rgb_trg = example1(
        light2dir, light2color
    )
    vtx2vtx = Vtx2Vtx.from_uniform_mesh(tri2vtx, vtx2xyz.shape[0], False)

    img = (pix2rgb_trg.detach().numpy() * 255).clip(0, 255).astype("uint8")
    Image.fromarray(img).save(path_dir / "shading_opt_one_view_trg_cpu.png")

    transform_ndc2world = transform_world2ndc.inverse().contiguous()
    transform_ndc2pix = Mat44.from_transform_ndc2pix(img_shape)
    transform_world2pix = transform_ndc2pix @ transform_world2ndc
    #
    vtx2xyz.requires_grad_(True)

    from del_msh_dlpack.util_adam_uniform import UniformAdam

    opt = UniformAdam([vtx2xyz], lr=0.01)

    lr = 30.0
    for _iter in range(0, 31):
        opt.zero_grad()
        bvhnodes, bvhnode2aabb = TriMesh3.make_bvhnodes_bvhnode2aabb(tri2vtx, vtx2xyz)
        pix2tri = Pix2Tri.by_raycasting(
            tri2vtx, vtx2xyz, bvhnodes, bvhnode2aabb, transform_ndc2world, img_shape
        )
        vtx2nrm = TriMesh3.make_vtx2normal(tri2vtx.int(), vtx2xyz)

        pix2rgb = render_lambertian_shading_gouraud(
            tri2vtx,
            vtx2xyz,
            vtx2nrm,
            transform_ndc2world,
            light2dir,
            light2color,
            pix2tri,
        )
        pix2rgb = EdgeGrad.Autograd.apply(
            tri2vtx,
            vtx2xyz,
            transform_world2pix,
            pix2tri,
            pix2rgb,
        )
        loss = torch.nn.functional.mse_loss(pix2rgb, pix2rgb_trg)
        print("iter = :", _iter, "  loss=", loss.item())
        if loss.item() < 1.0e-5:
            break
        loss.backward()
        with torch.no_grad():
            dldw_vtx2xyz = vtx2xyz.grad.detach().clone()
            dldw_vtx2xyz0 = dldw_vtx2xyz.detach().clone()
            Vtx2Vtx.laplacian_smoothing(
                vtx2vtx[0],
                vtx2vtx[1],
                0.0,
                dldw_vtx2xyz0,
                dldw_vtx2xyz,
                10,
            )
            vtx2xyz.grad[:, :] = dldw_vtx2xyz[:, :]
        opt.step()

        if _iter % 10 == 0:
            img = (pix2rgb.detach().numpy() * 255).clip(0, 255).astype("uint8")
            Image.fromarray(img).save(
                path_dir / f"shading_opt_one_view_cpu_{_iter}.png"
            )

    TriMesh3.save_wavefront_obj(
        tri2vtx, vtx2xyz, str(path_dir / f"shading_opt_one_view_fin.obj")
    )

    if torch.cuda.is_available():
        d_light_dirs, d_light_colors = generate_lighting(low=0.1, mid=0.5, high=0.9)
        d_light_dirs = d_light_dirs[:-1].cuda()
        d_light_colors = d_light_colors[:-1].cuda()
        #
        tri2vtx, vtx2xyz, transform_world2ndc, img_shape, pix2rgb_trg = example1(
            light2dir, light2color
        )
        d_tri2vtx = tri2vtx.cuda()
        d_vtx2xyz = vtx2xyz.detach().cuda().requires_grad_(True)
        d_transform_world2ndc = transform_world2ndc.cuda()
        d_pix2rgb_trg = pix2rgb_trg.cuda()
        #
        d_transform_ndc2world = transform_world2ndc.inverse().contiguous().cuda()
        d_transform_ndc2pix = Mat44.from_transform_ndc2pix(img_shape).cuda()
        d_transform_world2pix = d_transform_ndc2pix @ d_transform_world2ndc

        opt = UniformAdam([d_vtx2xyz], lr=0.01)

        for _iter in range(0, 31):
            opt.zero_grad()
            d_bvhnodes, d_bvhnode2aabb = TriMesh3.make_bvhnodes_bvhnode2aabb(
                d_tri2vtx, d_vtx2xyz
            )
            d_pix2tri = Pix2Tri.by_raycasting(
                d_tri2vtx,
                d_vtx2xyz,
                d_bvhnodes,
                d_bvhnode2aabb,
                d_transform_ndc2world,
                img_shape,
            )
            d_vtx2nrm = TriMesh3.make_vtx2normal(d_tri2vtx.int(), d_vtx2xyz)

            d_pix2rgb = render_lambertian_shading_gouraud(
                d_tri2vtx,
                d_vtx2xyz,
                d_vtx2nrm,
                d_transform_ndc2world,
                d_light_dirs,
                d_light_colors,
                d_pix2tri,
            )
            d_pix2rgb = EdgeGrad.Autograd.apply(
                d_tri2vtx, d_vtx2xyz, d_transform_world2pix, d_pix2tri, d_pix2rgb
            )
            d_loss = torch.nn.functional.mse_loss(d_pix2rgb, d_pix2rgb_trg)
            print("iter = :", _iter, "  loss=", d_loss.item())
            if d_loss.item() < 1.0e-5:
                break
            d_loss.backward()
            opt.step()

            if _iter % 10 == 0:
                img = (
                    (d_pix2rgb.detach().cpu().numpy() * 255)
                    .clip(0, 255)
                    .astype("uint8")
                )
                Image.fromarray(img).save(
                    path_dir / f"shading_opt_one_view_gpu_{_iter}.png"
                )
