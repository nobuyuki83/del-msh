import pathlib

import torch

import del_msh_dlpack.EdgeGrad.torch as EdgeGrad
import del_msh_dlpack.TriMesh3.torch as TriMesh3
import del_msh_dlpack.Pix2Tri.torch as Pix2Tri
import del_msh_dlpack.Mat44.torch as Mat44
import del_msh_dlpack.Vtx2Xyz.torch as Vtx2Xyz
import del_msh_dlpack.IoVtk.torch as IoVtk
import del_msh_dlpack.Vtx2Vtx.torch as Vtx2Vtx


def example2(resolution: int):
    tri2vtx, vtx2xyz = TriMesh3.sphere(0.8, 64, 32)
    transform1 = Mat44.from_translation(0.0, 0.0, 0.0)
    vtx2xyz = Vtx2Xyz.transform_homography(vtx2xyz, transform1)  # move up
    transform_world2ndc = Mat44.from_scale(0.5, 0.5, 0.5)
    img_shape = (resolution, resolution)
    radius = 0.4 * resolution  # adjustable
    cy, cx = img_shape[1] / 2.0, img_shape[0] / 2.0
    ys = torch.arange(img_shape[1], dtype=torch.float32) + 0.5
    xs = torch.arange(img_shape[0], dtype=torch.float32) + 0.5
    dist2 = (ys.unsqueeze(1) - cy) ** 2 + (xs.unsqueeze(0) - cx) ** 2
    pix2occ_target = (
        torch.where(dist2 <= radius**2, 1.0, 0.0).to(torch.float32).unsqueeze(-1)
    )
    return tri2vtx, vtx2xyz, transform_world2ndc, img_shape, pix2occ_target


def test_silhouette_optimization():
    path_dir = pathlib.Path(__file__).parent.parent.parent / "target" / "out_dlpack"
    path_dir.mkdir(parents=True, exist_ok=True)
    #
    nres = 256
    tri2vtx, vtx2xyz, transform_world2ndc, img_shape, pix2occ_trg = example2(nres)
    vtx2vtx = Vtx2Vtx.from_uniform_mesh(tri2vtx, vtx2xyz.shape[0], False)
    transform_ndc2world = transform_world2ndc.inverse().contiguous()
    transform_ndc2pix = Mat44.from_transform_ndc2pix(img_shape)
    transform_world2pix = transform_ndc2pix @ transform_world2ndc
    #
    vtx2xyz.requires_grad_(True)

    num_mesh_smooth = 0

    from del_msh_dlpack.util_adam_uniform import UniformAdam

    opt = UniformAdam([vtx2xyz], lr=0.01)

    for iter in range(0, 500):
        # vtx2xyz.grad = None
        opt.zero_grad()
        bvhnodes, bvhnode2aabb = TriMesh3.make_bvhnodes_bvhnode2aabb(tri2vtx, vtx2xyz)
        pix2tri = Pix2Tri.by_raycasting(
            tri2vtx, vtx2xyz, bvhnodes, bvhnode2aabb, transform_ndc2world, img_shape
        )
        pix2occ = (
            torch.where(pix2tri == torch.iinfo(torch.uint32).max, 0.0, 1.0)
            .to(torch.float32)
            .unsqueeze(-1)
        )
        pix2occ = EdgeGrad.Autograd.apply(
            tri2vtx,
            vtx2xyz,
            transform_world2pix,
            pix2tri,
            pix2occ,
        )
        loss = torch.nn.functional.mse_loss(pix2occ, pix2occ_trg, reduction="sum")
        print("iter = :", iter, "  loss=", loss.item())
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
                num_mesh_smooth,
            )
            vtx2xyz.grad[:, :] = dldw_vtx2xyz[:, :]

        if iter == 0:
            IoVtk.write_points_with_velocity(
                str(path_dir / "silhouette_opt_one_view_ini_cpu.vtk"),
                vtx2xyz.detach(),
                dldw_vtx2xyz,
            )
        opt.step()

    TriMesh3.save_wavefront_obj(
        tri2vtx, vtx2xyz, str(path_dir / f"silhouette_opt_one_view_mesh_cpu.obj")
    )

    if torch.cuda.is_available():
        tri2vtx, vtx2xyz, transform_world2ndc, img_shape, pix2occ_trg = example2(nres)
        transform_ndc2world = transform_world2ndc.inverse().contiguous()
        transform_ndc2pix = Mat44.from_transform_ndc2pix(img_shape)
        transform_world2pix = transform_ndc2pix @ transform_world2ndc

        d_tri2vtx = tri2vtx.cuda()
        d_vtx2xyz = vtx2xyz.detach().cuda().requires_grad_(True)
        d_transform_ndc2world = transform_ndc2world.cuda()
        d_transform_world2pix = transform_world2pix.cuda()
        d_pix2occ_trg = pix2occ_trg.cuda()

        opt = UniformAdam([d_vtx2xyz], lr=0.01)

        lr = 10.0
        for iter in range(0, 100):
            d_vtx2xyz.grad = None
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
            d_pix2occ = (
                torch.where(d_pix2tri == torch.iinfo(torch.uint32).max, 0.0, 1.0)
                .to(torch.float32)
                .unsqueeze(-1)
                .cuda()
            )
            d_vtx2vtx = (vtx2vtx[0].cuda(), vtx2vtx[1].cuda())
            d_pix2occ = EdgeGrad.Autograd.apply(
                d_tri2vtx,
                d_vtx2xyz,
                d_transform_world2pix,
                d_pix2tri,
                d_pix2occ,
            )
            d_loss = torch.nn.functional.mse_loss(d_pix2occ, d_pix2occ_trg)
            print("iter = :", iter, "  loss=", d_loss.item())
            if d_loss.item() < 1.0e-5:
                break
            d_loss.backward()
            d_dldw_vtx2xyz = d_vtx2xyz.grad
            """
            with torch.no_grad():
                d_vtx2xyz -= lr * d_dldw_vtx2xyz
            """
            opt.step()

        TriMesh3.save_wavefront_obj(
            d_tri2vtx.cpu(),
            d_vtx2xyz.cpu(),
            str(path_dir / "silhouette_opt_one_view_fin_gpu.obj"),
        )
