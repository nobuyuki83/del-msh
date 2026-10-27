import pathlib, time, csv

from PIL import Image
import torch

import del_msh_dlpack.EdgeGrad.torch as RasterizedEdgeGradient
import del_msh_dlpack.TriMesh3.torch as TriMesh3
import del_msh_dlpack.Pix2Tri.torch as Pix2Tri
import del_msh_dlpack.Mat44.torch as Mat44
import del_msh_dlpack.Vtx2Xyz.torch as Vtx2Xyz


def test_gradient_visualization_silhouette():
    path_dir = pathlib.Path(__file__).parent.parent.parent / "target" / "out_dlpack"
    path_dir.mkdir(parents=True, exist_ok=True)
    #
    from test_differentiable_antialias import apply_colormap_bwr
    from test_pix2depth import example1

    tri2vtx, vtx2xyz, transform_world2ndc, img_shape = example1()
    transform_ndc2world = transform_world2ndc.inverse()
    transform_ndc2pix = Mat44.from_transform_ndc2pix(img_shape)
    transform_world2pix = transform_ndc2pix @ transform_world2ndc
    #
    bvhnodes, bvhnode2aabb = TriMesh3.make_bvhnodes_bvhnode2aabb(tri2vtx, vtx2xyz)
    pix2tri = Pix2Tri.by_raycasting(
        tri2vtx, vtx2xyz, bvhnodes, bvhnode2aabb, transform_ndc2world, img_shape
    )
    pix2occ = (
        torch.where(pix2tri == torch.iinfo(torch.uint32).max, 0.0, 1.0)
        .to(torch.float32)
        .unsqueeze(-1)
    )
    # gradient visualization: d(pixel) / d(vtx) projected onto x-direction
    dxyz = torch.zeros_like(vtx2xyz)
    dxyz[:, 0] = 1.0  # x-direction perturbation
    #
    img_h, img_w = img_shape[1], img_shape[0]
    num_pix = img_h * img_w
    pix2rgb_diff = torch.zeros((img_h, img_w, 3), dtype=torch.uint8)
    vmin, vmax = -float(img_w), float(img_w)
    for i_pix in range(num_pix):
        dldw_pix2occ = torch.zeros((img_h, img_w, 1), dtype=torch.float32)
        dldw_pix2occ.view(-1)[i_pix] = 1.0
        dldw_vtx2xyz = RasterizedEdgeGradient.bwd(
            tri2vtx, vtx2xyz, transform_world2pix, pix2tri, pix2occ, dldw_pix2occ
        )
        dpix = (dxyz * dldw_vtx2xyz).sum().item()
        c = apply_colormap_bwr(dpix, vmin, vmax)
        pix2rgb_diff.view(-1, 3)[i_pix] = torch.tensor(c, dtype=torch.uint8)
    #
    Image.fromarray(pix2rgb_diff.numpy()).save(
        path_dir / "diff_rasterized_edge_gradient.png"
    )


def test_match_cpu_gpu_microedge_bwd():
    path_dir = pathlib.Path(__file__).parent.parent.parent / "target" / "out_dlpack"
    path_dir.mkdir(parents=True, exist_ok=True)
    #
    tri2vtx, vtx2xyz = TriMesh3.torus(1.3, 0.4, 64, 32)
    transform0 = Mat44.from_x_rotation(1.15)
    transform1 = Mat44.from_translation(0.0, 0.3, -4)
    # transform1 = Mat44.from_translation(0., 0.3, 0)
    transform = transform1 @ transform0
    vtx2xyz = Vtx2Xyz.transform_homography(vtx2xyz, transform)
    transform_world2ndc = Mat44.camera_perspective_blender(1.0, 30.0, 2.0, 6.0, True)
    # transform_world2ndc = Mat44.from_scale(0.5, 0.5, 0.5)
    img_shape = (128, 128)
    #
    transform_ndc2world = transform_world2ndc.inverse()
    transform_ndc2pix = Mat44.from_transform_ndc2pix(img_shape)
    transform_world2pix = transform_ndc2pix @ transform_world2ndc
    #
    bvhnodes, bvhnode2aabb = TriMesh3.make_bvhnodes_bvhnode2aabb(tri2vtx, vtx2xyz)
    pix2tri = Pix2Tri.by_raycasting(
        tri2vtx, vtx2xyz, bvhnodes, bvhnode2aabb, transform_ndc2world, img_shape
    )
    pix2occ = (
        torch.where(pix2tri == torch.iinfo(torch.uint32).max, 0.0, 1.0)
        .to(torch.float32)
        .unsqueeze(-1)
    )
    img = (pix2occ.squeeze().numpy() * 255).clip(0, 255).astype("uint8")
    Image.fromarray(img).save(path_dir / "microedge_bwd.png")
    #
    torch.random.manual_seed(0)
    dldw_pix2occ = torch.rand_like(pix2occ)
    dldw_vtx2xyz = RasterizedEdgeGradient.bwd(
        tri2vtx, vtx2xyz, transform_world2pix, pix2tri, pix2occ, dldw_pix2occ
    )

    if torch.cuda.is_available():
        d_dldw_vtx2xyz = RasterizedEdgeGradient.bwd(
            tri2vtx.cuda(),
            vtx2xyz.cuda(),
            transform_world2pix.cuda(),
            pix2tri.cuda(),
            pix2occ.cuda(),
            dldw_pix2occ.cuda(),
        )
        assert (d_dldw_vtx2xyz.cpu() - dldw_vtx2xyz).abs().max() < 2.0e-5


def render(image_shape, views, tri2vtx, vtx2xyz):
    device = tri2vtx.device
    import del_msh_dlpack.Pix2Depth.torch as Pix2Depth
    import del_msh_dlpack.EdgeGrad.torch as EdgeGrad

    # 各ビューの深度画像をまとめるため、アトラス全体のバッファを用意する。
    pix2depth = torch.zeros((image_shape[1], image_shape[0]), device=device)
    pix2occ = torch.zeros((image_shape[1], image_shape[0]), device=device)

    for i_view, view in enumerate(views):
        transform_world2ndc, viewport = view
        transform_world2ndc = transform_world2ndc.to(device)

        # ラスタライズ側はこのビューの逆変換行列を受け取る。
        transform_ndc2world = torch.inverse(transform_world2ndc).contiguous()
        # bvhnodes, bvhnode2aabb = TriMesh3.make_bvhnodes_bvhnode2aabb(tri2vtx, vtx2xyz)

        transform_ndc2pix = Mat44.from_transform_ndc2pix(
            (viewport[2], viewport[3]), device=device
        )
        transform_world2pix = transform_ndc2pix @ transform_world2ndc

        # まず各ピクセルで見えている三角形を求め、その後に深度を計算する。
        """
        pix2tri = Pix2Tri.by_raycasting(
            tri2vtx,
            vtx2xyz,
            bvhnodes,
            bvhnode2aabb,
            transform_ndc2world,
            (viewport[2], viewport[3]),
        )
        """
        pix2tri = Pix2Tri.by_rasterization(
            tri2vtx, vtx2xyz, transform_world2ndc, (viewport[2], viewport[3])
        )

        pix2depth_view = Pix2Depth.AutogradFunction.apply(
            vtx2xyz, pix2tri, tri2vtx, transform_ndc2world
        )

        pix2occ_view = (
            torch.where(pix2tri == torch.iinfo(torch.uint32).max, 0.0, 1.0)
            .to(torch.float32)
            .to(device)
        )
        pix2occ_view = EdgeGrad.Autograd.apply(
            tri2vtx, vtx2xyz, transform_world2pix, pix2tri, pix2occ_view.unsqueeze(-1)
        ).squeeze(-1)

        """
        pix2occ = torch.where(pix2tri == torch.iinfo(torch.uint32).max, 0.0, 1.0).to(torch.float32)
        img = (pix2occ.numpy() * 255).clip(0, 255).astype('uint8')
        path0 = path_dir_trg / f"test_edgegrad_silhouette_{i_view}.png"
        Image.fromarray(img).save(path0)
        """

        # ビューごとの深度タイルをアトラス内の対応領域へ書き込む。
        pix2depth[
            viewport[1] : viewport[1] + viewport[3],
            viewport[0] : viewport[0] + viewport[2],
        ] = pix2depth_view
        pix2occ[
            viewport[1] : viewport[1] + viewport[3],
            viewport[0] : viewport[0] + viewport[2],
        ] = pix2occ_view

    return pix2depth, pix2occ


def make_problem(scale: float, base_resolution: int, is_sphere: bool):
    path_dir_asset = pathlib.Path(__file__).parent.parent.parent / "asset"
    import del_msh_dlpack.IoOff.torch as IoOff

    if is_sphere:
        tri2vtx, vtx2xyz = TriMesh3.sphere(scale, 128, 128)
    else:
        tri2vtx, vtx2xyz = IoOff.load_tri_mesh(str(path_dir_asset / "propeller1.off"))
        vtx2xyz = vtx2xyz * scale

    # ビュー生成側ではメッシュの AABB だけを使う。
    aabb = torch.stack([vtx2xyz.min(axis=0).values, vtx2xyz.max(axis=0).values])

    # 6 方向の正投影ビューと、その配置先アトラスを計算する。
    from del_msh_dlpack import util_views

    image_shape, views = util_views.make_views(aabb, base_resolution, 0.9)

    pix2depth_trg, pix2occ_trg = render(image_shape, views, tri2vtx, vtx2xyz)

    return pix2depth_trg, pix2occ_trg, views


def sample_aabb(aabb_min, aabb_max, num_sample):
    """
    Uniformly sample random 3D points inside an axis-aligned bounding box.

    Args:
        aabb_min: (3,) tensor of the minimum corner of the bounding box.
        aabb_max: (3,) tensor of the maximum corner of the bounding box.
        num_sample: Number of points to sample.

    Returns:
        samples: (num_sample, 3) tensor of sampled points.
    """
    u = torch.rand((num_sample, 3), dtype=torch.float32, device=aabb_min.device)
    samples = aabb_min + (aabb_max - aabb_min) * u
    return samples


def test_scaling():
    import del_msh_dlpack.IoWavefrontObj.torch as IoWavefrontObj
    import del_msh_dlpack.Vtx2Vtx.torch as Vtx2Vtx
    import del_msh_dlpack.TriMesh3.torch as TriMesh3
    import del_msh_dlpack.SparseSquare.torch as SparseSquare

    path_dir_trg = pathlib.Path(__file__).parent.parent.parent / "target" / "out_dlpack"
    path_dir_trg.mkdir(parents=True, exist_ok=True)

    print("####")
    #
    for base_resolution in [100]:
        for subdiv in [1, 2, 3]:
            for i_scale, scale in enumerate([1.0, 10.0]):
                print(
                    "scale:",
                    scale,
                    "  suvdiv:",
                    subdiv,
                    "resolution: ",
                    base_resolution,
                )

                pix2depth_trg, pix2occ_trg, views = make_problem(
                    scale, base_resolution, True
                )
                Image.fromarray(
                    (pix2depth_trg.numpy() * 255).clip(0, 255).astype("uint8")
                ).save(path_dir_trg / f"test_edgegrad_depth_trg.png")
                mesh_div = 128 * subdiv
                tri2vtx, vtx2xyz = TriMesh3.sphere(scale * 0.9, mesh_div, mesh_div)
                """
                for _i in range(subdiv):
                    tri2vtx, vtx2xyz = TriMesh.subdivide(tri2vtx, vtx2xyz)
                """

                # ------------

                sparse = TriMesh3.make_cotangent_laplacian(tri2vtx, vtx2xyz)

                # Pre-compute reference Laplacian coordinates for regularization
                vtx2vtx = Vtx2Vtx.from_uniform_mesh(tri2vtx, vtx2xyz.shape[0], False)
                laplace_graph_ini = Vtx2Vtx.GraphLaplacian.apply(
                    *vtx2vtx, vtx2xyz
                ).detach()


                # Pre-compute reference unit normals for normal consistency regularization
                vtx2xyz_ini = vtx2xyz.detach().clone()
                tri2nrm_ini = TriMesh3.Tri2Normal.apply(tri2vtx, vtx2xyz_ini).detach()
                tri2area_ini = tri2nrm_ini.norm(dim=1)
                area_tot = tri2area_ini.sum()
                vtx2area_ini = TriMesh3.make_vtx2area(tri2vtx, vtx2xyz_ini).detach()

                # -----------------
                vtx2wavevec = (
                        vtx2xyz
                        @ torch.tensor(
                    [[12.3, 4.5, 7.8], [3.2, 15.6, 2.1], [6.7, 8.9, 11.2]],
                    device=vtx2xyz.device,
                    dtype=vtx2xyz.dtype,
                )
                        / scale
                        * 0.2
                )
                vtx2xyz = vtx2xyz_ini + scale * 1.5 * (
                        0.5 * torch.sin(vtx2wavevec * 0.2)
                    # + 0.1 * torch.sin(vtx2wavevec * 0.5)
                )
                vtx2xyz.requires_grad_(True)

                path0 = path_dir_trg / f"test_edgegrad__scaling__def_{i_scale}.obj"
                IoWavefrontObj.save_trimesh3(tri2vtx.cpu(), vtx2xyz, str(path0))

                num_vtx = vtx2xyz.shape[0]
                print("  num_vtx", num_vtx)
                factor = area_tot

                # --- Laplacian regularization: penalize deviation from initial Laplacian coords ---
                laplace_graph_diff = Vtx2Vtx.GraphLaplacian.apply(*vtx2vtx, vtx2xyz-vtx2xyz_ini)
                loss_graph = laplace_graph_diff.square().mean() / area_tot
                (grad_graph,) = torch.autograd.grad(loss_graph, vtx2xyz)
                print("  loss_graph_laplace: ",
                      loss_graph.item(),
                      (grad_graph * factor).norm(dim=1).mean().item()
                )

                cotan_diff = SparseSquare.MultVec.apply(sparse, vtx2xyz - vtx2xyz_ini)
                loss_cotan = (cotan_diff.square().sum(dim=1) / vtx2area_ini).sum()
                (grad_cotan,) = torch.autograd.grad(loss_cotan, vtx2xyz)
                print(
                    "  loss_cotan_laplace: ",
                    loss_cotan.item(),
                    (grad_cotan * factor).norm(dim=1).mean().item(),
                )

                # --- Normal regularization: penalize deviation from initial face normals ---
                tri2nrm_def = TriMesh3.Tri2Normal.apply(tri2vtx, vtx2xyz)
                loss_norm = (tri2nrm_ini - tri2nrm_def).norm(dim=1).sum() / area_tot
                (grad_norm,) = torch.autograd.grad(loss_norm, vtx2xyz)
                print(
                    "  loss_norm: ",
                    loss_norm.item(),
                    (grad_norm * factor).norm(dim=1).mean(),
                )

                pix2depth_src, pix2occ_src = render(
                    (pix2depth_trg.shape[1], pix2depth_trg.shape[0]),
                    views,
                    tri2vtx,
                    vtx2xyz,
                )
                loss_depth = (pix2depth_src - pix2depth_trg).abs().mean()
                (grad_depth,) = torch.autograd.grad(loss_depth, vtx2xyz)
                print(
                    "  loss_depth: ",
                    loss_depth.item(),
                    (grad_depth * factor).norm(dim=1).mean(),
                )

                loss_occ = (pix2occ_src - pix2occ_trg).abs().mean()
                (grad_occ,) = torch.autograd.grad(loss_occ, vtx2xyz)
                print(
                    "  loss_depth: ",
                    loss_occ.item(),
                    (grad_occ * factor).norm(dim=1).mean(),
                )


def fit(
    device: torch.device,
    tri2vtx,
    vtx2xyz,
    wtx2xyz,
    pix2depth_trg,
    pix2occ_trg,
    views,
    elem2wtx,
    num_itr: int,
):
    from del_msh_dlpack.NBody import Elastic

    #lr = 0.1
    num_substep = 1  # Number of sub-steps for the Green's function filter per iteration
    num_interval_save_file = 10  # Save intermediate results every this many iterations
    model_filter_body = Elastic(0.2)  # Green's function filter for surface vertices
    model_filter_air = Elastic(0.2)  # Green's function filter for exterior CFD points
    filter_theta = 0.6  # Barnes-Hut opening angle for tree-accelerated N-body filter
    filter_is_acc = True  # If True, use tree-accelerated filter; otherwise brute force
    filter_type = 1  # 0: fixed rad, 1: adaptive rad, 2:
    loss_weight_laplacereg = 166.0  # Weight for Laplacian smoothness regularization
    loss_weight_normalreg = 1.0e-12  # Weight for normal consistency regularization
    #
    tri2vtx = tri2vtx.to(device)
    vtx2xyz = vtx2xyz.to(device)
    wtx2xyz = wtx2xyz.to(device)
    pix2depth_trg = pix2depth_trg.to(device)
    pix2occ_trg = pix2occ_trg.to(device)
    if elem2wtx is not None:
        elem2wtx = (elem2wtx[0].to(device), elem2wtx[1].to(device))
    #
    import del_msh_dlpack.NBody.torch as NBody
    import del_msh_dlpack.IoWavefrontObj.torch as IoWavefrontObj
    import del_msh_dlpack.SparseSquare.torch as SparseSquare
    import del_msh_dlpack.Vtx2Vtx.torch as Vtx2Vtx



    """
    if elem2wtx is not None:
        elem2vol0 = PolyhedronMesh.make_elem2volume(elem2wtx[0], elem2wtx[1], wtx2xyz)
    """

    #
    path_dir_trg = pathlib.Path(__file__).parent.parent.parent / "target" / "out_dlpack"
    path_dir_trg.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    vtx2xyz_ini = vtx2xyz.detach().clone()
    sparse = TriMesh3.make_cotangent_laplacian(tri2vtx.cpu(), vtx2xyz_ini.cpu())
    tri2nrm_ini = TriMesh3.Tri2Normal.apply(tri2vtx, vtx2xyz_ini).detach()
    tri2area_ini = tri2nrm_ini.norm(dim=1)
    area_tot = tri2area_ini.sum()
    vtx2area_ini = TriMesh3.make_vtx2area(tri2vtx, vtx2xyz).detach()
    print(area_tot)

    lr = area_tot * 0.05
    print(lr)
    print(loss_weight_laplacereg * area_tot)

    # Pre-compute reference Laplacian coordinates for regularization
    if loss_weight_laplacereg != 0.0:
        vtx2vtx = Vtx2Vtx.from_uniform_mesh(tri2vtx, vtx2xyz.shape[0], False)
        laplace_ini = Vtx2Vtx.GraphLaplacian.apply(*vtx2vtx, vtx2xyz_ini).detach()

    # Pre-compute reference unit normals for normal consistency regularization
    if loss_weight_normalreg != 0.0:
        tri2unrm_ini = TriMesh3.Tri2Normal.apply(tri2vtx, vtx2xyz_ini)
        tri2unrm_ini = (
            (tri2unrm_ini / tri2unrm_ini.norm(dim=1, keepdim=True))
            .detach()
            .requires_grad_(False)
        )

    vtx2xyz = vtx2xyz.detach().requires_grad_(True)
    num_vtx = vtx2xyz.shape[0]

    from del_msh_dlpack.util_adam_uniform import UniformAdam
    #optimizer = UniformAdam(params=[vtx2xyz, wtx2xyz], lr=lr)
    optimizer = torch.optim.SGD(params=[vtx2xyz, wtx2xyz], lr=lr)
    conv_history = []  # Track loss values for convergence monitoring

    for itr in range(0, num_itr):
        optimizer.zero_grad()
        pix2depth_src, pix2occ_src = render(
            (pix2depth_trg.shape[1], pix2depth_trg.shape[0]), views, tri2vtx, vtx2xyz
        )

        loss_depth = (pix2depth_src - pix2depth_trg).abs().mean()
        loss_occ = (pix2occ_src - pix2occ_trg).abs().mean()
        loss = loss_depth + loss_occ

        # --- Laplacian regularization: penalize deviation from initial Laplacian coords ---
        if loss_weight_laplacereg != 0.0:
            #cotan_diff = SparseSquare.MultVec.apply(sparse, vtx2xyz - vtx2xyz_ini)
            #loss_lap = (cotan_diff.square().sum(dim=1) / vtx2area_ini).sum()
            #
            #
            #laplace_def = Vtx2Vtx.GraphLaplacian.apply(*vtx2vtx, vtx2xyz)
            #loss_lap = ((laplace_ini-laplace_def).square().sum(dim=1) / vtx2area_ini).mean()
            laplace_def = Vtx2Vtx.GraphLaplacian.apply(*vtx2vtx, vtx2xyz)
            loss_lap = ((laplace_ini - laplace_def) ** 2).mean() / area_tot
            #
            loss += loss_weight_laplacereg * loss_lap

        # --- Normal regularization: penalize deviation from initial face normals ---
        if loss_weight_normalreg != 0.0:
            #tri2nrm_def = TriMesh3.Tri2Normal.apply(tri2vtx, vtx2xyz)
            #loss_norm = (tri2nrm_ini - tri2nrm_def).norm(dim=1).sum() / area_tot
            tri2unrm_def = TriMesh3.Tri2Normal.apply(tri2vtx, vtx2xyz)
            tri2unrm_def = tri2unrm_def / tri2unrm_def.norm(dim=1, keepdim=True)
            loss_norm = ((tri2unrm_ini - tri2unrm_def) ** 2).mean()
            loss += loss_weight_normalreg * loss_norm

        #print(f"itr:{itr} ### loss:{loss.cpu().item()},   {loss_lap.cpu().item()}, {loss_norm.cpu().item()}, {loss.cpu().item()}")
        print(f"itr:{itr} ### loss:{loss.cpu().item()},   {loss_norm.cpu().item()}, {loss.cpu().item()}")
        conv_history.append(loss.cpu().item())

        #
        if itr % num_interval_save_file == 0:
            img = (
                (pix2depth_src.detach().cpu().numpy() * 255)
                .clip(0, 255)
                .astype("uint8")
            )
            path0 = (
                path_dir_trg
                / f"test_edgegrad_depth_src_{itr // num_interval_save_file}.png"
            )
            Image.fromarray(img).save(path0)
            #
            path0 = (
                path_dir_trg
                / f"test_edgegrad_depth_pnt_{itr // num_interval_save_file}.obj"
            )
            IoWavefrontObj.save_points(wtx2xyz.cpu(), path0)
            #
            path0 = (
                path_dir_trg
                / f"test_edgegrad_depth_bdy_{itr // num_interval_save_file}.obj"
            )
            IoWavefrontObj.save_trimesh3(tri2vtx.cpu(), vtx2xyz.cpu(), str(path0))

        # --- Backpropagate to compute gradient w.r.t. vertex positions ---
        loss.backward()
        vtx2rhs = vtx2xyz.grad.clone() / float(num_substep)
        # optimizer.step()

        # --- Apply Green's function filter (N-body smoothing) to the gradient ---
        # The filter propagates deformation from surface vertices to exterior CFD points,
        # ensuring the volume mesh deforms consistently with the surface (as in free-form
        # deformation or elasticity-based mesh morphing).
        for i_substep in range(0, num_substep):

            if filter_is_acc == False:
                tree = None
            else:
                acc = NBody.TreeAccelerator()
                acc.initialize(vtx2xyz)
                tree = (acc, filter_theta)
            #####
            if filter_type == 0:
                vtx2lhs = NBody.filter(
                    vtx2xyz, vtx2rhs, model_filter_body, vtx2xyz, tree, 0.1
                )
                wtx2lhs = NBody.filter(
                    vtx2xyz, vtx2rhs, model_filter_air, wtx2xyz, tree, 0.1
                )
            elif filter_type == 1:
                from del_msh_dlpack.TriMesh3.torch import make_vtx2area

                vtx2scale = make_vtx2area(tri2vtx, vtx2xyz).sqrt() * 0.05
                vtx2lhs = NBody.filter(
                    vtx2xyz, vtx2rhs, model_filter_body, vtx2xyz, tree, vtx2scale
                )
                wtx2lhs = NBody.filter(
                    vtx2xyz, vtx2rhs, model_filter_air, wtx2xyz, tree, vtx2scale
                )
            elif filter_type == 2:
                if filter_is_acc:
                    print("not implemented")
                    assert False
                else:
                    print("bem!")
                    from del_msh_dlpack.TriMesh3.torch import make_vtx2area

                    vtx2area = make_vtx2area(tri2vtx, vtx2xyz)
                    vtx2rhs0 = vtx2rhs  # / vtx2area.unsqueeze(1)
                    # vtx2rhs0 = vtx2rhs / vtx2area.unsqueeze(1)
                    from del_msh_dlpack.TriMesh3_Bem.torch import (
                        eval_kelvinlet_bruteforce,
                    )

                    vtx2lhs = eval_kelvinlet_bruteforce(
                        tri2vtx,
                        vtx2xyz,
                        vtx2rhs0,
                        vtx2xyz,
                        1.0,
                        0.2,
                    )
                    wtx2lhs = eval_kelvinlet_bruteforce(
                        tri2vtx,
                        vtx2xyz,
                        vtx2rhs0,
                        wtx2xyz,
                        1.0,
                        0.2,
                    )

            # --- Update vertex positions (gradient descent step) ---
            with torch.no_grad():
                vtx2xyz.grad = vtx2lhs
                wtx2xyz.grad = wtx2lhs
            optimizer.step()

            """
            if elem2wtx is not None:
                elem2vol1 = PolyhedronMesh.make_elem2volume(elem2wtx[0], elem2wtx[1], wtx2xyz)
                min_ratio = (elem2vol1 / elem2vol0).min().item()
                print("ratio: ", min_ratio)
                print("number: ", (elem2vol1 < 0).sum().item())
            """

    TriMesh3.save_wavefront_obj(
        tri2vtx.cpu(), vtx2xyz.cpu(), str(path_dir_trg / "test_edgegrad_fin.obj")
    )

    end = time.perf_counter()
    # print("elapsed time:", end - start)
    with open(path_dir_trg / "test_edgegrad_conv_hist.csv", mode="w") as file:
        writer = csv.writer(file)
        writer.writerow(conv_history)



def test_match_shape_multiview():
    import del_msh_dlpack.IoOff.torch as IoOff
    import del_msh_dlpack.IoVtk.torch as IoVtk

    path_dir_asset = pathlib.Path(__file__).parent.parent.parent / "asset"
    path_dir_trg = pathlib.Path(__file__).parent.parent.parent / "target" / "out_dlpack"
    path_dir_trg.mkdir(parents=True, exist_ok=True)
    #
    scale = 10.0
    pix2depth_trg, pix2occ_trg, views = make_problem(scale, 300, False)
    Image.fromarray((pix2depth_trg.numpy() * 255).clip(0, 255).astype("uint8")).save(
        path_dir_trg / f"test_edgegrad_depth_trg.png"
    )
    #
    tri2vtx, vtx2xyz = IoOff.load_tri_mesh(str(path_dir_asset / "propeller0.off"))
    vtx2xyz = vtx2xyz * scale
    TriMesh3.save_wavefront_obj(
        tri2vtx, vtx2xyz, str(path_dir_trg / "test_edgegrad_ini.obj")
    )
    tet2wtx, wtx2xyz = IoVtk.load_tet_mesh(
        str(path_dir_asset / "propeller0_exterior.vtk")
    )
    import del_msh_dlpack.MixMesh3.torch as MixMesh3

    elem2idx, idx2wtx = MixMesh3.to_polyhedral_mesh(
        tet2wtx,
        torch.zeros([0, 5], dtype=torch.uint32),
        torch.zeros([0, 6], dtype=torch.uint32),
        torch.zeros([0, 8], dtype=torch.uint32),
    )
    import del_msh_dlpack.PolyhedronMesh.torch as PolyhedronMesh
    # elem2idx, idx2wtx, wtx2xyz = PolyhedronMesh.subdivide(elem2wtx[0], elem2wtx[1], wtx2xyz)

    fit(
        torch.device("cpu"),
        tri2vtx,
        vtx2xyz.clone(),
        wtx2xyz.clone(),
        pix2depth_trg,
        pix2occ_trg,
        views,
        (elem2idx, idx2wtx),
        251,
    )

    print("##################")

    if torch.cuda.is_available():
        wtx2xyz = sample_aabb(vtx2xyz.min(dim=0)[0], vtx2xyz.max(dim=0)[0], 1000)
        fit(
            torch.device("cuda"),
            tri2vtx,
            vtx2xyz.clone(),
            wtx2xyz.clone(),
            pix2depth_trg,
            pix2occ_trg,
            views,
            None,
            251,
        )
