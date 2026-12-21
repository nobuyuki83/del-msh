import csv
import pathlib
import time

from PIL import Image
import torch

import del_msh_dlpack.IoVtk.torch as IoVtk
import del_msh_dlpack.Mat44.torch as Mat44
import del_msh_dlpack.Pix2Tri.torch as Pix2Tri
import del_msh_dlpack.PolyhedronMesh.torch as PolyhedronMesh
import del_msh_dlpack.TriMesh3.torch as TriMesh3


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

    num_substep = 1  # Number of sub-steps for the Green's function filter per iteration
    num_interval_save_file = 100  # Save intermediate results every this many iterations
    model_filter_body = Elastic(0.2)  # Green's function filter for surface vertices
    model_filter_air = Elastic(0.2)  # Green's function filter for exterior CFD points
    filter_theta = 0.6  # Barnes-Hut opening angle for N-body and BEM filters
    filter_is_acc = True  # If True, use tree-accelerated filter; otherwise brute force
    filter_type = 2  # 0: fixed rad, 1: adaptive rad, 2: bem
    loss_weight_laplacereg = 166.0  # Weight for Laplacian smoothness regularization
    loss_weight_normalreg = 1.0e-12  # Weight for normal consistency regularization
    #
    tri2vtx = tri2vtx.to(device)
    vtx2xyz = vtx2xyz.to(device)
    wtx2xyz = wtx2xyz.to(device)
    pix2depth_trg = pix2depth_trg.to(device)
    pix2occ_trg = pix2occ_trg.to(device)
    num_inverted = None
    if elem2wtx is not None:
        # The volume binding is CPU-only. Keep the fixed connectivity on CPU.
        elem2wtx = (elem2wtx[0].cpu(), elem2wtx[1].cpu())
        elem2vol0 = PolyhedronMesh.make_elem2volume(*elem2wtx, wtx2xyz.cpu())
        num_inverted = (elem2vol0 < 0).sum().item()
    #
    import del_msh_dlpack.NBody.torch as NBody
    import del_msh_dlpack.IoWavefrontObj.torch as IoWavefrontObj
    import del_msh_dlpack.SparseSquare.torch as SparseSquare
    import del_msh_dlpack.Vtx2Vtx.torch as Vtx2Vtx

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

    # Tuned for 251 propeller updates. At 0.06 the BEM step inverted exterior cells.
    lr = area_tot * (0.2 if filter_type == 2 else 0.05)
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
    conv_history = []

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
        # Both values describe the mesh before this iteration's update.
        conv_history.append((loss.item(), num_inverted))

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

            tree = None
            if filter_is_acc and filter_type in (0, 1):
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
                from del_msh_dlpack.TriMesh3_Bem.torch import eval_kelvinlet

                accelerator = None
                if filter_is_acc:
                    node2elem_btree, _ = TriMesh3.make_bvhnodes_bvhnode2aabb(
                        tri2vtx, vtx2xyz
                    )
                    accelerator = (node2elem_btree, filter_theta)

                vtx2area = TriMesh3.make_vtx2area(tri2vtx, vtx2xyz)
                # BEM integrates force per unit area over the surface.
                vtx2rhs0 = vtx2rhs / vtx2area.unsqueeze(1)

                vtx2lhs = eval_kelvinlet(
                    tri2vtx,
                    vtx2xyz,
                    vtx2rhs0,
                    vtx2xyz,
                    1.0,
                    0.2,
                    accelerator=accelerator,
                )
                wtx2lhs = eval_kelvinlet(
                    tri2vtx,
                    vtx2xyz,
                    vtx2rhs0,
                    wtx2xyz,
                    1.0,
                    0.2,
                    accelerator=accelerator,
                )

            # --- Update vertex positions (gradient descent step) ---
            with torch.no_grad():
                vtx2xyz.grad = vtx2lhs
                wtx2xyz.grad = wtx2lhs
            optimizer.step()

            if elem2wtx is not None:
                elem2vol1 = PolyhedronMesh.make_elem2volume(*elem2wtx, wtx2xyz.cpu())
                min_ratio = (elem2vol1 / elem2vol0).min().item()
                num_inverted = (elem2vol1 < 0).sum().item()
                print("ratio: ", min_ratio)
                print("number: ", num_inverted)


    TriMesh3.save_wavefront_obj(
        tri2vtx.cpu(), vtx2xyz.cpu(), str(path_dir_trg / "test_edgegrad_fin.obj")
    )

    end = time.perf_counter()
    # print("elapsed time:", end - start)
    history_path = path_dir_trg / f"test_edgegrad_conv_hist_{filter_type}.csv"
    try:
        file = history_path.open("w", newline="")
    except PermissionError:
        # A spreadsheet application may have the previous run's CSV locked.
        history_path = history_path.with_stem(f"{history_path.stem}_{time.time_ns()}")
        file = history_path.open("x", newline="")
    with file:
        csv.writer(file).writerows(conv_history)
    print(f"Saved convergence history to {history_path}")

    if elem2wtx is not None:
        # The exterior mesh loaded by this test contains only tetrahedra.
        elem2idx, idx2wtx = elem2wtx
        tet2wtx = idx2wtx.reshape(elem2idx.numel() - 1, 4)
        suffix = "gpu" if device.type == "cuda" else "cpu"
        IoVtk.write_mix_mesh(
            str(path_dir_trg / f"test_edgegrad_exterior_{suffix}.vtk"),
            wtx2xyz.detach().cpu(),
            tet2wtx,
            torch.empty((0, 5), dtype=torch.uint32),
            torch.empty((0, 6), dtype=torch.uint32),
            torch.empty((0, 8), dtype=torch.uint32),
        )


def test_match_shape_multiview():
    import del_msh_dlpack.IoOff.torch as IoOff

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
    wtx2xyz = wtx2xyz * scale
    import del_msh_dlpack.MixMesh3.torch as MixMesh3

    elem2idx, idx2wtx = MixMesh3.to_polyhedral_mesh(
        tet2wtx,
        torch.zeros([0, 5], dtype=torch.uint32),
        torch.zeros([0, 6], dtype=torch.uint32),
        torch.zeros([0, 8], dtype=torch.uint32),
    )
    # elem2idx, idx2wtx, wtx2xyz = PolyhedronMesh.subdivide(elem2wtx[0], elem2wtx[1], wtx2xyz)

    '''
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
    '''


    print("##################")

    if torch.cuda.is_available():
        fit(
            torch.device("cuda"),
            tri2vtx,
            vtx2xyz.clone(),
            wtx2xyz.clone(),
            pix2depth_trg,
            pix2occ_trg,
            views,
            (elem2idx, idx2wtx),
            #None,
            301,
        )


