import pathlib
import pytest
import torch
import del_msh_dlpack.MixMesh3.torch as MixMesh3
import del_msh_dlpack.PolyhedronMesh.torch as PolyhedronMesh
import del_msh_dlpack.PolygonMesh3.torch as PolygonMesh3
import del_msh_dlpack.IoVtk.torch as IoVtk


def linear_field(xyz):
    A = torch.tensor(
        [[1.0, 2.0, 3.0], [0.0, 1.0, -1.0], [2.0, -1.0, 0.0]], dtype=torch.float32
    )
    b = torch.tensor([1.0, -1.0, 0.5], dtype=torch.float32)
    return (xyz @ A.T) + b


def make_subdivided_mesh_with_linear_field():
    """Load the CFD mix mesh, convert it to a polyhedral mesh, and subdivide it three times.

    Returns the subdivided mesh, per-vertex values of a linear field `A @ xyz + b`,
    random query points, and the expected field values at those points.
    """
    path_dir = pathlib.Path(__file__).parent.parent.parent / "target" / "out_dlpack"
    path_dir.mkdir(parents=True, exist_ok=True)

    path = pathlib.Path(__file__).parent.parent.parent / "asset" / "cfd_mesh.txt"
    vtx2xyz, tet2vtx, pyrmd2vtx, prism2vtx, hex2vtx, vtx2velo, vtx2press = (
        MixMesh3.load_cfd_mesh(str(path))
    )
    IoVtk.write_mix_mesh(
        str(path_dir / "mix_mesh.vtk"),
        vtx2xyz,
        tet2vtx.to(torch.uint32),
        pyrmd2vtx.to(torch.uint32),
        prism2vtx.to(torch.uint32),
        hex2vtx.to(torch.uint32),
    )
    elem2idx_offset, idx2vtx = MixMesh3.to_polyhedral_mesh(
        tet2vtx.to(torch.uint32),
        pyrmd2vtx.to(torch.uint32),
        prism2vtx.to(torch.uint32),
        hex2vtx.to(torch.uint32),
    )
    elem2volume = PolyhedronMesh.make_elem2volume(elem2idx_offset, idx2vtx, vtx2xyz)

    # elem2idx_offset1 = elem2idx_offset
    # idx2vtx1 = idx2vtx
    # vtx2xyz1 = vtx2xyz

    elem2idx_offset1, idx2vtx1, vtx2xyz1 = PolyhedronMesh.subdivide(
        elem2idx_offset, idx2vtx, vtx2xyz
    )
    elem2idx_offset1, idx2vtx1, vtx2xyz1 = PolyhedronMesh.subdivide(
        elem2idx_offset1, idx2vtx1, vtx2xyz1
    )
    elem2idx_offset1, idx2vtx1, vtx2xyz1 = PolyhedronMesh.subdivide(
        elem2idx_offset1, idx2vtx1, vtx2xyz1
    )
    elem2volume1 = PolyhedronMesh.make_elem2volume(elem2idx_offset1, idx2vtx1, vtx2xyz1)
    # print("elem2volume", elem2volume1.shape)
    assert abs(elem2volume1.sum() - elem2volume.sum()) < 1e-6
    #
    # per-vertex values: linear transform of position, v = A @ xyz + b
    vtx2value1 = linear_field(vtx2xyz1)  # (num_vtx, 3)
    #
    num_query = 200
    lo = torch.tensor([0.0, 0.0, -2.0], dtype=torch.float32)
    hi = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
    torch.manual_seed(0)
    wtx2xyz = torch.rand(num_query, 3, dtype=torch.float32) * (hi - lo) + lo
    wtx2value1_expected = linear_field(wtx2xyz)
    return (
        elem2idx_offset1,
        idx2vtx1,
        vtx2xyz1,
        vtx2value1,
        wtx2xyz,
        wtx2value1_expected,
    )


def test_interpolate_linear_field_at_points():
    elem2idx_offset, idx2vtx, vtx2xyz, vtx2value, wtx2xyz, wtx2value1_expected = (
        make_subdivided_mesh_with_linear_field()
    )
    bvhnodes, bvhnode2aabb = PolyhedronMesh.make_bvhnodes_bvhnode2aabb(
        elem2idx_offset, idx2vtx, vtx2xyz
    )
    # print("bvhnodes:", bvhnodes.shape)
    # print("bvhnode2aabb:", bvhnode2aabb.shape)
    wtx2elem, wtx2param = PolyhedronMesh.search_elem_contain_points(
        elem2idx_offset, idx2vtx, vtx2xyz, bvhnodes, bvhnode2aabb, wtx2xyz
    )
    # print("wtx2elem:", wtx2elem.shape)
    # print("wtx2param:", wtx2param.shape)
    wtx2value = PolyhedronMesh.interpolate_values_at_points(
        elem2idx_offset, idx2vtx, vtx2value, wtx2elem, wtx2param
    )
    # For points inside the mesh the interpolated value should match the linear transform exactly
    inside = wtx2elem != torch.iinfo(torch.uint32).max
    err = (wtx2value[inside] - wtx2value1_expected[inside]).abs()
    assert err.max().item() < 1.0e-4
    if torch.cuda.is_available():
        d_elem2idx_offset = elem2idx_offset.cuda()
        d_idx2vtx = idx2vtx.cuda()
        d_vtx2xyz = vtx2xyz.cuda()
        d_wtx2xyz = wtx2xyz.cuda()
        d_vtx2value = vtx2value.cuda()
        d_bvhnodes, d_bvhnode2aabb = PolyhedronMesh.make_bvhnodes_bvhnode2aabb(
            d_elem2idx_offset, d_idx2vtx, d_vtx2xyz
        )
        assert torch.equal(d_bvhnodes.cpu(), bvhnodes)
        d_wtx2elem, d_wtx2param = PolyhedronMesh.search_elem_contain_points(
            d_elem2idx_offset,
            d_idx2vtx,
            d_vtx2xyz,
            d_bvhnodes,
            d_bvhnode2aabb,
            d_wtx2xyz,
        )
        assert torch.equal(d_wtx2elem.cpu(), wtx2elem)
        assert (d_wtx2param.cpu() - wtx2param).abs().max() < 1.0e-7
        d_wtx2value = PolyhedronMesh.interpolate_values_at_points(
            d_elem2idx_offset, d_idx2vtx, d_vtx2value, d_wtx2elem, d_wtx2param
        )
        torch.testing.assert_close(d_wtx2value.cpu(), wtx2value, atol=1e-6, rtol=1e-6)

    ## -----------------------------------------------

    wtxo2wtx = torch.nonzero(wtx2elem == torch.iinfo(torch.uint32).max).flatten()
    wtxo2xyz_query = wtx2xyz[wtxo2wtx]
    assert (wtx2elem[wtxo2wtx] == torch.iinfo(torch.uint32).max).all()

    # boundary surface of the polyhedron mesh (triangles and quads)
    face2jdx_offset, jdx2vtx = PolyhedronMesh.extract_boundary(
        elem2idx_offset, idx2vtx, vtx2xyz.shape[0]
    )
    # BVH over the surface polygons (the builder works on any CSR polygon/polyhedron mesh)
    bvhnodefs, bvhnodef2aabb = PolyhedronMesh.make_bvhnodes_bvhnode2aabb(
        face2jdx_offset, jdx2vtx, vtx2xyz
    )
    assert bvhnodefs.shape == (2 * face2jdx_offset.shape[0] - 3, 3)
    assert bvhnodef2aabb.shape == (2 * face2jdx_offset.shape[0] - 3, 6)
    # the root AABB encloses all the surface vertices
    assert (bvhnodef2aabb[0, :3] <= vtx2xyz[jdx2vtx.long()].min(dim=0).values).all()
    assert (bvhnodef2aabb[0, 3:] >= vtx2xyz[jdx2vtx.long()].max(dim=0).values).all()
    # nearest surface polygon and its local parameter (u, v) for each query point
    wtxo2face, wtxo2uv = PolygonMesh3.find_nearest_bruteforce(
        face2jdx_offset, jdx2vtx, vtx2xyz, wtxo2xyz_query
    )
    assert (wtxo2face.long() < face2jdx_offset.shape[0] - 1).all()
    assert ((wtxo2uv >= 0.0) & (wtxo2uv <= 1.0)).all()

    wtxo2value = PolygonMesh3.interpolate_values_at_points(
        face2jdx_offset, jdx2vtx, vtx2value, wtxo2face, wtxo2uv
    )
    # Outside the volume, evaluate the field at the projection onto the surface.
    wtxo2xyz = PolygonMesh3.interpolate_values_at_points(
        face2jdx_offset, jdx2vtx, vtx2xyz, wtxo2face, wtxo2uv
    )
    torch.testing.assert_close(wtxo2value, linear_field(wtxo2xyz), atol=1e-5, rtol=1e-5)

    if torch.cuda.is_available():
        d_wtxo2wtx = torch.nonzero(
            d_wtx2elem == torch.iinfo(torch.uint32).max
        ).flatten()
        assert torch.equal(d_wtxo2wtx.cpu(), wtxo2wtx)
        d_wtxo2xyz_query = d_wtx2xyz[d_wtxo2wtx]
        d_face2jdx_offset, d_jdx2vtx = PolyhedronMesh.extract_boundary(
            d_elem2idx_offset, d_idx2vtx, d_vtx2xyz.shape[0]
        )
        assert torch.equal(d_face2jdx_offset.cpu(), face2jdx_offset)
        assert torch.equal(d_jdx2vtx.cpu(), jdx2vtx)
        d_bvhnodefs, d_bvhnodef2aabb = PolyhedronMesh.make_bvhnodes_bvhnode2aabb(
            d_face2jdx_offset, d_jdx2vtx, d_vtx2xyz
        )
        assert torch.equal(d_bvhnodefs.cpu(), bvhnodefs)
        torch.testing.assert_close(d_bvhnodef2aabb.cpu(), bvhnodef2aabb)
        d_wtxo2face, d_wtxo2uv = PolygonMesh3.find_nearest_bruteforce(
            d_face2jdx_offset, d_jdx2vtx, d_vtx2xyz, d_wtxo2xyz_query
        )
        assert torch.equal(d_wtxo2face.cpu(), wtxo2face)
        torch.testing.assert_close(d_wtxo2uv.cpu(), wtxo2uv, atol=1e-6, rtol=1e-6)
        d_wtxo2value = PolygonMesh3.interpolate_values_at_points(
            d_face2jdx_offset, d_jdx2vtx, d_vtx2value, d_wtxo2face, d_wtxo2uv
        )
        d_wtxo2xyz = PolygonMesh3.interpolate_values_at_points(
            d_face2jdx_offset, d_jdx2vtx, d_vtx2xyz, d_wtxo2face, d_wtxo2uv
        )
        torch.testing.assert_close(d_wtxo2value.cpu(), wtxo2value, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(d_wtxo2xyz.cpu(), wtxo2xyz, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_interpolate_polygon_values(device):
    offsets = torch.tensor([0, 3, 7], dtype=torch.uint32, device=device)
    indices = torch.tensor([2, 0, 1, 0, 1, 2, 3], dtype=torch.uint32, device=device)
    faces = torch.tensor([0, 1, 0xFFFFFFFF], dtype=torch.uint32, device=device)
    uv = torch.tensor([[0.25, 0.125], [0.25, 0.125], [0.0, 0.0]], device=device)
    # One-hot attributes expose the weight of each vertex in global vertex order.
    values = torch.eye(4, device=device)
    result = PolygonMesh3.interpolate_values_at_points(
        offsets, indices, values, faces, uv
    )
    expected = torch.tensor(
        [[0.25, 0.125, 0.625, 0.0], [0.65625, 0.21875, 0.03125, 0.09375], [0.0] * 4],
        device=device,
    )
    torch.testing.assert_close(result, expected)
    scalar = PolygonMesh3.interpolate_values_at_points(
        offsets, indices, values[:, :1].contiguous(), faces, uv
    )
    torch.testing.assert_close(scalar, expected[:, :1])
    empty = PolygonMesh3.interpolate_values_at_points(
        offsets, indices, values, faces[:0], uv[:0]
    )
    assert empty.shape == (0, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_nearest_polygon_cuda():
    # The first face is a nonplanar bilinear quad. The two triangles share
    # an edge, so the second query tests the lowest-face-index tie break.
    offsets = torch.tensor([0, 4, 7, 10], dtype=torch.uint32)
    indices = torch.tensor([0, 1, 2, 3, 4, 5, 6, 4, 6, 7], dtype=torch.uint32)
    xyz = torch.tensor(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 1],
            [0, 1, 0],
            [2, 0, 0],
            [3, 0, 0],
            [3, 1, 0],
            [2, 1, 0],
        ],
        dtype=torch.float32,
    )
    queries = torch.tensor([[0.5, 0.5, 0.25], [2.5, 0.5, 1.0], [2.25, 0.75, 0.5]])
    for inputs in [
        (offsets, indices, xyz, queries),
        (offsets, indices, xyz, queries[:0]),
        (offsets[:1], indices[:0], xyz[:0], queries),
    ]:
        face, uv = PolygonMesh3.find_nearest_bruteforce(*inputs)
        d_face, d_uv = PolygonMesh3.find_nearest_bruteforce(*(x.cuda() for x in inputs))
        assert d_face.is_cuda and d_uv.is_cuda
        assert torch.equal(d_face.cpu(), face)
        torch.testing.assert_close(d_uv.cpu(), uv, atol=1e-6, rtol=1e-6)


def test_extract_boundary_encloses_volume():
    elem2idx_offset, idx2vtx, vtx2xyz, _, _, _ = (
        make_subdivided_mesh_with_linear_field()
    )
    face2jdx_offset, jdx2vtx = PolyhedronMesh.extract_boundary(
        elem2idx_offset, idx2vtx, vtx2xyz.shape[0]
    )
    face2nnode = face2jdx_offset[1:].long() - face2jdx_offset[:-1].long()
    assert ((face2nnode == 3) | (face2nnode == 4)).all()
    # fan-triangulate the polygons, then check the surface is closed and consistently
    # oriented: by the divergence theorem it encloses the total volume of the elements
    idx0 = face2jdx_offset[:-1].long()
    tri2idx = torch.cat(
        [
            torch.stack([idx0, idx0 + 1, idx0 + 2], dim=1),
            torch.stack([idx0, idx0 + 2, idx0 + 3], dim=1)[face2nnode == 4],
        ]
    )
    tri2xyz = vtx2xyz.double()[jdx2vtx.long()[tri2idx]]  # (num_tri, 3, 3)
    volume_surf = (
        torch.linalg.cross(tri2xyz[:, 1], tri2xyz[:, 2]) * tri2xyz[:, 0]
    ).sum() / 6.0
    volume_elem = PolyhedronMesh.make_elem2volume(
        elem2idx_offset, idx2vtx, vtx2xyz
    ).sum()
    assert abs(volume_surf.item() - volume_elem.item()) < 1.0e-4 * volume_elem.item()


def test_file_no_exist():
    path_dir = pathlib.Path(__file__).parent.parent.parent / "target" / "out_dlpack"
    path_dir.mkdir(parents=True, exist_ok=True)
    #
    path = pathlib.Path(__file__).parent.parent.parent / "asset" / "cfd_mesh.txt"
    vtx2xyz, tet2vtx, pyrmd2vtx, prism2vtx, hex2vtx, vtx2velo, vtx2press = (
        MixMesh3.load_cfd_mesh(str(path))
    )
    path_vtk = path_dir / "no-exist" / "mix_mesh.vtk"
    with pytest.raises(OSError) as exc_info:
        IoVtk.write_mix_mesh(
            str(path_vtk),
            vtx2xyz,
            tet2vtx.to(torch.uint32),
            pyrmd2vtx.to(torch.uint32),
            prism2vtx.to(torch.uint32),
            hex2vtx.to(torch.uint32),
        )
    print("expected error:", exc_info.value)
