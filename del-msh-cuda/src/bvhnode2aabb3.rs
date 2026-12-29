use crate::launch::launch;
use del_cudarc::{cu, CuVec, CuVecMut};

/// CUDA version of `del_msh_cpu::bvhnode2aabb3::update_for_uniform_mesh_with_bvh` for a triangle mesh
pub fn update_for_trimesh_with_bvh(
    stream: cu::CUstream,
    node2aabb: &CuVecMut<[f32; 6]>,
    node2tri_btree: &CuVec<[u32; 3]>,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2xyz: &CuVec<[f32; 3]>,
) -> Result<(), String> {
    assert_eq!(node2aabb.n, node2tri_btree.n);
    let branch2flag = CuVecMut::<u32>::alloc_zeros(tri2vtx.n.saturating_sub(1), stream)?;
    launch(
        stream,
        "del_msh::bvhnode2aabb",
        "from_trimesh3",
        tri2vtx.n,
        |b| {
            b.arg_dptr(node2aabb.dptr);
            b.arg_dptr(branch2flag.dptr);
            b.arg_u32(node2tri_btree.n as u32);
            b.arg_dptr(node2tri_btree.dptr);
            b.arg_u32(tri2vtx.n as u32);
            b.arg_dptr(tri2vtx.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_f32(0f32);
        },
    )
}

/// CUDA version of `del_msh_cpu::bvhnode2aabb3::update_for_polygon_polyhedron_mesh_with_bvh`
pub fn update_for_polygon_polyhedron_mesh_with_bvh(
    stream: cu::CUstream,
    node2aabb: &CuVecMut<[f32; 6]>,
    node2elem_btree: &CuVec<[u32; 3]>,
    elem2idx_offset: &CuVec<u32>,
    idx2vtx: &CuVec<u32>,
    vtx2xyz: &CuVec<[f32; 3]>,
) -> Result<(), String> {
    assert_eq!(node2aabb.n, node2elem_btree.n);
    let num_elem = elem2idx_offset.n - 1;
    let branch2flag = CuVecMut::<u32>::alloc_zeros(num_elem.saturating_sub(1), stream)?;
    launch(
        stream,
        "del_msh::bvhnode2aabb",
        "from_polyhedron_mesh",
        num_elem,
        |b| {
            b.arg_dptr(node2aabb.dptr);
            b.arg_dptr(branch2flag.dptr);
            b.arg_u32(node2elem_btree.n as u32);
            b.arg_dptr(node2elem_btree.dptr);
            b.arg_u32(num_elem as u32);
            b.arg_dptr(elem2idx_offset.dptr);
            b.arg_dptr(idx2vtx.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_f32(0f32);
        },
    )
}

#[test]
fn test_update_for_trimesh_with_bvh() {
    use crate::test_util::*;
    let s = Scene::new();
    with_stream(|stream| {
        let node2aabb = CuVecMut::with_capacity(s.node2aabb.len()).unwrap();
        update_for_trimesh_with_bvh(
            stream,
            &node2aabb,
            &gpu(&s.node2tri_btree),
            &gpu(&s.tri2vtx),
            &gpu(&s.vtx2xyz),
        )
        .unwrap();
        assert_eq!(cpu(&node2aabb), s.node2aabb);
    });
}

#[test]
fn test_update_for_polygon_polyhedron_mesh_with_bvh() {
    use crate::test_util::*;
    let (elem2idx_offset, idx2vtx, vtx2xyz) = polyhedron_mesh();
    let (node2elem_btree, node2aabb) = bvh(&elem2idx_offset, &idx2vtx, &vtx2xyz);
    with_stream(|stream| {
        let d_node2aabb = CuVecMut::with_capacity(node2aabb.len()).unwrap();
        update_for_polygon_polyhedron_mesh_with_bvh(
            stream,
            &d_node2aabb,
            &gpu(&node2elem_btree),
            &gpu(&elem2idx_offset),
            &gpu(&idx2vtx),
            &gpu(&vtx2xyz),
        )
        .unwrap();
        assert_eq!(cpu(&d_node2aabb), node2aabb);
    });
}
