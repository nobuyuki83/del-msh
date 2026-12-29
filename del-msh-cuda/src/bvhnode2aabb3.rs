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

/// CUDA version of `del_msh_cpu::bvhnode2aabb3::update_for_uniform_mesh_with_bvh`
/// * `elem2vtx` - flat array with the same number of vertices for each element
/// * `vtx2xyz1` - if this is given, the boxes include the motion from `vtx2xyz0` to `vtx2xyz1`
pub fn update_for_uniform_mesh_with_bvh(
    stream: cu::CUstream,
    node2aabb: &CuVecMut<[f32; 6]>,
    node2elem_btree: &CuVec<[u32; 3]>,
    elem2vtx: &CuVec<u32>,
    vtx2xyz0: &CuVec<[f32; 3]>,
    vtx2xyz1: Option<&CuVec<[f32; 3]>>,
) -> Result<(), String> {
    assert_eq!(node2aabb.n, node2elem_btree.n);
    let num_elem = node2elem_btree.n.div_ceil(2);
    let num_node = elem2vtx.n / num_elem;
    assert_eq!(elem2vtx.n, num_elem * num_node);
    if let Some(vtx2xyz1) = vtx2xyz1 {
        assert_eq!(vtx2xyz0.n, vtx2xyz1.n);
    }
    let branch2flag = CuVecMut::<u32>::alloc_zeros(num_elem.saturating_sub(1), stream)?;
    launch(
        stream,
        "del_msh::bvhnode2aabb",
        "from_uniform_mesh3",
        num_elem,
        |b| {
            b.arg_dptr(node2aabb.dptr);
            b.arg_dptr(branch2flag.dptr);
            b.arg_dptr(node2elem_btree.dptr);
            b.arg_u32(num_elem as u32);
            b.arg_u32(num_node as u32);
            b.arg_dptr(elem2vtx.dptr);
            b.arg_dptr(vtx2xyz0.dptr);
            b.arg_dptr(vtx2xyz1.map_or(0, |v| v.dptr));
        },
    )
}

#[test]
fn test_update_for_uniform_mesh_with_bvh() {
    use crate::test_util::*;
    let s = Scene::new();
    let noise = random3(s.vtx2xyz.len(), 0);
    let vtx2xyz1: Vec<[f32; 3]> = std::iter::zip(&s.vtx2xyz, &noise)
        .map(|(p, d)| std::array::from_fn(|i| p[i] + 0.1 * d[i]))
        .collect();
    with_stream(|stream| {
        for vtx2xyz1 in [None, Some(&vtx2xyz1[..])] {
            let expected = del_msh_cpu::bvhnode2aabb3::from_uniform_mesh_with_bvh(
                0,
                &s.node2tri_btree,
                &s.tri2vtx,
                &s.vtx2xyz,
                vtx2xyz1,
            );
            let vtx2xyz1 = vtx2xyz1.map(gpu);
            let node2aabb = CuVecMut::with_capacity(expected.len()).unwrap();
            update_for_uniform_mesh_with_bvh(
                stream,
                &node2aabb,
                &gpu(&s.node2tri_btree),
                &gpu(s.tri2vtx.as_flattened()),
                &gpu(&s.vtx2xyz),
                vtx2xyz1.as_deref(),
            )
            .unwrap();
            assert_eq!(cpu(&node2aabb), expected);
        }
    });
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
