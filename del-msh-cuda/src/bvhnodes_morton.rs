use crate::launch::launch;
use del_cudarc::{cu, CuVec, CuVecMut};

/// CUDA version of `del_msh_cpu::bvhnodes_morton::update_bvhnodes`
/// * `idx2morton` - sorted Morton codes
pub fn update_bvhnodes(
    stream: cu::CUstream,
    node2elem_btree: &CuVecMut<[u32; 3]>,
    idx2elem: &CuVec<u32>,
    idx2morton: &CuVec<u32>,
) -> Result<(), String> {
    let num_idx = idx2elem.n;
    assert_eq!(idx2morton.n, num_idx);
    assert_eq!(node2elem_btree.n + 1, num_idx * 2);
    launch(
        stream,
        "del_msh::bvhnodes_morton",
        "kernel_MortonCode_BVHTopology",
        num_idx,
        |b| {
            b.arg_u32(num_idx as u32);
            b.arg_dptr(node2elem_btree.dptr);
            b.arg_dptr(idx2morton.dptr);
            b.arg_dptr(idx2elem.dptr);
        },
    )
}

/// CUDA version of `del_msh_cpu::bvhnodes_morton::from_vtx2xyz` for 3D points
/// * `transform_xyz2unit` - homogeneous transformation from the bounding box to the unit cube.
///   The points can be outside of the box, although the tree becomes less efficient.
pub fn from_vtx2xyz(
    stream: cu::CUstream,
    vtx2xyz: &CuVec<[f32; 3]>,
    transform_xyz2unit: &CuVec<f32>,
) -> Result<CuVecMut<[u32; 3]>, String> {
    let num_vtx = vtx2xyz.n;
    assert!(num_vtx > 0);
    let vtx2xyz = CuVec::<f32>::from_dptr(vtx2xyz.dptr, num_vtx * 3);
    let idx2morton = CuVecMut::<u32>::with_capacity(num_vtx)?;
    crate::mortons::vtx2morton_from_vtx2co(stream, 3, &vtx2xyz, transform_xyz2unit, &idx2morton)?;
    let idx2vtx = CuVecMut::<u32>::with_capacity(num_vtx)?;
    del_cudarc::array1d::set_consecutive_sequence(stream, &idx2vtx);
    del_cudarc::sort_by_key_u32::radix_sort_by_key_u32(stream, &idx2morton, &idx2vtx)?;
    let node2vtx_btree = CuVecMut::<[u32; 3]>::with_capacity(num_vtx * 2 - 1)?;
    update_bvhnodes(stream, &node2vtx_btree, &idx2vtx, &idx2morton)?;
    Ok(node2vtx_btree)
}

#[test]
fn test_update_bvhnodes() {
    use crate::test_util::*;
    let vtx2xyz = random3(1000, 0);
    let aabb = [-1., -1., -1., 1., 1., 1.];
    let transform = del_geo_core::mat4_col_major::from_aabb3_fit_into_unit(&aabb);
    let mut idx2vtx = vec![0u32; vtx2xyz.len()];
    let mut idx2morton = vec![0u32; vtx2xyz.len()];
    let mut vtx2morton = vec![0u32; vtx2xyz.len()];
    del_msh_cpu::mortons::sorted_morten_code3(
        &mut idx2vtx,
        &mut idx2morton,
        &mut vtx2morton,
        &vtx2xyz,
        &transform,
    );
    let mut node2vtx_btree = vec![[0u32; 3]; vtx2xyz.len() * 2 - 1];
    del_msh_cpu::bvhnodes_morton::update_bvhnodes(&mut node2vtx_btree, &idx2vtx, &idx2morton);
    with_stream(|stream| {
        let d_node2vtx_btree = CuVecMut::with_capacity(node2vtx_btree.len()).unwrap();
        update_bvhnodes(stream, &d_node2vtx_btree, &gpu(&idx2vtx), &gpu(&idx2morton)).unwrap();
        assert_eq!(cpu(&d_node2vtx_btree), node2vtx_btree);
        let d_node2vtx_btree = from_vtx2xyz(stream, &gpu(&vtx2xyz), &gpu(&transform)).unwrap();
        assert_eq!(cpu(&d_node2vtx_btree), node2vtx_btree);
    });
}
